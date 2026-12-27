from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np

from engine import Module, PerspectiveCamera, build_manifest


@dataclass(slots=True)
class CameraRig:
    camera: PerspectiveCamera
    ecs: object
    target_entity: object | None = None
    target_resolver: Callable[[], object] | None = None
    focus_offset: tuple[float, float, float] = (0.0, 1.2, 0.0)
    distance: float = 5.0
    yaw: float = 0.0
    pitch: float = -0.35
    pitch_min: float = -1.20
    pitch_max: float = 0.60
    responsiveness: float = 12.0
    sensitivity: float = 0.003
    gamepad_deadzone: float = 0.12
    gamepad_response_exponent: float = 1.5
    gamepad_yaw_speed: float = 240.0
    gamepad_pitch_speed: float = 180.0
    actions: object | None = None
    position_smoothed: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.distance <= 0.0:
            raise ValueError("CameraRig.distance must be > 0")
        if self.pitch_min > self.pitch_max:
            raise ValueError("CameraRig.pitch_min must be <= pitch_max")
        if self.pitch_min <= -math.pi * 0.5 or self.pitch_max >= math.pi * 0.5:
            raise ValueError("CameraRig pitch limits must stay strictly within (-pi/2, pi/2)")
        if self.sensitivity < 0.0:
            raise ValueError("CameraRig.sensitivity must be >= 0")
        if self.responsiveness < 0.0:
            raise ValueError("CameraRig.responsiveness must be >= 0")
        if not (0.0 <= self.gamepad_deadzone < 1.0):
            raise ValueError("CameraRig.gamepad_deadzone must be in [0.0, 1.0)")
        if self.gamepad_response_exponent <= 0.0:
            raise ValueError("CameraRig.gamepad_response_exponent must be > 0")
        if self.gamepad_yaw_speed < 0.0 or self.gamepad_pitch_speed < 0.0:
            raise ValueError("CameraRig gamepad speeds must be >= 0")
        self.pitch = max(self.pitch_min, min(self.pitch_max, float(self.pitch)))

    def set_target_entity(self, entity) -> None:
        self.target_entity = entity

    def set_target_resolver(self, resolver: Callable[[], object]) -> None:
        self.target_resolver = resolver

    def set_actions(self, actions) -> None:
        self.actions = actions

    def reset(self, *, snap: bool = True) -> None:
        if snap:
            self._apply(snap=True)

    def snap_to_target(self) -> None:
        self._apply(snap=True)

    def update(self, dt: float) -> None:
        step_dt = max(0.0, float(dt)) if math.isfinite(dt) else 0.0
        if self.actions is not None:
            look_x, look_y = self.actions.axis2d("camera")
            if not (math.isfinite(look_x) and math.isfinite(look_y)):
                look_x, look_y = 0.0, 0.0
            scheme = getattr(self.actions, "active_control_scheme", None)
            scheme_val = getattr(scheme, "value", scheme)
            if scheme_val == "gamepad":
                mag = math.hypot(look_x, look_y)
                if mag <= self.gamepad_deadzone:
                    gx, gy = 0.0, 0.0
                else:
                    norm = min(
                        1.0,
                        (mag - self.gamepad_deadzone)
                        / max(1e-6, 1.0 - self.gamepad_deadzone),
                    )
                    curved = norm ** self.gamepad_response_exponent
                    gx = (look_x / mag) * curved
                    gy = (look_y / mag) * curved
                self.yaw += gx * math.radians(self.gamepad_yaw_speed) * step_dt
                self.pitch = max(
                    self.pitch_min,
                    min(
                        self.pitch_max,
                        self.pitch - gy * math.radians(self.gamepad_pitch_speed) * step_dt,
                    ),
                )
            else:
                self.yaw += look_x * self.sensitivity
                self.pitch = max(
                    self.pitch_min,
                    min(self.pitch_max, self.pitch - look_y * self.sensitivity),
                )
            self.yaw = math.remainder(self.yaw, math.tau)
        self._apply(snap=False, dt=step_dt)

    def _target_position(self) -> np.ndarray:
        if self.target_resolver is not None:
            target = self.target_resolver()
        else:
            target = self.target_entity
        if target is None:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        transform = self.ecs.get_transform(target)
        if transform is None:
            return np.array([0.0, 0.0, 0.0], dtype=np.float32)
        return transform.position.astype(np.float32)

    def _apply(self, *, snap: bool, dt: float = 0.0) -> None:
        target = self._target_position()
        focus = target + np.asarray(self.focus_offset, dtype=np.float32)
        cp = math.cos(self.pitch)
        direction = np.array(
            [
                math.sin(self.yaw) * cp,
                math.sin(self.pitch),
                -math.cos(self.yaw) * cp,
            ],
            dtype=np.float32,
        )
        desired_position = focus - direction * self.distance
        if snap or self.position_smoothed is None:
            smoothed = desired_position
        else:
            blend = 1.0 - math.exp(-self.responsiveness * max(0.0, dt))
            smoothed = self.position_smoothed + (desired_position - self.position_smoothed) * blend
        self.position_smoothed = smoothed.astype(np.float32)
        self.camera.position = self.position_smoothed.copy()
        self.camera.target = focus.copy()


class CameraRigModule(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.camera",
        entry="pymordial_camera.camera:CameraRigModule",
        description="Reusable target-following gameplay camera rig",
    )

    def __init__(self) -> None:
        self.rigs: list[CameraRig] = []

    def add_rig(self, rig: CameraRig) -> None:
        self.rigs.append(rig)

    def on_attach(self, app) -> None:
        actions_module = app.modules.get("pymordial.input_actions")
        if actions_module is None:
            actions_module = app.modules.get("pymordial.gameplay.actions")
        if actions_module is not None:
            for rig in self.rigs:
                rig.set_actions(getattr(actions_module, "actions", None))

    def on_update(self, app, dt: float) -> None:
        for rig in self.rigs:
            rig.update(dt)
