"""Minimal free-fly camera rig for the kit-sandbox Phase 1 sandbox.

WASD + mouse look with speed boost and named camera presets. Pure logic: it
mutates position/yaw/pitch and applies them to an engine PerspectiveCamera.
No window, presenter, SSRT, or Hi-Z internals are touched.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from engine.graphics.cameras import PerspectiveCamera


@dataclass(slots=True)
class FlycamPreset:
    """A named camera position/orientation preset."""

    name: str
    position: tuple[float, float, float]
    yaw: float = 0.0
    pitch: float = -0.35


class Flycam:
    """Free-fly camera driven by an action set's move/look axes.

    Input axes consumed (names match the engine action convention):
      - "move": AXIS_2D where x = strafe (A/D), y = forward/back (W/S).
      - "look": AXIS_2D mouse/gamepad delta (x = yaw, y = pitch).
      - "boost": DIGITAL speed multiplier (e.g. Shift).
    """

    def __init__(
        self,
        *,
        position=(0.0, 1.6, 0.0),
        yaw=0.0,
        pitch=-0.35,
        move_speed=6.0,
        boost_multiplier=3.0,
        sensitivity=0.003,
        pitch_min=-1.20,
        pitch_max=0.60,
    ) -> None:
        self.position = np.asarray(position, dtype=np.float32).copy()
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self.move_speed = float(move_speed)
        self.boost_multiplier = float(boost_multiplier)
        self.sensitivity = float(sensitivity)
        self.pitch_min = float(pitch_min)
        self.pitch_max = float(pitch_max)
        self.presets: dict[str, FlycamPreset] = {}

    # ------------------------------------------------------------------ presets
    def add_preset(self, preset: FlycamPreset) -> None:
        self.presets[preset.name] = preset

    def goto_preset(self, name: str) -> bool:
        """Jump to a named preset. Returns False if the preset is unknown."""
        preset = self.presets.get(name)
        if preset is None:
            return False
        self.position = np.asarray(preset.position, dtype=np.float32).copy()
        self.yaw = float(preset.yaw)
        self.pitch = float(preset.pitch)
        return True

    # ------------------------------------------------------------------ input
    def update(self, dt: float, actions) -> None:
        """Apply one frame of WASD + mouse look input to position/yaw/pitch."""
        step_dt = max(0.0, float(dt))
        if actions is None:
            move_x, move_y = 0.0, 0.0
            look_x, look_y = 0.0, 0.0
            boosting = False
        else:
            move_x, move_y = actions.axis2d("move")
            look_x, look_y = actions.axis2d("look")
            boosting = bool(getattr(actions, "held", lambda _: False)("boost"))

        # Free-look around the camera's own frame.
        self.yaw += look_x * self.sensitivity
        self.pitch = max(
            self.pitch_min, min(self.pitch_max, self.pitch - look_y * self.sensitivity)
        )
        self.yaw = math.remainder(self.yaw, math.tau)

        # WASD movement relative to camera facing (-Z forward convention).
        speed = self.move_speed * (self.boost_multiplier if boosting else 1.0)

        cp = math.cos(self.pitch)
        forward = np.array(
            [math.sin(self.yaw) * cp, 0.0, -math.cos(self.yaw) * cp],
            dtype=np.float32,
        )
        norm = np.linalg.norm(forward)
        forward = forward / (norm + 1e-6)
        # Screen-right for a camera looking down -Z is +X at yaw == 0.
        right = np.array([-forward[2], 0.0, forward[0]], dtype=np.float32)

        # move_x = strafing (A/D), move_y = forward/back (W/S). W (+move_y)
        # moves the camera in its facing direction; D (+move_x) strafes right.
        delta = forward * move_y + right * move_x
        delta[1] = 0.0  # level flight (no vertical input in Phase 1)
        self.position += delta * speed * step_dt

    # ------------------------------------------------------------------ apply
    def direction(self) -> np.ndarray:
        cp = math.cos(self.pitch)
        return np.array(
            [math.sin(self.yaw) * cp, math.sin(self.pitch), -math.cos(self.yaw) * cp],
            dtype=np.float32,
        )

    def apply_to_camera(self, camera: PerspectiveCamera) -> None:
        camera.position = self.position.copy()
        camera.target = (self.position + self.direction()).copy()
