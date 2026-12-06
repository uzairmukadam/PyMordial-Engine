"""ThirdPersonCamera Module — basic orbit/follow camera for a player target.

Provides a third-person orbit camera built on public Engine Core APIs only:

- ``engine.input.InputManager`` for look input (mouse while captured + gamepad)
- ``engine.camera.camera.VirtualCamera`` for view/projection state
- ``engine.camera.camera_manager.CameraManager`` for active camera ownership
- the ECS transform proxy for reading the target entity's position

The Module owns its configuration schema (``ThirdPersonCameraConfig``) and its
lifecycle. It does NOT own player physics; it only reads the target entity's
transform through the public ECS interface. The Project composes it with a
Player Module and declares the target entity in world data.

Controls (public Core input bindings owned by this Module):

    mouse     orbit yaw / pitch (only while the mouse is captured)
    right stick  orbit yaw / pitch (frame-rate independent, always active)
    Escape    release mouse capture
    LMB       re-capture the mouse (when released and not owned by UI)
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from engine.app.module import ProjectModule
from engine.camera.camera import VirtualCamera
from engine.input import InputContext, InputContextStack
from engine.input.codes import Key, MouseButton
from engine.input.input_manager import InputManager

if TYPE_CHECKING:
    from engine.app.project_app import ProjectApp


class ThirdPersonCameraConfig:
    """ThirdPersonCamera configuration schema owned by the Module.

    The Project instantiates this with its chosen values; the Module never
    edits ProjectConfig, RenderConfig, or EngineTweaks.
    """

    __slots__ = (
        "target_entity_id",
        "distance",
        "target_height",
        "yaw",
        "pitch",
        "pitch_min",
        "pitch_max",
        "sensitivity",
        "gamepad_look_speed",
    )

    def __init__(
        self,
        target_entity_id: str = "player",
        distance: float = 5.0,
        target_height: float = 1.2,
        yaw: float = 0.0,
        pitch: float = -0.25,
        pitch_min: float = -1.2,
        pitch_max: float = 0.9,
        sensitivity: float = 0.0025,
        gamepad_look_speed: float = 2.5,
    ) -> None:
        self.target_entity_id = str(target_entity_id)
        self.distance = float(distance)
        self.target_height = float(target_height)
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self.pitch_min = float(pitch_min)
        self.pitch_max = float(pitch_max)
        self.sensitivity = float(sensitivity)
        self.gamepad_look_speed = float(gamepad_look_speed)


class ThirdPersonCamera(ProjectModule):
    """Basic third-person orbit/follow camera Module."""

    name = "ThirdPersonCamera"

    _CONTEXT_NAME = "thirdpersoncamera"

    def __init__(self, config: ThirdPersonCameraConfig | None = None) -> None:
        self.config = config if config is not None else ThirdPersonCameraConfig()
        self._camera: VirtualCamera | None = None
        self._input: InputManager | None = None
        self._context: InputContext | None = None
        self._target_id: int | None = None
        self._yaw = self.config.yaw
        self._pitch = self.config.pitch
        self._attached = False
        self._mouse_grabbed = False

    # -- lifecycle ---------------------------------------------------------

    def on_attach(self, app: "ProjectApp") -> None:
        """Bind to the active camera, resolve the target entity, register input."""
        cam = app.camera_manager.active_camera
        if cam is None:
            raise RuntimeError("ThirdPersonCamera requires an active VirtualCamera")
        self._camera = cam
        self._input = app.input_manager

        node = app.map_manager.find_entity(self.config.target_entity_id)
        if node is None or node.ecs_id is None:
            raise RuntimeError(
                f"ThirdPersonCamera target '{self.config.target_entity_id}' not found in the scene"
            )
        self._target_id = node.ecs_id

        self._register_bindings()
        self._acquire_mouse_grab(app)
        self._attached = True

        # Position the camera immediately so the first rendered frame is correct.
        self._apply_orbit(app)

    def on_fixed_update(self, app: "ProjectApp", dt: float) -> None:
        """No fixed-tick camera work; orbit is frame-time independent in on_update."""
        pass

    def on_update(self, app: "ProjectApp", dt: float) -> None:
        """Apply look input and reposition the camera around the target."""
        if self._camera is None or not self._attached or self._input is None:
            return

        input_mgr: InputManager = self._input

        # Escape releases mouse capture (owned action).
        if input_mgr.is_action_pressed("thirdperson.release_mouse"):
            self._release_mouse_grab(app)

        # Left mouse button re-captures the mouse when released, unless the UI
        # layer currently owns the click (e.g. a debug-menu widget).
        if not input_mgr.is_mouse_grabbed:
            self._mouse_grabbed = False
            if not input_mgr.ui_owns_mouse and input_mgr.is_mouse_pressed(MouseButton.LEFT):
                self._acquire_mouse_grab(app)

        # ---- Mouse orbit (only while captured) ----
        mx, my = input_mgr.mouse_delta
        if input_mgr.is_mouse_grabbed and (mx != 0.0 or my != 0.0):
            self._yaw -= mx * self.config.sensitivity
            self._pitch -= my * self.config.sensitivity
            self._clamp_pitch()

        # ---- Gamepad orbit (right stick, frame-rate independent, always active) ----
        look_x = input_mgr.get_axis("look_yaw")
        look_y = input_mgr.get_axis("look_pitch")
        if look_x != 0.0 or look_y != 0.0:
            self._yaw -= look_x * self.config.gamepad_look_speed * float(dt)
            self._pitch -= look_y * self.config.gamepad_look_speed * float(dt)
            self._clamp_pitch()

        self._apply_orbit(app)

    def on_ui(self, app: "ProjectApp") -> None:
        pass

    def on_detach(self, app: "ProjectApp") -> None:
        """Release mouse capture, pop owned context, clear references."""
        self._release_mouse_grab(app)
        if self._context is not None and self._input is not None:
            self._input.context_stack.pop_context(self._CONTEXT_NAME)
            self._context = None
        self._camera = None
        self._input = None
        self._target_id = None
        self._attached = False

    # -- public API --------------------------------------------------------

    def get_horizontal_forward(self) -> tuple[float, float, float]:
        """Returns the camera's horizontal (Y-zeroed) forward direction.

        Public API for other Modules (e.g. a Player) that need camera-relative
        movement without reaching into camera internals. This is the direction
        the camera is looking, projected onto the ground plane.
        """
        fwd = self._orbit_forward()
        flat = np.array([fwd[0], 0.0, fwd[2]], dtype=np.float32)
        n = float(np.linalg.norm(flat))
        if n <= 1e-6:
            return (0.0, 0.0, -1.0)
        flat = flat / n
        return (float(flat[0]), float(flat[1]), float(flat[2]))

    def get_horizontal_right(self) -> tuple[float, float, float]:
        """Returns the camera's horizontal right direction (public API)."""
        fwd = self._orbit_forward()
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, world_up)
        n = float(np.linalg.norm(right))
        if n <= 1e-6:
            return (1.0, 0.0, 0.0)
        right = right / n
        return (float(right[0]), float(right[1]), float(right[2]))

    # -- orbit math --------------------------------------------------------

    def _clamp_pitch(self) -> None:
        self._pitch = max(self.config.pitch_min, min(self.config.pitch_max, self._pitch))

    def _orbit_forward(self) -> np.ndarray:
        """Direction from the camera toward the target (the view direction)."""
        cy = math.cos(self._yaw)
        sy = math.sin(self._yaw)
        cp = math.cos(self._pitch)
        sp = math.sin(self._pitch)
        # Camera sits behind the target; the forward direction is the view
        # direction pointing from the camera toward the pivot.
        f = np.array([sy * cp, -sp, cy * cp], dtype=np.float32)
        n = float(np.linalg.norm(f))
        if n <= 1e-6:
            return np.array([0.0, 0.0, -1.0], dtype=np.float32)
        return f / n

    def _apply_orbit(self, app: "ProjectApp") -> None:
        """Position the camera at ``distance`` behind the target pivot and look at it."""
        if self._camera is None or self._target_id is None:
            return
        proxy = app.ecs.get_transform_proxy(self._target_id)
        pos = proxy.position
        pivot = np.array(
            [float(pos[0]), float(pos[1]) + self.config.target_height, float(pos[2])],
            dtype=np.float32,
        )

        # The camera sits opposite the view direction, at the configured distance.
        view_dir = self._orbit_forward()
        cam_pos = pivot - view_dir * self.config.distance

        self._camera.position = cam_pos
        self._camera.target = pivot
        self._camera.up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self._camera.mark_dirty()

    # -- input ownership ---------------------------------------------------

    def _register_bindings(self) -> None:
        """Register ThirdPersonCamera-owned actions and push its input context."""
        input_mgr: InputManager = self._input
        if input_mgr is None:
            return

        ctx_stack: InputContextStack = input_mgr.context_stack
        existing = ctx_stack.get_context(self._CONTEXT_NAME)
        if existing is not None:
            self._context = existing
            return

        ctx = InputContext(name=self._CONTEXT_NAME, priority=100, blocks_lower_contexts=False)
        release_binding = input_mgr.bind_action("thirdperson.release_mouse", keys=[Key.ESCAPE])
        ctx.register_action(release_binding, consume_on_trigger=False)
        ctx_stack.push_context(ctx)
        self._context = ctx

    def _acquire_mouse_grab(self, app: "ProjectApp") -> None:
        input_mgr: InputManager = self._input
        if input_mgr is None or self._mouse_grabbed:
            return
        try:
            input_mgr.set_mouse_grab(True)
            self._mouse_grabbed = True
        except Exception:
            pass

    def _release_mouse_grab(self, app: "ProjectApp") -> None:
        input_mgr: InputManager = self._input
        if input_mgr is None or not self._mouse_grabbed:
            return
        try:
            input_mgr.set_mouse_grab(False)
        except Exception:
            pass
        self._mouse_grabbed = False


__all__ = ["ThirdPersonCamera", "ThirdPersonCameraConfig"]
