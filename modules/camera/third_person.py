"""ThirdPersonCamera Module — basic orbit/follow camera for a player target.

Provides a third-person orbit camera built on public Engine Core APIs only:

- ``engine.input.InputActions`` for semantic look actions
- ``engine.camera.camera.VirtualCamera`` for view/projection state
- ``engine.camera.camera_manager.CameraManager`` for active camera ownership
- the ECS transform proxy for reading the target entity's position

The Module owns its configuration schema (``ThirdPersonCameraConfig``) and its
lifecycle. It does NOT own player physics; it only reads the target entity's
transform through the public ECS interface. It consumes *semantic actions*
(``look``, ``look_rate``, ``release_mouse``, ``recapture_mouse``) and never
interprets physical devices itself. Input feel (sensitivity/inversion/dead
zone) is configured in the input action layer (see ``modules.camera.actions``).

Controls (semantic actions, configured by the Project):

    look          mouse delta
    look_rate     right stick
    release_mouse Escape
    recapture_mouse Left mouse button
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from engine.app.module import ProjectModule
from engine.camera.camera import VirtualCamera
from engine.input import InputActions

if TYPE_CHECKING:
    from engine.app.project_app import ProjectApp


class ThirdPersonCameraConfig:
    """ThirdPersonCamera configuration schema owned by the Module.

    Only genuine camera behaviour lives here. Input feel (sensitivity,
    inversion, dead zone, device policy) belongs to the input action layer.
    """

    __slots__ = (
        "target_entity_id",
        "distance",
        "target_height",
        "yaw",
        "pitch",
        "pitch_min",
        "pitch_max",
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
    ) -> None:
        self.target_entity_id = str(target_entity_id)
        self.distance = float(distance)
        self.target_height = float(target_height)
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self.pitch_min = float(pitch_min)
        self.pitch_max = float(pitch_max)


class ThirdPersonCamera(ProjectModule):
    """Basic third-person orbit/follow camera Module."""

    name = "ThirdPersonCamera"

    def __init__(self, config: ThirdPersonCameraConfig | None = None) -> None:
        self.config = config if config is not None else ThirdPersonCameraConfig()
        self._camera: VirtualCamera | None = None
        self._actions: InputActions | None = None
        self._target_provider = None
        self._yaw = self.config.yaw
        self._pitch = self.config.pitch
        self._attached = False
        self._mouse_grabbed = False

    # -- lifecycle ---------------------------------------------------------

    def on_attach(self, app: "ProjectApp") -> None:
        """Bind to the active camera and resolve the runtime player target provider."""
        cam = app.camera_manager.active_camera
        if cam is None:
            raise RuntimeError("ThirdPersonCamera requires an active VirtualCamera")
        self._camera = cam
        self._actions = app.input_actions

        # The target provider (Player Module) is resolved lazily so module
        # attach order does not matter and Map-bounded player recreation is
        # picked up automatically.
        self._target_provider = self._find_player_module(app)

        self._acquire_mouse_grab(app)
        self._attached = True

        # Position the camera immediately so the first rendered frame is correct.
        self._apply_orbit(app)

    def on_fixed_update(self, app: "ProjectApp", dt: float) -> None:
        """No fixed-tick camera work; orbit is frame-time independent in on_update."""
        pass

    def on_update(self, app: "ProjectApp", dt: float) -> None:
        """Apply semantic look input and reposition the camera around the target."""
        if self._camera is None or not self._attached or self._actions is None:
            return

        actions: InputActions = self._actions
        input_mgr = app.input_manager

        # Escape releases mouse capture (semantic action).
        if actions.pressed("release_mouse"):
            self._release_mouse_grab(app)

        # Left mouse button re-captures the mouse when released, unless the UI
        # layer currently owns the click (e.g. a debug-menu widget).
        if not input_mgr.is_mouse_grabbed:
            self._mouse_grabbed = False
            if not input_mgr.ui_owns_mouse and actions.pressed("recapture_mouse"):
                self._acquire_mouse_grab(app)

        # ---- Look (semantic) ----
        # ``look`` is a per-frame mouse delta (already sensitivity-scaled and
        # Y-corrected by the binding). ``look_rate`` is a gamepad angular
        # velocity that must be scaled by dt to stay frame-rate independent.
        # The orbit convention uses +pitch = look down, so a positive (up) look
        # value decreases pitch.
        look_x, look_y = actions.value("look")
        rate_x, rate_y = actions.value("look_rate")
        if look_x != 0.0 or look_y != 0.0 or rate_x != 0.0 or rate_y != 0.0:
            self._yaw -= look_x + rate_x * float(dt)
            self._pitch -= look_y + rate_y * float(dt)
            self._clamp_pitch()

        self._apply_orbit(app)

    def on_ui(self, app: "ProjectApp") -> None:
        pass

    def on_detach(self, app: "ProjectApp") -> None:
        """Release mouse capture and clear references."""
        self._release_mouse_grab(app)
        self._camera = None
        self._actions = None
        self._target_provider = None
        self._attached = False

    @staticmethod
    def _find_player_module(app: "ProjectApp"):
        """Locate the Player Module that provides runtime player state."""
        for module in getattr(app, "_modules", ()):
            if hasattr(module, "get_position") and hasattr(module, "entity_id"):
                return module
        return None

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
        if self._camera is None:
            return
        if self._target_provider is None:
            self._target_provider = self._find_player_module(app)
        if self._target_provider is None:
            return
        pos = self._target_provider.get_position()
        if pos is None:
            return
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

    # -- mouse capture -----------------------------------------------------

    def _acquire_mouse_grab(self, app: "ProjectApp") -> None:
        input_mgr = app.input_manager
        if input_mgr is None or self._mouse_grabbed:
            return
        try:
            input_mgr.set_mouse_grab(True)
            self._mouse_grabbed = True
        except Exception:
            pass

    def _release_mouse_grab(self, app: "ProjectApp") -> None:
        input_mgr = app.input_manager
        if input_mgr is None or not self._mouse_grabbed:
            return
        try:
            input_mgr.set_mouse_grab(False)
        except Exception:
            pass
        self._mouse_grabbed = False


__all__ = ["ThirdPersonCamera", "ThirdPersonCameraConfig"]
