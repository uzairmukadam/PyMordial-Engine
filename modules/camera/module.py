"""FlyCamera Module — first production Module for PyMordial Engine.

Provides a first-person free-flight camera using only public Engine Core APIs:

- ``engine.input.InputActions`` for semantic movement/look actions
- ``engine.camera.camera.VirtualCamera`` for view/projection state
- ``engine.camera.camera_manager.CameraManager`` for active camera ownership

The Module owns its configuration schema (``FlyCameraConfig``) and its
lifecycle. It consumes *semantic actions* (``move``, ``look``, ``look_rate``,
``move_up``, ``boost``) and never interprets physical keyboard/mouse/gamepad
controls itself. Input feel (sensitivity/inversion/dead zone) is configured in
the input action layer (see ``modules.camera.actions``), not here.

Controls (semantic actions, configured by the Project):

    move          WASD / left stick
    look          mouse delta
    look_rate     right stick
    move_up       Space / Left Ctrl
    boost         Left Shift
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


class FlyCameraConfig:
    """FlyCamera configuration schema owned by the Module.

    Only genuine camera behaviour lives here. Input feel (sensitivity,
    inversion, dead zone, device policy) belongs to the input action layer.
    """

    __slots__ = ("speed", "boost_multiplier")

    def __init__(self, speed: float = 6.0, boost_multiplier: float = 2.5) -> None:
        self.speed = float(speed)
        self.boost_multiplier = float(boost_multiplier)


class FlyCamera(ProjectModule):
    """First-person free-flight camera Module.

    Consumes semantic actions each variable frame and applies mouse look and
    dt-scaled movement to the active VirtualCamera. Mouse capture policy is
    driven by the ``release_mouse`` / ``recapture_mouse`` semantic actions.
    """

    name = "FlyCamera"

    def __init__(self) -> None:
        self.config = FlyCameraConfig()
        self._camera: VirtualCamera | None = None
        self._actions: InputActions | None = None
        self._pitch = 0.0
        self._yaw = 0.0
        self._attached = False
        self._mouse_grabbed = False

    # -- lifecycle ---------------------------------------------------------

    def on_attach(self, app: "ProjectApp") -> None:
        """Bind to the active camera and the semantic action service."""
        cam = app.camera_manager.active_camera
        if cam is None:
            raise RuntimeError("FlyCamera requires an active VirtualCamera")
        self._camera = cam
        self._actions = app.input_actions

        # Initialize yaw/pitch from current camera orientation so attachment
        # does not cause a jump.
        self._yaw, self._pitch = self._yaw_pitch_from_forward(cam.get_forward_vector())

        # Acquire mouse capture for look input.
        self._acquire_mouse_grab(app)
        self._attached = True

    def on_fixed_update(self, app: "ProjectApp", dt: float) -> None:
        """No fixed-tick camera work; movement is frame-time independent in on_update."""
        pass

    def on_update(self, app: "ProjectApp", dt: float) -> None:
        """Apply semantic look and dt-scaled movement to the active camera."""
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
        look_x, look_y = actions.value("look")
        rate_x, rate_y = actions.value("look_rate")
        if look_x != 0.0 or look_y != 0.0 or rate_x != 0.0 or rate_y != 0.0:
            self._yaw -= look_x + rate_x * float(dt)
            self._pitch += look_y + rate_y * float(dt)
            self._pitch = max(-math.pi / 2.0 + 0.01, min(math.pi / 2.0 - 0.01, self._pitch))

        # Recompute forward/right from yaw/pitch.
        forward = self._euler_forward(self._yaw, self._pitch)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(forward, world_up)
        right = right / float(np.linalg.norm(right))

        self._camera.target = self._camera.position + forward
        self._camera.up = world_up
        self._camera.mark_dirty()

        # ---- Movement (semantic, lifecycle dt) ----
        mx_v, my_v = actions.value("move")
        mv_v = actions.value("move_up")
        speed = self.config.speed
        if actions.held("boost"):
            speed *= self.config.boost_multiplier

        if mx_v != 0.0 or my_v != 0.0 or mv_v != 0.0:
            # Horizontal movement uses the camera's yaw direction (Y zeroed)
            # so W/S/A/D stay level; vertical motion is handled by move_up.
            flat_forward = np.array([forward[0], 0.0, forward[2]], dtype=np.float32)
            flat_len = float(np.linalg.norm(flat_forward))
            if flat_len > 1e-6:
                flat_forward = flat_forward / flat_len
            flat_right = np.array([right[0], 0.0, right[2]], dtype=np.float32)
            flat_right_len = float(np.linalg.norm(flat_right))
            if flat_right_len > 1e-6:
                flat_right = flat_right / flat_right_len

            move = np.zeros(3, dtype=np.float32)
            move += flat_right * float(mx_v)
            move += flat_forward * float(my_v)
            move += world_up * float(mv_v)
            length = float(np.linalg.norm(move))
            if length > 1e-6:
                move = move / length
            self._camera.position += move * speed * float(dt)
            self._camera.target = self._camera.position + forward
            self._camera.mark_dirty()

    def on_ui(self, app: "ProjectApp") -> None:
        pass

    # -- public API --------------------------------------------------------

    def get_horizontal_forward(self) -> tuple[float, float, float]:
        """Returns the camera's horizontal (Y-zeroed) forward direction.

        Public API for other Modules (e.g. a Player) that need camera-relative
        movement without reaching into camera internals.
        """
        fwd = self._euler_forward(self._yaw, self._pitch)
        flat = np.array([fwd[0], 0.0, fwd[2]], dtype=np.float32)
        n = float(np.linalg.norm(flat))
        if n <= 1e-6:
            return (0.0, 0.0, -1.0)
        flat = flat / n
        return (float(flat[0]), float(flat[1]), float(flat[2]))

    def get_horizontal_right(self) -> tuple[float, float, float]:
        """Returns the camera's horizontal right direction (public API)."""
        fwd = self._euler_forward(self._yaw, self._pitch)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, world_up)
        n = float(np.linalg.norm(right))
        if n <= 1e-6:
            return (1.0, 0.0, 0.0)
        right = right / n
        return (float(right[0]), float(right[1]), float(right[2]))

    def on_event(self, app: "ProjectApp", event) -> bool:
        """FlyCamera does not consume Project events; input is action-driven."""
        return False

    def on_detach(self, app: "ProjectApp") -> None:
        """Release mouse capture and clear references."""
        self._release_mouse_grab(app)
        self._camera = None
        self._actions = None
        self._attached = False
        self._mouse_grabbed = False

    # -- mouse capture -----------------------------------------------------

    def _acquire_mouse_grab(self, app: "ProjectApp") -> None:
        """Request mouse capture through the public input API."""
        input_mgr = app.input_manager
        if input_mgr is None or self._mouse_grabbed:
            return
        try:
            input_mgr.set_mouse_grab(True)
            self._mouse_grabbed = True
        except Exception:
            # Mouse grab is optional; look input still works via mouse_delta.
            pass

    def _release_mouse_grab(self, app: "ProjectApp") -> None:
        """Release mouse capture if this Module acquired it."""
        input_mgr = app.input_manager
        if input_mgr is None or not self._mouse_grabbed:
            return
        try:
            input_mgr.set_mouse_grab(False)
        except Exception:
            pass
        self._mouse_grabbed = False

    # -- math helpers ------------------------------------------------------

    @staticmethod
    def _euler_forward(yaw: float, pitch: float) -> np.ndarray:
        """Compute the normalized forward vector from yaw/pitch."""
        cy = math.cos(yaw)
        sy = math.sin(yaw)
        cp = math.cos(pitch)
        sp = math.sin(pitch)
        f = np.array([-sy * cp, sp, -cy * cp], dtype=np.float32)
        return f / float(np.linalg.norm(f))

    @staticmethod
    def _yaw_pitch_from_forward(forward: np.ndarray) -> tuple[float, float]:
        """Invert ``_euler_forward`` to recover yaw/pitch from a direction."""
        f = np.asarray(forward, dtype=np.float64)
        n = float(np.linalg.norm(f))
        if n <= 1e-6:
            return 0.0, 0.0
        f = f / n
        pitch = math.asin(max(-1.0, min(1.0, float(f[1]))))
        yaw = math.atan2(-float(f[0]), -float(f[2]))
        return yaw, pitch
