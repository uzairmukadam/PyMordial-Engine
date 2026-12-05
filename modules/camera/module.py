"""FlyCamera Module — first production Module for PyMordial Engine.

Provides a first-person free-flight camera using only public Engine Core APIs:

- ``engine.input.InputManager`` for movement/look input (owned bindings +
  input context)
- ``engine.camera.camera.VirtualCamera`` for view/projection state
- ``engine.camera.camera_manager.CameraManager`` for active camera ownership

The Module owns its configuration schema (``FlyCameraConfig``), its input
bindings/context, and its lifecycle. The Project chooses the configuration
values and whether to load the Module.

Controls (public Core input bindings owned by this Module):

    W / S     forward / backward
    A / D     strafe right / left
    Space     move up
    LCTRL     move down
    mouse     yaw / pitch (requires mouse capture)
    Escape    release mouse capture
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from engine.app.module import ProjectModule
from engine.camera.camera import VirtualCamera
from engine.input import InputContext, InputContextStack
from engine.input.codes import Key
from engine.input.input_manager import InputManager

if TYPE_CHECKING:
    from engine.app.project_app import ProjectApp


class FlyCameraConfig:
    """FlyCamera configuration schema owned by the Module.

    The Project instantiates this with its chosen values; the Module never
    edits ProjectConfig, RenderConfig, or EngineTweaks.
    """

    __slots__ = ("speed", "sensitivity")

    def __init__(self, speed: float = 6.0, sensitivity: float = 0.002) -> None:
        self.speed = float(speed)
        self.sensitivity = float(sensitivity)


class FlyCamera(ProjectModule):
    """First-person free-flight camera Module.

    Registers its own input bindings on attach, applies mouse look and
    dt-scaled movement to the active VirtualCamera each variable frame, and
    releases all Module-owned input state on detach. No private Core or
    Project access.
    """

    name = "FlyCamera"

    # Input context name owned by this Module.
    _CONTEXT_NAME = "flycamera"

    def __init__(self) -> None:
        self.config = FlyCameraConfig()
        self._camera: VirtualCamera | None = None
        self._input: InputManager | None = None
        self._context: InputContext | None = None
        self._pitch = 0.0
        self._yaw = 0.0
        self._attached = False
        self._mouse_grabbed = False

    # -- lifecycle ---------------------------------------------------------

    def on_attach(self, app: "ProjectApp") -> None:
        """Bind to the active camera, register owned input bindings, capture mouse."""
        cam = app.camera_manager.active_camera
        if cam is None:
            raise RuntimeError("FlyCamera requires an active VirtualCamera")
        self._camera = cam
        self._input = app.input_manager

        # Initialize yaw/pitch from current camera orientation so attachment
        # does not cause a jump.
        self._yaw, self._pitch = self._yaw_pitch_from_forward(cam.get_forward_vector())

        # Register owned input bindings and push the context.
        self._register_bindings()

        # Acquire mouse capture for look input.
        self._acquire_mouse_grab(app)
        self._attached = True

    def on_fixed_update(self, app: "ProjectApp", dt: float) -> None:
        """No fixed-tick camera work; movement is frame-time independent in on_update."""
        pass

    def on_update(self, app: "ProjectApp", dt: float) -> None:
        """Apply mouse look and dt-scaled movement to the active camera.

        Uses the lifecycle ``dt`` as the canonical movement timestep.
        """
        if self._camera is None or not self._attached or self._input is None:
            return

        input_mgr: InputManager = self._input

        # Escape releases mouse capture (owned action).
        if input_mgr.is_action_pressed("flycam.release_mouse"):
            self._release_mouse_grab(app)

        # ---- Mouse look (public mouse_delta attribute) ----
        mx, my = input_mgr.mouse_delta
        if mx != 0.0 or my != 0.0:
            self._yaw += mx * self.config.sensitivity
            self._pitch += my * self.config.sensitivity
            self._pitch = max(-math.pi / 2.0 + 0.01, min(math.pi / 2.0 - 0.01, self._pitch))

        # Recompute forward/right from yaw/pitch.
        forward = self._euler_forward(self._yaw, self._pitch)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(forward, world_up)
        right = right / float(np.linalg.norm(right))

        self._camera.target = self._camera.position + forward
        self._camera.up = world_up
        self._camera.mark_dirty()

        # ---- Movement (lifecycle dt, frame-time independent) ----
        mx_v = input_mgr.get_axis("flycam.move_right")
        my_v = input_mgr.get_axis("flycam.move_forward")
        mv_v = input_mgr.get_axis("flycam.move_up")

        move = np.zeros(3, dtype=np.float32)
        if mx_v != 0.0 or my_v != 0.0 or mv_v != 0.0:
            # Horizontal movement uses the camera's yaw direction (Y zeroed)
            # so W/S/A/D stay level; vertical motion is handled by Space/LCTRL.
            flat_forward = np.array([forward[0], 0.0, forward[2]], dtype=np.float32)
            flat_len = float(np.linalg.norm(flat_forward))
            if flat_len > 1e-6:
                flat_forward = flat_forward / flat_len
            flat_right = np.array([right[0], 0.0, right[2]], dtype=np.float32)
            flat_right_len = float(np.linalg.norm(flat_right))
            if flat_right_len > 1e-6:
                flat_right = flat_right / flat_right_len

            move += flat_right * float(mx_v)
            move += flat_forward * float(my_v)
            move += world_up * float(mv_v)
            length = float(np.linalg.norm(move))
            if length > 1e-6:
                move = move / length
            self._camera.position += move * self.config.speed * float(dt)
            self._camera.target = self._camera.position + forward
            self._camera.mark_dirty()

            # Print movement "after" line once the mutation is applied.
            if getattr(app, "camera_diagnostic", False) and self._diag_movement_traced:
                cam = self._camera
                print(
                    "[CAM-TRACE] fly.after id=%s position=%s target=%s"
                    % (
                        id(cam),
                        tuple(round(float(v), 4) for v in cam.position),
                        tuple(round(float(v), 4) for v in cam.target),
                    )
                )
                # Keep the flag set so subsequent movement frames are not re-traced.

    def _trace_movement(
        self,
        app: "ProjectApp",
        mx_v: float,
        my_v: float,
        mv_v: float,
        dt: float,
        forward: np.ndarray,
        right: np.ndarray,
        world_up: np.ndarray,
    ) -> None:
        """Print one-shot camera movement trace when diagnostic mode is on."""
        if not getattr(app, "camera_diagnostic", False):
            return
        if self._diag_movement_traced:
            return

        cam = self._camera
        if cam is None:
            return

        # Compute the movement vector that will be applied (mirrors the code below).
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
        distance = self.config.speed * float(dt)

        self._diag_movement_traced = True
        # Correlate this frame with manager/render traces.
        app._cam_diag_frame_token = True
        print(
            "[CAM-TRACE] fly.before id=%s position=%s target=%s"
            % (id(cam), tuple(round(float(v), 4) for v in cam.position), tuple(round(float(v), 4) for v in cam.target))
        )
        print(
            "[CAM-TRACE] fly.input id=%s forward=%.4f right=%.4f up=%.4f dt=%.4f"
            % (id(cam), float(my_v), float(mx_v), float(mv_v), float(dt))
        )
        print(
            "[CAM-TRACE] fly.vector id=%s direction=%s distance=%.4f"
            % (
                id(cam),
                tuple(round(float(v), 4) for v in move),
                float(distance),
            )
        )

    def _trace_look(self, app: "ProjectApp", mx: float, my: float) -> None:
        """Print one-shot camera look trace when diagnostic mode is on."""
        if not getattr(app, "camera_diagnostic", False):
            return
        if self._diag_look_traced:
            return

        cam = self._camera
        if cam is None:
            return

        self._diag_look_traced = True
        # Correlate this frame with manager/render traces.
        app._cam_diag_frame_token = True
        forward_before = cam.get_forward_vector()
        print(
            "[CAM-TRACE] look.before id=%s target=%s forward=%s"
            % (
                id(cam),
                tuple(round(float(v), 4) for v in cam.target),
                tuple(round(float(v), 4) for v in forward_before),
            )
        )
        print(
            "[CAM-TRACE] look.input id=%s mouse_delta=(%.4f, %.4f)" % (id(cam), float(mx), float(my))
        )

    def on_ui(self, app: "ProjectApp") -> None:
        pass

    def on_event(self, app: "ProjectApp", event) -> bool:
        """Escape releases mouse capture."""
        if self._input is None:
            return False
        # Escape is handled via the input system below; keep on_event a no-op
        # so the Module does not swallow Project events.
        return False

    def on_detach(self, app: "ProjectApp") -> None:
        """Release mouse capture, pop owned context, clear references."""
        self._release_mouse_grab(app)
        if self._context is not None and self._input is not None:
            self._input.context_stack.pop_context(self._CONTEXT_NAME)
            self._context = None
        self._camera = None
        self._input = None
        self._attached = False
        self._mouse_grabbed = False

    # -- input ownership ---------------------------------------------------

    def _register_bindings(self) -> None:
        """Register FlyCamera-owned axes/actions and push its input context."""
        input_mgr: InputManager = self._input
        if input_mgr is None:
            return

        ctx_stack: InputContextStack = input_mgr.context_stack

        # Avoid duplicate registration on re-attach.
        existing = ctx_stack.get_context(self._CONTEXT_NAME)
        if existing is not None:
            self._context = existing
            return

        ctx = InputContext(name=self._CONTEXT_NAME, priority=100, blocks_lower_contexts=False)

        # Movement axes (digital keys). Capture public binding return values.
        fwd_binding = input_mgr.bind_axis(
            "flycam.move_forward",
            pos_key=Key.W,
            neg_key=Key.S,
        )
        right_binding = input_mgr.bind_axis(
            "flycam.move_right",
            pos_key=Key.D,
            neg_key=Key.A,
        )
        up_binding = input_mgr.bind_axis(
            "flycam.move_up",
            pos_key=Key.SPACE,
            neg_key=Key.LCTRL,
        )

        ctx.register_axis(fwd_binding)
        ctx.register_axis(right_binding)
        ctx.register_axis(up_binding)

        # Escape releases mouse capture (owned action, not consumed by lower layers).
        release_binding = input_mgr.bind_action("flycam.release_mouse", keys=[Key.ESCAPE])
        ctx.register_action(release_binding, consume_on_trigger=False)

        # Push the context so FlyCamera input is active during gameplay.
        ctx_stack.push_context(ctx)
        self._context = ctx

    def _acquire_mouse_grab(self, app: "ProjectApp") -> None:
        """Request mouse capture through the public input API."""
        input_mgr: InputManager = self._input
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
        input_mgr: InputManager = self._input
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
