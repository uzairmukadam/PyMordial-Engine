"""Input foundation tests (B0): mouse capture lifecycle and gamepad normalization.

These tests exercise the public InputManager API and the FlyCamera Module's
capture handling. They use synthetic pygame events (no real hardware) and run
hermetically under the Core test suite.
"""

from __future__ import annotations

import pygame
import pytest

from engine.camera.camera import VirtualCamera
from engine.input import InputActions, InputManager
from engine.input.codes import GamepadAxis, GamepadButton, Key, MouseButton

from modules.camera import build_camera_actions


class _FakeApp:
    """Minimal ProjectApp stand-in for FlyCamera lifecycle."""

    def __init__(self, camera: VirtualCamera) -> None:
        self.camera_manager = type("CM", (), {"active_camera": camera})()
        self.input_manager = InputManager(register_defaults=True)
        self.input_actions = InputActions(self.input_manager)
        self.input_actions.add_context(build_camera_actions())


def _frame(app: _FakeApp, flycam, events: list[pygame.event.Event], dt: float = 0.016) -> None:
    app.input_manager.begin_frame()
    for e in events:
        app.input_manager.process_event(e)
    app.input_manager.update_axes()
    app.input_actions.update()
    flycam.on_update(app, dt)


def _esc() -> list[pygame.event.Event]:
    return [
        pygame.event.Event(pygame.KEYDOWN, key=Key.ESCAPE),
        pygame.event.Event(pygame.KEYUP, key=Key.ESCAPE),
    ]


def _click() -> list[pygame.event.Event]:
    return [
        pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=int(MouseButton.LEFT), pos=(0, 0)),
        pygame.event.Event(pygame.MOUSEBUTTONUP, button=int(MouseButton.LEFT), pos=(0, 0)),
    ]


# ---------------------------------------------------------------------------
# Mouse capture lifecycle
# ---------------------------------------------------------------------------


def test_mouse_capture_release_recapture_repeatable() -> None:
    """capture -> release -> recapture must work repeatedly."""
    from modules.camera import FlyCamera, FlyCameraConfig

    cam = VirtualCamera(position=(0, 3, 8), target=(0, 1, 0), fov=60)
    app = _FakeApp(cam)
    fc = FlyCamera()
    fc.config = FlyCameraConfig(speed=0.0)
    fc.on_attach(app)

    assert app.input_manager.is_mouse_grabbed is True

    for _ in range(3):
        _frame(app, fc, _esc())
        assert app.input_manager.is_mouse_grabbed is False
        _frame(app, fc, _click())
        assert app.input_manager.is_mouse_grabbed is True

    fc.on_detach(app)


def test_focus_loss_releases_capture_and_allows_recapture() -> None:
    """Window focus loss must not leave stale grab state that blocks recapture."""
    from modules.camera import FlyCamera, FlyCameraConfig

    cam = VirtualCamera(position=(0, 3, 8), target=(0, 1, 0), fov=60)
    app = _FakeApp(cam)
    fc = FlyCamera()
    fc.config = FlyCameraConfig(speed=0.0)
    fc.on_attach(app)
    assert app.input_manager.is_mouse_grabbed is True

    # Focus loss: OS releases the grab; logical state must reconcile.
    _frame(app, fc, [pygame.event.Event(pygame.WINDOWFOCUSLOST)])
    assert app.input_manager.is_mouse_grabbed is False

    # A normal click recaptures.
    _frame(app, fc, _click())
    assert app.input_manager.is_mouse_grabbed is True

    fc.on_detach(app)


def test_mouse_look_ignored_when_not_captured() -> None:
    """Mouse motion must not rotate the camera while capture is released."""
    from modules.camera import FlyCamera, FlyCameraConfig

    cam = VirtualCamera(position=(0, 3, 8), target=(0, 1, 0), fov=60)
    app = _FakeApp(cam)
    fc = FlyCamera()
    fc.config = FlyCameraConfig(speed=0.0)
    fc.on_attach(app)
    app.input_manager.is_mouse_grabbed = False

    before = cam.get_forward_vector().copy()
    _frame(app, fc, [pygame.event.Event(pygame.MOUSEMOTION, pos=(0, 0), rel=(100, 100), buttons=(0, 0, 0))])
    import numpy as np

    assert np.allclose(cam.get_forward_vector(), before)

    fc.on_detach(app)


def test_set_mouse_grab_clears_stale_delta() -> None:
    """Re-grabbing clears accumulated mouse delta to avoid a look jump."""
    im = InputManager(register_defaults=True)
    im.mouse_delta = (500, 500)
    im.set_mouse_grab(True)
    assert im.mouse_delta == (0, 0)


# ---------------------------------------------------------------------------
# Gamepad normalization
# ---------------------------------------------------------------------------


def test_gamepad_left_stick_normalized_movement() -> None:
    """Left stick produces normalized movement axes."""
    im = InputManager(register_defaults=True)
    im.process_event(pygame.event.Event(pygame.JOYAXISMOTION, axis=int(GamepadAxis.LEFT_STICK_X), value=32767))
    im.update_axes()
    assert im.get_axis("move_right") == pytest.approx(1.0, abs=1e-3)


def test_gamepad_right_stick_normalized_look() -> None:
    """Right stick produces normalized look axes."""
    im = InputManager(register_defaults=True)
    im.process_event(pygame.event.Event(pygame.JOYAXISMOTION, axis=int(GamepadAxis.RIGHT_STICK_X), value=32767))
    im.update_axes()
    assert im.get_axis("look_yaw") == pytest.approx(1.0, abs=1e-3)


def test_gamepad_deadzone_zeroes_small_input() -> None:
    """Input inside the deadzone reads as zero (no drift)."""
    im = InputManager(register_defaults=True)
    im.process_event(pygame.event.Event(pygame.JOYAXISMOTION, axis=int(GamepadAxis.LEFT_STICK_X), value=3000))
    im.update_axes()
    assert im.get_axis("move_right") == 0.0


def test_gamepad_jump_button() -> None:
    """The south face button (A) triggers the jump action."""
    im = InputManager(register_defaults=True)
    im.process_event(pygame.event.Event(pygame.JOYBUTTONDOWN, button=int(GamepadButton.A)))
    im.update_axes()
    assert im.is_action_pressed("jump") is True


def test_gamepad_look_works_while_mouse_released() -> None:
    """Gamepad look must operate even when the mouse is not captured."""
    from modules.camera import FlyCamera, FlyCameraConfig

    cam = VirtualCamera(position=(0, 3, 8), target=(0, 1, 0), fov=60)
    app = _FakeApp(cam)
    fc = FlyCamera()
    fc.config = FlyCameraConfig(speed=0.0)
    fc.on_attach(app)
    app.input_manager.is_mouse_grabbed = False

    before = cam.get_forward_vector().copy()
    _frame(
        app,
        fc,
        [pygame.event.Event(pygame.JOYAXISMOTION, axis=int(GamepadAxis.RIGHT_STICK_X), value=32767)],
        dt=0.1,
    )
    import numpy as np

    assert not np.allclose(cam.get_forward_vector(), before)

    fc.on_detach(app)
