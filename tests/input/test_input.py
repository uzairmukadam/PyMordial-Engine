"""Input Core tests.

Tests the Input API without requiring a real window/display by feeding
backend events directly through Input.process_event(). This isolates the
PyMordial input logic from the pygame backend while still exercising real
pygame event objects.
"""

import pygame

import engine
from engine.input import Input, Key, MouseButton


def _make_key_event(key_code, pressed: bool):
    etype = pygame.KEYDOWN if pressed else pygame.KEYUP
    return pygame.event.Event(etype, key=key_code)


def _make_mouse_button_event(button_code, pressed: bool):
    etype = pygame.MOUSEBUTTONDOWN if pressed else pygame.MOUSEBUTTONUP
    return pygame.event.Event(etype, button=button_code)


def _make_mouse_motion(x, y, dx, dy):
    return pygame.event.Event(pygame.MOUSEMOTION, pos=(x, y), rel=(dx, dy))


def _make_mouse_wheel(x, y):
    return pygame.event.Event(pygame.MOUSEWHEEL, x=x, y=y)


# --------------------------------------------------------------------------- #
# Initialization / optional
# --------------------------------------------------------------------------- #


def test_input_initialization():
    inp = Input()
    inp.start()
    assert inp.device is not None
    inp.shutdown()


def test_input_optional_unused():
    """Input must not need to initialize when unused."""
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    assert app.input is None
    app.start()
    app.shutdown()


# --------------------------------------------------------------------------- #
# Key transitions
# --------------------------------------------------------------------------- #


def test_key_pressed_down_released_transitions():
    inp = Input()
    inp.start()
    inp.begin_frame()
    inp.process_event(_make_key_event(pygame.K_SPACE, True))
    assert inp.key_pressed(Key.SPACE) is True
    assert inp.key_down(Key.SPACE) is True
    assert inp.key_released(Key.SPACE) is False
    inp.end_frame()

    # Next frame: still held, no new press/release.
    inp.begin_frame()
    assert inp.key_pressed(Key.SPACE) is False
    assert inp.key_down(Key.SPACE) is True
    assert inp.key_released(Key.SPACE) is False
    inp.end_frame()

    # Release.
    inp.begin_frame()
    inp.process_event(_make_key_event(pygame.K_SPACE, False))
    assert inp.key_pressed(Key.SPACE) is False
    assert inp.key_down(Key.SPACE) is False
    assert inp.key_released(Key.SPACE) is True
    inp.end_frame()

    # After release, no lingering state.
    inp.begin_frame()
    assert inp.key_pressed(Key.SPACE) is False
    assert inp.key_down(Key.SPACE) is False
    assert inp.key_released(Key.SPACE) is False
    inp.end_frame()
    inp.shutdown()


def test_transient_reset_between_frames():
    """Pressed/released must not persist across frames without new events."""
    inp = Input()
    inp.start()
    inp.begin_frame()
    inp.process_event(_make_key_event(pygame.K_a, True))
    assert inp.key_pressed(Key.A) is True
    inp.end_frame()

    inp.begin_frame()
    assert inp.key_pressed(Key.A) is False
    assert inp.key_down(Key.A) is True
    inp.end_frame()
    inp.shutdown()


def test_multiple_simultaneous_keys():
    inp = Input()
    inp.start()
    inp.begin_frame()
    inp.process_event(_make_key_event(pygame.K_w, True))
    inp.process_event(_make_key_event(pygame.K_a, True))
    inp.process_event(_make_key_event(pygame.K_s, True))
    inp.process_event(_make_key_event(pygame.K_d, True))
    assert inp.key_down(Key.W) is True
    assert inp.key_down(Key.A) is True
    assert inp.key_down(Key.S) is True
    assert inp.key_down(Key.D) is True
    assert inp.key_pressed(Key.W) is True
    assert inp.key_pressed(Key.A) is True
    inp.end_frame()
    inp.shutdown()


# --------------------------------------------------------------------------- #
# Mouse
# --------------------------------------------------------------------------- #


def test_mouse_button_transitions():
    inp = Input()
    inp.start()
    inp.begin_frame()
    inp.process_event(_make_mouse_button_event(pygame.BUTTON_LEFT, True))
    assert inp.mouse_button_pressed(MouseButton.LEFT) is True
    assert inp.mouse_button_down(MouseButton.LEFT) is True
    assert inp.mouse_button_released(MouseButton.LEFT) is False
    inp.end_frame()

    inp.begin_frame()
    inp.process_event(_make_mouse_button_event(pygame.BUTTON_LEFT, False))
    assert inp.mouse_button_released(MouseButton.LEFT) is True
    assert inp.mouse_button_down(MouseButton.LEFT) is False
    inp.end_frame()
    inp.shutdown()


def test_mouse_motion_and_delta():
    inp = Input()
    inp.start()
    inp.begin_frame()
    inp.process_event(_make_mouse_motion(100, 200, 10, -5))
    x, y = inp.mouse_position()
    dx, dy = inp.mouse_delta()
    assert x == 100.0
    assert y == 200.0
    assert dx == 10.0
    assert dy == -5.0
    inp.end_frame()

    # Delta resets next frame.
    inp.begin_frame()
    dx, dy = inp.mouse_delta()
    assert dx == 0.0
    assert dy == 0.0
    inp.end_frame()
    inp.shutdown()


def test_mouse_scroll():
    inp = Input()
    inp.start()
    inp.begin_frame()
    inp.process_event(_make_mouse_wheel(0, 3))
    sx, sy = inp.mouse_scroll()
    assert sx == 0.0
    assert sy == 3.0
    inp.end_frame()

    inp.begin_frame()
    sx, sy = inp.mouse_scroll()
    assert sx == 0.0
    assert sy == 0.0
    inp.end_frame()
    inp.shutdown()


# --------------------------------------------------------------------------- #
# Snapshot
# --------------------------------------------------------------------------- #


def test_snapshot_contains_state():
    inp = Input()
    inp.start()
    inp.begin_frame()
    inp.process_event(_make_key_event(pygame.K_SPACE, True))
    inp.process_event(_make_mouse_button_event(pygame.BUTTON_RIGHT, True))
    inp.process_event(_make_mouse_motion(10, 20, 1, 2))
    state = inp.snapshot()
    assert state.keyboard.keys[Key.SPACE].down is True
    assert state.keyboard.keys[Key.SPACE].pressed is True
    assert state.mouse.buttons[MouseButton.RIGHT].down is True
    assert state.mouse.x == 10.0
    assert state.mouse.y == 20.0
    assert state.mouse.dx == 1.0
    assert state.mouse.dy == 2.0
    inp.end_frame()
    inp.shutdown()


# --------------------------------------------------------------------------- #
# Runtime lifecycle integration
# --------------------------------------------------------------------------- #


def test_input_app_lifecycle():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    assert app.input is None
    inp = app.start_input()
    assert inp is app.input
    app.start()
    app.step(frame_time=1.0 / 60.0)
    app.shutdown()
    assert app.input is None


def test_input_restart():
    app1 = engine.Application(engine.AppConfig(name="a", max_frames=0))
    app1.start_input()
    app1.shutdown()
    app2 = engine.Application(engine.AppConfig(name="b", max_frames=0))
    app2.start_input()
    app2.shutdown()


# --------------------------------------------------------------------------- #
# Backend event isolation
# --------------------------------------------------------------------------- #


def test_unknown_event_ignored():
    inp = Input()
    inp.start()
    inp.begin_frame()
    # A non-input pygame event should not affect input state.
    inp.process_event(pygame.event.Event(pygame.QUIT))
    assert inp.key_pressed(Key.SPACE) is False
    assert inp.mouse_button_pressed(MouseButton.LEFT) is False
    inp.end_frame()
    inp.shutdown()


def test_key_code_isolation():
    """PyMordial key identifiers are backend-neutral; unknown pygame keys map
    to UNKNOWN and do not affect named keys."""
    inp = Input()
    inp.start()
    inp.begin_frame()
    # Feed an unknown pygame key code.
    inp.process_event(pygame.event.Event(pygame.KEYDOWN, key=99999))
    assert inp.key_pressed(Key.SPACE) is False
    inp.end_frame()
    inp.shutdown()


# --------------------------------------------------------------------------- #
# Persistent mouse capture and focus safety
# --------------------------------------------------------------------------- #


def test_persistent_mouse_capture_focus_and_shutdown(monkeypatch):
    grab_calls: list[bool] = []
    visible_calls: list[bool] = []
    monkeypatch.setattr(pygame.event, "set_grab", lambda value: grab_calls.append(bool(value)))
    monkeypatch.setattr(pygame.mouse, "set_visible", lambda value: visible_calls.append(bool(value)))

    inp = Input()
    inp.start()
    inp.set_mouse_captured(True)
    assert inp.mouse_captured is True
    assert grab_calls[-1] is True
    assert visible_calls[-1] is False

    # First motion after enabling capture is discarded to avoid initial jump.
    inp.begin_frame()
    inp.process_event(_make_mouse_motion(100, 100, 50, -30))
    assert inp.mouse_delta() == (0.0, 0.0)
    inp.process_event(_make_mouse_motion(110, 105, 10, 5))
    assert inp.mouse_delta() == (10.0, 5.0)
    inp.end_frame()

    # Mouse button release and Escape do not release capture.
    inp.begin_frame()
    inp.process_event(_make_mouse_button_event(1, False))
    inp.process_event(_make_key_event(pygame.K_ESCAPE, True))
    assert inp.mouse_captured is True
    assert grab_calls[-1] is True
    assert visible_calls[-1] is False
    inp.end_frame()

    # Focus loss releases OS grab, restores cursor, stops mouse delta, and clears held keys/buttons.
    inp.begin_frame()
    inp.process_event(_make_key_event(pygame.K_w, True))
    inp.process_event(_make_mouse_button_event(1, True))
    assert inp.key_down(Key.W) is True
    assert inp.mouse_button_down(MouseButton.LEFT) is True
    inp.process_event(pygame.event.Event(pygame.WINDOWFOCUSLOST))
    assert inp.mouse_captured is False
    assert inp.key_down(Key.W) is False
    assert inp.mouse_button_down(MouseButton.LEFT) is False
    assert grab_calls[-1] is False
    assert visible_calls[-1] is True
    inp.process_event(_make_mouse_motion(200, 200, 40, -20))
    assert inp.mouse_delta() == (0.0, 0.0)
    inp.end_frame()

    # Focus regain restores capture and discards stale first delta.
    inp.begin_frame()
    inp.process_event(pygame.event.Event(pygame.WINDOWFOCUSGAINED))
    assert inp.mouse_captured is True
    assert grab_calls[-1] is True
    assert visible_calls[-1] is False
    inp.process_event(_make_mouse_motion(150, 150, -80, 60))
    assert inp.mouse_delta() == (0.0, 0.0)
    inp.process_event(_make_mouse_motion(155, 152, 5, 2))
    assert inp.mouse_delta() == (5.0, 2.0)
    inp.end_frame()

    # Shutdown restores normal cursor and releases grab.
    inp.shutdown()
    assert inp.mouse_captured is False
    assert grab_calls[-1] is False
    assert visible_calls[-1] is True
