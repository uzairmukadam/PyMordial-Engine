"""Tests for the Application lifecycle and engine loop."""

import engine
from engine.input.device import InputDevice


class _QuitInputDevice(InputDevice):
    def __init__(self) -> None:
        self._started = False

    def start(self) -> None:
        self._started = True

    def shutdown(self) -> None:
        self._started = False

    def begin_frame(self) -> None:
        return None

    def poll_events(self) -> tuple[object, ...]:
        return ()

    def end_frame(self) -> None:
        return None

    def process_event(self, event) -> None:
        return None

    @property
    def quit_requested(self) -> bool:
        return True


def test_app_creation():
    app = engine.Application(engine.AppConfig(name="test", fixed_hz=60.0, max_frames=0))
    assert app.config.name == "test"
    assert app.time.fixed_dt == 1 / 60
    assert app.is_running is False


def test_start_stop_shutdown_idempotent():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start()
    assert app._started is True
    app.start()  # idempotent
    app.stop()
    app.shutdown()
    app.shutdown()  # idempotent


def test_step_frame_runs_updates():
    app = engine.Application(engine.AppConfig(name="test", fixed_hz=60.0, max_frames=0))
    app.start()
    ticks = app.step(frame_time=0.016)
    assert ticks >= 0
    app.shutdown()


def test_run_respects_max_frames():
    app = engine.Application(engine.AppConfig(name="test", fixed_hz=60.0, max_frames=5))
    app.run()
    assert app.loop.total_frames == 5
    assert app.is_running is False


def test_fixed_timestep_deterministic():
    app = engine.Application(engine.AppConfig(name="test", fixed_hz=60.0, max_frames=0))
    fixed_calls = []

    class FixedModule(engine.Module):
        def on_fixed_update(self, app, dt):
            fixed_calls.append(dt)

    app.add_module("fixed", lambda: FixedModule())
    app.start()
    for _ in range(10):
        app.step(frame_time=0.016)
    app.shutdown()
    assert len(fixed_calls) >= 1
    for dt in fixed_calls:
        assert abs(dt - (1 / 60)) < 1e-6


def test_variable_update_runs():
    app = engine.Application(engine.AppConfig(name="test", fixed_hz=60.0, max_frames=0))
    update_calls = []

    class VarModule(engine.Module):
        def on_update(self, app, dt):
            update_calls.append(dt)

    app.add_module("var", lambda: VarModule())
    app.start()
    for _ in range(5):
        app.step(frame_time=0.016)
    app.shutdown()
    assert len(update_calls) == 5


def test_module_lookup():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start()
    obj = object()
    app.add_module_instance(obj, "mymod")
    assert app.has_module("mymod") is True
    assert app.get_module("mymod") is obj
    assert app.has_module("nonexistent") is False
    assert app.get_module("nonexistent") is None
    app.shutdown()


def test_shutdown_no_worker_threads_left():
    app = engine.Application(engine.AppConfig(name="test", max_frames=3))
    app.run()
    # TaskSystem should be shut down
    assert app.tasks.is_shutdown is True


def test_stop_still_allows_clean_shutdown():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start()
    app.stop()
    app.shutdown()
    assert app.tasks.is_shutdown is True


def test_quit_requested_stops_loop_and_shuts_down():
    app = engine.Application(engine.AppConfig(name="test", max_frames=5))
    app.start_input(device=_QuitInputDevice())
    app.run()
    assert app.loop.total_frames == 1
    assert app.tasks.is_shutdown is True


def test_start_window_starts_input_and_graphics():
    app = engine.Application(engine.AppConfig(name="window-test", headless=True))
    try:
        gfx = app.start_window(
            width=320, height=180, title="Title", headless=True
        )
        assert app.graphics is gfx
        assert app.input is not None
    finally:
        app.shutdown()


def test_debug_menu_registers_as_input_blocker():
    from engine.debug import MENU_GRAPHICS

    app = engine.Application(
        engine.AppConfig(name="debug-blocker-test", debug_menu=True, max_frames=0)
    )
    assert app.debug_menu is not None
    assert app.input_blocked is False
    app.debug_menu.open_menu(MENU_GRAPHICS)
    assert app.input_blocked is True
    app.debug_menu.close()
    assert app.input_blocked is False


def test_app_config_validation():
    try:
        engine.AppConfig(fixed_hz=0)
        assert False, "expected ValueError"
    except ValueError:
        pass
    try:
        engine.AppConfig(max_delta_time=-1)
        assert False, "expected ValueError"
    except ValueError:
        pass
