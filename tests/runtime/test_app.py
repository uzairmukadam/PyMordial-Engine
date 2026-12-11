"""Tests for the Application lifecycle and engine loop."""

import engine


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
