"""Integration test: one background task fails; loop and other tasks continue."""

import engine


def test_task_failure_does_not_stop_loop():
    app = engine.Application(engine.AppConfig(name="test", fixed_hz=60.0, max_frames=0))
    update_count = []

    class LoopModule(engine.Module):
        def on_update(self, app, dt):
            update_count.append(1)

    app.add_module("pymordial.loop", lambda: LoopModule())
    app.start()
    # Submit a failing task
    bad = app.tasks.submit(lambda: (_ for _ in ()).throw(RuntimeError("task boom")))
    bad.wait(timeout=1)
    assert bad.state is engine.TaskState.FAILED

    # Other tasks still work
    good = app.tasks.submit(lambda: 42)
    good.wait(timeout=1)
    assert good.result == 42

    # Loop continues
    for _ in range(3):
        app.step(frame_time=0.016)
    assert update_count == [1, 1, 1]

    app.shutdown()
