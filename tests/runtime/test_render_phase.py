"""Phase 2: deterministic render/present hook on the engine loop."""

import engine


def test_engine_loop_on_render_hook_runs_once_per_frame():
    app = engine.Application(engine.AppConfig(name="render-hook"))
    seen: list[float] = []
    app.loop.on_render = lambda dt: seen.append(dt)

    app.start()
    try:
        app.step(frame_time=1.0 / 60.0)
        assert len(seen) == 1
        app.step(frame_time=1.0 / 60.0)
        assert len(seen) == 2
    finally:
        app.shutdown()


def test_engine_loop_ignores_missing_render_hook():
    app = engine.Application(engine.AppConfig(name="render-hook-none"))
    app.loop.on_render = None
    app.start()
    try:
        app.step(frame_time=1.0 / 60.0)
    finally:
        app.shutdown()
