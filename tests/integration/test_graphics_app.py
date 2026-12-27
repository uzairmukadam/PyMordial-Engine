"""Graphics + Application integration tests."""

import engine


def test_application_graphics_lifecycle():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    gfx = app.start_graphics(headless=True)
    assert gfx is app.graphics
    app.start()
    gfx.begin_frame()
    gfx.clear()
    gfx.end_frame()
    app.shutdown()
    assert app.graphics is None


def test_graphics_restart():
    app1 = engine.Application(engine.AppConfig(name="a", max_frames=0))
    app1.start_graphics(headless=True)
    app1.shutdown()
    app2 = engine.Application(engine.AppConfig(name="b", max_frames=0))
    app2.start_graphics(headless=True)
    app2.shutdown()
