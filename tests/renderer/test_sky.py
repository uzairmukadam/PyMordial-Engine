"""Headless sky rendering test for the built-in procedural atmosphere pass."""

import numpy as np

import engine
from engine.graphics.renderer import FirstPartyRenderer, RendererSettings, SkySettings


def test_procedural_sky_renders_gradient_and_clouds():
    app = engine.Application(engine.AppConfig(name="sky-test", headless=True))
    try:
        gfx = app.start_graphics(headless=True, width=160, height=90)
        ecs = engine.World()
        renderer = FirstPartyRenderer(gfx, ecs, RendererSettings())
        renderer.sky_settings = SkySettings(
            enabled=True,
            sun_direction=(0.2, 0.6, -0.6),
            cloud_coverage=0.5,
        )
        renderer.initialize()
        renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            target=np.array([0.0, 0.2, -1.0], dtype=np.float32),
        )
        renderer.render_frame(renderer.create_view(camera))
        data = np.frombuffer(
            gfx.readback(renderer._direct_radiance_snapshot_target), dtype=np.uint8
        ).reshape(90, 160, 4)
        rgb = data[:, :, :3]
        unique = np.unique(rgb.reshape(-1, 3), axis=0)
        assert len(unique) > 500, "sky is not rendering a gradient/clouds"
        top = rgb[5:10].astype(np.int32).mean(axis=0)
        bottom = rgb[80:85].astype(np.int32).mean(axis=0)
        assert not np.allclose(top, bottom, atol=2.0)
        assert rgb.max() > 0
        renderer.shutdown()
    finally:
        app.shutdown()
