"""Core-only smoke test: headless deferred frame plus 2D overlay/UI.

Uses only `engine` Core APIs (no module/provider package imports).
"""

import numpy as np

import engine
from engine.graphics.renderer import (
    Renderer,
    RendererMaterial,
    RendererSettings,
    RenderLight,
    UIRect,
    UIText,
)


def test_core_only_deferred_frame_with_overlay():
    app = engine.Application(engine.AppConfig(name="core-only-smoke", headless=True))
    try:
        gfx = app.start_graphics(headless=True)
        ecs = engine.World()
        entity = ecs.create_entity()
        ecs.add_transform(entity)
        ecs.set_trs(
            entity, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0)
        )

        renderer = Renderer(gfx, ecs, RendererSettings())
        mesh = renderer.create_box_mesh()
        renderer.register_entity(
            entity,
            mesh,
            RendererMaterial("smoke", base_color=(0.5, 0.6, 0.7, 1.0)),
        )
        renderer.register_scene_light(
            RenderLight(
                kind="directional",
                direction=(0.0, -1.0, 0.0),
                color=(1.0, 1.0, 1.0),
                intensity=2.0,
            )
        )
        renderer.initialize()
        renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 2.0, 6.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        view = renderer.create_view(camera)

        ui = getattr(renderer, "ui_renderer", None)
        if ui is not None:
            ui.add_rect(
                UIRect(x=4.0, y=4.0, width=64.0, height=24.0, color=(0.0, 0.0, 0.0, 0.6))
            )
            ui.add_text(
                UIText(x=8.0, y=8.0, text="smoke", font_size=14.0, color=(1.0, 1.0, 1.0, 1.0))
            )

        diagnostics = renderer.render_frame(view)
        assert diagnostics.visible_instances == 1

        data = gfx.readback(renderer._hdr_target)
        assert data
        renderer.shutdown()
    finally:
        app.shutdown()


def test_render_camera_syncs_aspect_and_renders():
    app = engine.Application(engine.AppConfig(name="render-camera-smoke", headless=True))
    try:
        gfx = app.start_graphics(width=320, height=180, headless=True)
        renderer = Renderer(gfx, app.ecs, RendererSettings())
        renderer.initialize()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 2.0, 6.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            aspect=1.0,
        )
        diagnostics = renderer.render_camera(camera)
        assert abs(camera.aspect - (320.0 / 180.0)) < 1e-4
        assert diagnostics is not None
        renderer.shutdown()
    finally:
        app.shutdown()
