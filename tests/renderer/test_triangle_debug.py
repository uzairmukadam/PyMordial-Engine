"""Headless regression tests for the triangle debug visualization path."""

import numpy as np
import pytest

import engine
from engine.graphics.renderer import (
    FirstPartyRenderer,
    RendererMaterial,
    RendererSettings,
    TriangleDebugMode,
)


@pytest.mark.parametrize(
    "mode",
    [
        TriangleDebugMode.ID_COLORS,
        TriangleDebugMode.WIREFRAME,
        TriangleDebugMode.ID_COLORS_WITH_EDGES,
        TriangleDebugMode.BACKFACE_HIGHLIGHT,
        TriangleDebugMode.XRAY,
    ],
)
def test_triangle_debug_modes_render_headless(mode):
    app = engine.Application(engine.AppConfig(name="tri-debug", headless=True))
    try:
        gfx = app.start_graphics(headless=True, width=160, height=90)
        ecs = engine.World()
        entity = ecs.create_entity()
        ecs.add_transform(entity)
        ecs.set_trs(entity, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))

        settings = RendererSettings()
        settings.presentation.triangle_debug = mode
        renderer = FirstPartyRenderer(gfx, ecs, settings)
        mesh = renderer.create_box_mesh()
        renderer.register_entity(
            entity, mesh, RendererMaterial("tri", base_color=(0.6, 0.6, 0.6, 1.0))
        )
        renderer.initialize()
        renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 2.0, 5.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        view = renderer.create_view(camera)

        # Capture the HDR target right before presentation; headless contexts
        # present into the same currently-bound framebuffer which clears it.
        captured = {}
        original_present = renderer.presentation.present

        def _spy_present(*args, **kwargs):
            captured["hdr"] = gfx.readback(renderer._hdr_target)
            return original_present(*args, **kwargs)

        renderer.presentation.present = _spy_present
        renderer.render_frame(view)

        if mode is TriangleDebugMode.WIREFRAME:
            pixels = captured.get("hdr", b"")
            green_pixels = 0
            for index in range(0, len(pixels), 4):
                r, g, b = pixels[index], pixels[index + 1], pixels[index + 2]
                if g > 200 and r < 60 and b < 60:
                    green_pixels += 1
            assert green_pixels > 0, "wireframe triangle debug produced no visible green pixels"
        renderer.shutdown()
    finally:
        app.shutdown()
