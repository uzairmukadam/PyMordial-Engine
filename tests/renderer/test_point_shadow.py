"""Regression test: shadowed point lights must not leak out of opaque enclosures."""

import numpy as np

import engine
from engine.graphics.renderer import (
    FirstPartyRenderer,
    RendererMaterial,
    RendererSettings,
    RenderLight,
)


def _render_hdr_stats(cast_shadow: bool) -> tuple[int, int]:
    app = engine.Application(engine.AppConfig(name="point-shadow-test", headless=True))
    try:
        gfx = app.start_graphics(headless=True, width=128, height=96)
        ecs = engine.World()

        def add_box(pos, scale):
            entity = ecs.create_entity()
            ecs.add_transform(entity)
            ecs.set_trs(entity, pos, (0.0, 0.0, 0.0, 1.0), scale)
            return entity

        ground = add_box((0.0, -0.5, 0.0), (10.0, 0.5, 10.0))
        cube = add_box((0.0, 0.6, 0.0), (0.6, 0.6, 0.6))

        settings = RendererSettings()
        renderer = FirstPartyRenderer(gfx, ecs, settings)
        box_mesh = renderer.create_box_mesh()
        renderer.register_entity(
            ground, box_mesh, RendererMaterial("ground", base_color=(0.6, 0.6, 0.6, 1.0), roughness=0.9)
        )
        renderer.register_entity(
            cube, box_mesh, RendererMaterial("cube", base_color=(0.1, 0.1, 0.1, 1.0), roughness=0.9)
        )
        renderer.register_scene_light(
            RenderLight(
                kind="point",
                position=(0.0, 0.6, 0.0),  # inside the cube
                color=(0.2, 0.8, 1.0),
                intensity=6.0,
                radius=12.0,
                cast_shadow=cast_shadow,
            )
        )
        renderer.initialize()
        renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 5.0, 8.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        view = renderer.create_view(camera)

        captured = {}
        original_present = renderer.presentation.present

        def _spy_present(*args, **kwargs):
            captured["hdr"] = gfx.readback(renderer._hdr_target)
            return original_present(*args, **kwargs)

        renderer.presentation.present = _spy_present
        renderer.render_frame(view)
        data = np.frombuffer(captured["hdr"], dtype=np.uint8).reshape(96, 128, 4)
        renderer.shutdown()
        rgb = data[:, :, :3].astype(np.int64)
        return int(rgb.sum()), int(rgb.max())
    finally:
        app.shutdown()


def test_point_light_inside_cube_is_occluded_by_shadow():
    unshadowed_sum, unshadowed_max = _render_hdr_stats(False)
    shadowed_sum, shadowed_max = _render_hdr_stats(True)
    # With back-face-rendered cube shadow maps the enclosed light cannot leak
    # onto the surrounding floor.
    assert shadowed_sum < unshadowed_sum
    assert shadowed_max < unshadowed_max * 0.5
