"""Frustum culling tests for automatic mesh bounds and visibility."""

import numpy as np

import engine
from engine.graphics.renderer import FirstPartyRenderer, RendererMaterial, RendererSettings


def test_automatic_bounds_and_frustum_culling():
    app = engine.Application(engine.AppConfig(name="culling-test", headless=True))
    try:
        gfx = app.start_graphics(headless=True, width=160, height=90)
        ecs = engine.World()

        def add_box(pos, scale):
            entity = ecs.create_entity()
            ecs.add_transform(entity)
            ecs.set_trs(entity, pos, (0.0, 0.0, 0.0, 1.0), scale)
            return entity

        visible_entity = add_box((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
        behind_entity = add_box((0.0, 0.0, 100.0), (0.5, 0.5, 0.5))

        renderer = FirstPartyRenderer(gfx, ecs, RendererSettings())
        box_mesh = renderer.create_box_mesh()
        material = RendererMaterial("test", base_color=(0.5, 0.5, 0.5, 1.0))
        renderer.register_entity(visible_entity, box_mesh, material)
        renderer.register_entity(behind_entity, box_mesh, material)
        renderer.initialize()
        scene = renderer.extract_scene()

        # Automatic world-space bounds are computed from mesh bounds.
        for instance in scene.instances:
            assert instance.bounds is not None
            assert len(instance.bounds) == 6

        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 0.0, 5.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        view = renderer.create_view(camera)
        renderer.render_frame(view)
        assert renderer.diagnostics.frustum_culled >= 1
        assert renderer.diagnostics.visible_instances == 1
        renderer.shutdown()
    finally:
        app.shutdown()
