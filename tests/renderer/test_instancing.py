"""Tests for Core GPU instancing batches."""

import numpy as np

import engine
from engine.graphics.renderer import Renderer, RendererSettings, RendererMaterial, RenderLight


def _matrices(count: int) -> np.ndarray:
    transforms = np.repeat(np.eye(4, dtype=np.float32)[None, :, :], count, axis=0)
    for i in range(count):
        transforms[i, 0, 3] = float(i) * 3.0
    return transforms


def test_instance_batch_renders_through_surface_and_shadow_passes():
    app = engine.Application(engine.AppConfig(name="instancing-test", headless=True))
    try:
        gfx = app.start_graphics(headless=True, width=160, height=90)
        renderer = Renderer(gfx, app.ecs, RendererSettings())
        renderer.initialize()
        mesh = renderer.create_box_mesh()
        material = RendererMaterial("foliage", base_color=(0.2, 0.8, 0.3, 1.0), roughness=0.7)

        batch_id = renderer.register_instance_batch(
            mesh, material, _matrices(5), cast_shadow=True
        )
        assert batch_id in renderer.instance_batches
        assert renderer.instance_batches[batch_id]["count"] == 5

        sun = RenderLight(kind="directional")
        sun.direction = (0.4, -1.0, 0.3)
        sun.intensity = 2.0
        sun.cast_shadow = True
        renderer.register_scene_light(sun)

        renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 2.0, 12.0], dtype=np.float32),
            target=np.array([0.0, 0.5, 0.0], dtype=np.float32),
        )
        view = renderer.create_view(camera)
        renderer.render_frame(view)

        # Growing the batch reallocates the instance buffer safely.
        renderer.update_instance_batch(batch_id, _matrices(9))
        assert renderer.instance_batches[batch_id]["count"] == 9
        renderer.extract_scene()
        view = renderer.create_view(camera)
        renderer.render_frame(view)

        assert renderer.unregister_instance_batch(batch_id) is True
        assert batch_id not in renderer.instance_batches
        renderer.shutdown()
    finally:
        app.shutdown()
