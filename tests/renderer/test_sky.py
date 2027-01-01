"""Headless test for the Core module-provided background pass hook."""

import numpy as np

import engine
from engine.graphics.renderer import Renderer, RendererSettings


class _GradientBackgroundPass:
    def shader_source(self) -> str:
        return r"""
vec3 backgroundEvaluate(vec2 uv, mat4 inv_projection, mat4 inv_view) {
    return vec3(uv.y * 0.2 + 0.05, uv.y * 0.6 + 0.1, 1.0 - uv.y * 0.4);
}
"""

    def apply_uniforms(self, device, program) -> None:
        return None


def test_module_background_pass_renders_gradient():
    app = engine.Application(engine.AppConfig(name="sky-test", headless=True))
    try:
        gfx = app.start_graphics(headless=True, width=160, height=90)
        ecs = engine.World()
        renderer = Renderer(gfx, ecs, RendererSettings())
        renderer.set_background_pass(_GradientBackgroundPass())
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
        assert len(unique) > 50
        top = rgb[5:10].astype(np.int32).mean(axis=0)
        bottom = rgb[80:85].astype(np.int32).mean(axis=0)
        assert not np.allclose(top, bottom, atol=2.0)
        assert rgb.max() > 0
        renderer.shutdown()
    finally:
        app.shutdown()
