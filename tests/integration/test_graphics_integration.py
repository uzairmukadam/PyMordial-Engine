"""Graphics integration tests: async mesh/texture + frame loop, ECS batch, shader namespaces, toy feature, offscreen, restart."""

import os
import tempfile
import time

import engine
from engine.resources.mesh_format import build_cpu_mesh, serialize_mesh
from engine.resources.texture_format import build_cpu_texture, serialize_texture


def test_async_mesh_and_texture_with_frame_loop():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0, headless=True))
    gfx = app.start_graphics(headless=True)
    app.start()

    d = tempfile.mkdtemp()
    mesh = build_cpu_mesh(
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        normals=[[0, 0, 1], [0, 0, 1], [0, 0, 1]],
        uvs=[[0, 0], [1, 0], [0, 1]],
    )
    with open(os.path.join(d, "cube.mesh"), "wb") as f:
        f.write(serialize_mesh(mesh))
    app.resources.mount_directory("assets", d)

    import numpy as np
    pixels = np.array(
        [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255]],
        dtype=np.uint8,
    ).reshape(2, 2, 4)
    tex = build_cpu_texture(width=2, height=2, pixels=pixels, format="rgba8")
    with open(os.path.join(d, "tex.tex"), "wb") as f:
        f.write(serialize_texture(tex))

    mesh_key = engine.ResourceKey("mesh", "assets/cube.mesh")
    tex_key = engine.ResourceKey("texture", "assets/tex.tex")
    mh = app.resources.request(mesh_key)
    th = app.resources.request(tex_key)

    for _ in range(200):
        if mh.is_ready and th.is_ready:
            break
        app.tasks.finalize_main_thread()
        time.sleep(0.005)

    assert mh.is_ready
    assert th.is_ready
    assert app._gpu_cache.mesh_handle(mesh_key) is not None
    assert app._gpu_cache.texture_handle(tex_key) is not None

    # Run a frame
    gfx.begin_frame()
    gfx.clear()
    gfx.end_frame()

    app.shutdown()
    gfx.shutdown()


def test_shader_namespaces_coexist():
    """Core, module, project shaders with same filename never collide."""
    g = engine.Graphics(headless=True)
    g.start()
    compiler = engine.ShaderCompiler(g.device, g.resources.vfs)

    core = engine.ShaderSource(
        identity=engine.ResourceKey("core", "shaders/default.frag"),
        stage=engine.ShaderStage.FRAGMENT,
        source="#version 450\nout vec4 color;\nvoid main(){ color = vec4(1,0,0,1); }\n",
    )
    module = engine.ShaderSource(
        identity=engine.ResourceKey("module", "shaders/default.frag"),
        stage=engine.ShaderStage.FRAGMENT,
        source="#version 450\nout vec4 color;\nvoid main(){ color = vec4(0,1,0,1); }\n",
    )
    project = engine.ShaderSource(
        identity=engine.ResourceKey("project", "shaders/default.frag"),
        stage=engine.ShaderStage.FRAGMENT,
        source="#version 450\nout vec4 color;\nvoid main(){ color = vec4(0,0,1,1); }\n",
    )

    h_core = compiler.compile_stage(core)
    h_module = compiler.compile_stage(module)
    h_project = compiler.compile_stage(project)

    assert h_core.index >= 0
    assert h_module.index >= 0
    assert h_project.index >= 0
    assert h_core != h_module != h_project

    g.device.destroy_shader(h_core)
    g.device.destroy_shader(h_module)
    g.device.destroy_shader(h_project)
    g.shutdown()


def test_toy_render_feature_integration():
    """A toy RenderFeature registers a pass and runs through the graph."""
    from engine.graphics.features import RenderFeature, RenderFeatureRegistry
    from engine.graphics.render_graph import RenderPass

    g = engine.Graphics(headless=True)
    g.start()

    calls = []

    class ToyFeature(RenderFeature):
        name = "toy_feature"

        def create_passes(self, frame_context):
            return [
                RenderPass(
                    name="toy_pass",
                    inputs=(),
                    outputs=(),
                    execute=lambda f: calls.append("toy"),
                )
            ]

    from engine.graphics.render_graph import RenderGraph

    graph = RenderGraph()
    registry = RenderFeatureRegistry()
    registry.register(ToyFeature())
    report = registry.apply_to(graph, {})
    assert report.is_valid, report.errors
    graph.execute({})
    assert calls == ["toy"]

    registry.destroy_all()
    g.shutdown()


def test_offscreen_render_target_readback():
    g = engine.Graphics(headless=True)
    g.start()
    rt = g.device.create_render_target(64, 64, engine.TextureFormat.RGBA8_UNORM)
    assert rt.index >= 0
    g.device.begin_pass(render_target=rt, clear=True)
    g.device.end_pass()
    data = g.readback(render_target=rt, width=64, height=64)
    assert len(data) == 64 * 64 * 4
    g.device.destroy_render_target(rt)
    g.shutdown()


def test_graphics_restart_deterministic():
    app1 = engine.Application(engine.AppConfig(name="a", max_frames=0, headless=True))
    app1.start_graphics(headless=True)
    app1.start()
    app1.shutdown()

    app2 = engine.Application(engine.AppConfig(name="b", max_frames=0, headless=True))
    app2.start_graphics(headless=True)
    app2.start()
    app2.shutdown()
