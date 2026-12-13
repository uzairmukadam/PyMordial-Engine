"""Batching tests: compatible submissions reduce draw calls."""

import numpy as np
import engine


def test_instances_batch_single_draw_call():
    g = engine.Graphics(headless=True)
    g.start()
    renderer = engine.ForwardRenderer3D(g.device)
    # Build a tiny CPU mesh -> GPU mesh
    from engine.resources.mesh_format import build_cpu_mesh, serialize_mesh
    mesh = build_cpu_mesh(
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        normals=[[0, 0, 1], [0, 0, 1], [0, 0, 1]],
        uvs=[[0, 0], [1, 0], [0, 1]],
    )
    gpu_mesh = g.create_mesh_from_cpu(mesh)
    # Create a trivial program
    vs = g.device.create_shader(engine.ShaderStage.VERTEX, "#version 450\nin vec3 position;\nin vec3 normal;\nin vec2 uv0;\nvoid main(){ gl_Position = vec4(position,0.0); }")
    fs = g.device.create_shader(engine.ShaderStage.FRAGMENT, "#version 450\nout vec4 color;\nvoid main(){ color = vec4(1.0); }")
    prog = g.device.create_program({engine.ShaderStage.VERTEX: vs, engine.ShaderStage.FRAGMENT: fs})

    transforms = np.tile(np.eye(4, dtype=np.float32), (1000, 1))
    renderer.submit_instances(gpu_mesh, prog, material=engine.default_unlit_material(), transforms=transforms)
    metrics = renderer.render()
    assert metrics["submitted"] == 1
    assert metrics["draw_calls"] == 1
    assert metrics["instances"] == 1000

    g.device.destroy_shader(vs)
    g.device.destroy_shader(fs)
    g.device.destroy_shader(prog)
    g.destroy_mesh(gpu_mesh)
    g.shutdown()


def test_incompatible_materials_split_batches():
    g = engine.Graphics(headless=True)
    g.start()
    renderer = engine.ForwardRenderer3D(g.device)
    from engine.resources.mesh_format import build_cpu_mesh
    mesh = build_cpu_mesh(
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        normals=[[0, 0, 1], [0, 0, 1], [0, 0, 1]],
        uvs=[[0, 0], [1, 0], [0, 1]],
    )
    gpu_mesh = g.create_mesh_from_cpu(mesh)
    vs = g.device.create_shader(engine.ShaderStage.VERTEX, "#version 450\nin vec3 position;\nin vec3 normal;\nin vec2 uv0;\nvoid main(){ gl_Position = vec4(position,0.0); }")
    fs = g.device.create_shader(engine.ShaderStage.FRAGMENT, "#version 450\nout vec4 color;\nvoid main(){ color = vec4(1.0); }")
    prog = g.device.create_program({engine.ShaderStage.VERTEX: vs, engine.ShaderStage.FRAGMENT: fs})

    m1 = engine.default_unlit_material()
    m2 = engine.default_unlit_material()
    # Different programs -> different batches
    prog2 = g.device.create_program({engine.ShaderStage.VERTEX: vs, engine.ShaderStage.FRAGMENT: fs})

    renderer.submit(gpu_mesh, prog, material=m1)
    renderer.submit(gpu_mesh, prog2, material=m2)
    metrics = renderer.render()
    assert metrics["submitted"] == 2
    assert metrics["draw_calls"] == 2

    g.device.destroy_shader(vs)
    g.device.destroy_shader(fs)
    g.device.destroy_shader(prog)
    g.device.destroy_shader(prog2)
    g.destroy_mesh(gpu_mesh)
    g.shutdown()


def test_sprite_batching():
    g = engine.Graphics(headless=True)
    g.start()
    renderer = engine.ForwardRenderer2D(g.device)
    # Create a real 1x1 texture
    tex = g.device.create_texture(engine.TextureFormat.RGBA8_UNORM, 1, 1, data=b"\xff\xff\xff\xff")
    for i in range(1000):
        renderer.submit_sprite(tex, rect=np.array([float(i), 0, 1, 1], dtype=np.float32))
    metrics = renderer.render()
    assert metrics["submitted"] == 1000
    assert metrics["draw_calls"] == 1
    assert metrics["sprites"] == 1000
    g.device.destroy_texture(tex)
    g.shutdown()
