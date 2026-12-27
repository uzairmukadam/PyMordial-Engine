"""CPU -> GPU resource integration tests."""

import threading
import tempfile
import os
import time

import engine
from engine.resources.mesh_format import build_cpu_mesh, serialize_mesh
from engine.resources.texture_format import build_cpu_texture, serialize_texture


def test_cpu_mesh_to_gpu():
    g = engine.Graphics(headless=True)
    g.start()
    mesh = build_cpu_mesh(
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        normals=[[0, 0, 1], [0, 0, 1], [0, 0, 1]],
        uvs=[[0, 0], [1, 0], [0, 1]],
    )
    handle = g.create_mesh_from_cpu(mesh)
    assert handle.index >= 0
    g.destroy_mesh(handle)
    g.shutdown()


def test_cpu_texture_to_gpu():
    g = engine.Graphics(headless=True)
    g.start()
    import numpy as np
    pixels = np.array(
        [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255]],
        dtype=np.uint8,
    ).reshape(2, 2, 4)
    tex = build_cpu_texture(width=2, height=2, pixels=pixels, format="rgba8")
    handle = g.create_texture_from_cpu(tex)
    assert handle.index >= 0
    g.destroy_texture(handle)
    g.shutdown()


def test_async_mesh_main_thread_finalization():
    g = engine.Graphics(headless=True)
    g.start()
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start_graphics(headless=True)
    import tempfile, os
    d = tempfile.mkdtemp()
    mesh = build_cpu_mesh(
        positions=[[0, 0, 0]], normals=[[0, 0, 1]], uvs=[[0, 0]],
    )
    with open(os.path.join(d, "cube.mesh"), "wb") as f:
        f.write(serialize_mesh(mesh))
    app.resources.mount_directory("assets", d)
    key = engine.ResourceKey("mesh", "assets/cube.mesh")
    handle = app.resources.request(key)
    import time
    for _ in range(200):
        if handle.is_ready:
            break
        app.tasks.finalize_main_thread()
        time.sleep(0.005)
    assert handle.is_ready
    # GPU handle cached
    gpu_handle = app._gpu_cache.mesh_handle(key)
    assert gpu_handle is not None and gpu_handle.index >= 0
    app.shutdown()
    g.shutdown()


def test_async_texture_main_thread_finalization():
    g = engine.Graphics(headless=True)
    g.start()
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start_graphics(headless=True)
    import tempfile, os
    d = tempfile.mkdtemp()
    import numpy as np
    pixels = np.array(
        [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255]],
        dtype=np.uint8,
    ).reshape(2, 2, 4)
    tex = build_cpu_texture(width=2, height=2, pixels=pixels, format="rgba8")
    with open(os.path.join(d, "tex.tex"), "wb") as f:
        f.write(serialize_texture(tex))
    app.resources.mount_directory("assets", d)
    key = engine.ResourceKey("texture", "assets/tex.tex")
    handle = app.resources.request(key)
    import time
    for _ in range(200):
        if handle.is_ready:
            break
        app.tasks.finalize_main_thread()
        time.sleep(0.005)
    assert handle.is_ready
    gpu_handle = app._gpu_cache.texture_handle(key)
    assert gpu_handle is not None and gpu_handle.index >= 0
    app.shutdown()
    g.shutdown()


def test_no_resources_graphics_import():
    import engine.resources as res
    import importlib
    # Resources module must not reference graphics
    src = importlib.import_module("engine.resources.manager").__file__
    with open(src) as f:
        code = f.read()
    assert "engine.graphics" not in code
    assert "graphics" not in code
