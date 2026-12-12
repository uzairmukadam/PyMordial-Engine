"""Tests for the ResourceManager: sync/async load, handles, cancellation,
failure, release, and in-memory resources."""

import os
import tempfile
import threading
import time

from engine.resources.identity import ResourceKey
from engine.resources.manager import ResourceManager
from engine.resources.mesh import CpuMesh
from engine.resources.states import ResourceState
from engine.resources.vfs import VFS
from engine.resources.format_loaders import register_builtin_loaders
from engine.resources.mesh_format import build_cpu_mesh, serialize_mesh
from engine.resources.texture_format import build_cpu_texture, serialize_texture


def _mesh_bytes():
    mesh = build_cpu_mesh(
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        normals=[[0, 0, 1], [0, 0, 1], [0, 0, 1]],
        uvs=[[0, 0], [1, 0], [0, 1]],
    )
    return serialize_mesh(mesh)


def _tex_bytes():
    tex = build_cpu_texture(
        width=2,
        height=2,
        pixels=[[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255]],
        format="rgba8",
    )
    return serialize_texture(tex)


def _manager_with_files():
    mgr = ResourceManager()
    register_builtin_loaders(mgr)
    import tempfile, os
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "cube.mesh"), "wb") as f:
        f.write(_mesh_bytes())
    with open(os.path.join(d, "tex.tex"), "wb") as f:
        f.write(_tex_bytes())
    mgr.mount_directory("assets", d)
    return mgr


def test_sync_load_and_cache_hit():
    mgr = _manager_with_files()
    key = ResourceKey("mesh", "assets/cube.mesh")
    mesh = mgr.load(key)
    assert isinstance(mesh, CpuMesh)
    assert mgr.is_ready(key) is True
    # Resident lookup does not reread/redecode
    mesh2 = mgr.get(key)
    assert mesh2 is mesh
    mgr.shutdown()


def test_sync_load_unknown_type():
    mgr = ResourceManager()
    register_builtin_loaders(mgr)
    key = ResourceKey("unknown", "assets/x")
    try:
        mgr.load(key)
        assert False, "expected ValueError"
    except ValueError:
        pass
    mgr.shutdown()


def test_async_load_becomes_ready():
    mgr = _manager_with_files()
    key = ResourceKey("mesh", "assets/cube.mesh")
    handle = mgr.request(key)
    # Poll until ready (yield so the worker thread gets CPU time)
    for _ in range(200):
        if handle.is_ready:
            break
        mgr.tasks.finalize_main_thread()
        time.sleep(0.005)
    assert handle.is_ready is True
    assert isinstance(handle.value, CpuMesh)
    mgr.shutdown()


def test_async_dedup_same_handle():
    mgr = _manager_with_files()
    key = ResourceKey("mesh", "assets/cube.mesh")
    h1 = mgr.request(key)
    h2 = mgr.request(key)
    assert h1 is h2
    for _ in range(200):
        if h1.is_ready:
            break
        mgr.tasks.finalize_main_thread()
        time.sleep(0.005)
    assert h1.is_ready
    mgr.shutdown()


def test_async_failure_retained():
    mgr = ResourceManager()
    register_builtin_loaders(mgr)
    key = ResourceKey("mesh", "assets/missing.mesh")
    handle = mgr.request(key)
    for _ in range(200):
        if handle.state.is_terminal:
            break
        mgr.tasks.finalize_main_thread()
        time.sleep(0.005)
    assert handle.state is ResourceState.FAILED
    assert handle.error is not None
    mgr.shutdown()


def test_release_then_reload():
    mgr = _manager_with_files()
    key = ResourceKey("mesh", "assets/cube.mesh")
    handle = mgr.request(key)
    for _ in range(200):
        if handle.is_ready:
            break
        mgr.tasks.finalize_main_thread()
        time.sleep(0.005)
    assert handle.is_ready
    mgr.release(key)
    assert mgr.is_ready(key) is False
    # Reload works
    handle2 = mgr.request(key)
    for _ in range(200):
        if handle2.is_ready:
            break
        mgr.tasks.finalize_main_thread()
        time.sleep(0.005)
    assert handle2.is_ready
    mgr.shutdown()


def test_stale_handle_after_reload():
    mgr = _manager_with_files()
    key = ResourceKey("mesh", "assets/cube.mesh")
    h1 = mgr.request(key)
    for _ in range(200):
        if h1.is_ready:
            break
        mgr.tasks.finalize_main_thread()
        time.sleep(0.005)
    v1 = h1.value
    mgr.release(key)
    h2 = mgr.request(key)
    for _ in range(200):
        if h2.is_ready:
            break
        mgr.tasks.finalize_main_thread()
        time.sleep(0.005)
    v2 = h2.value
    # Different generation, different object
    assert h1.generation != h2.generation
    assert v1 is not v2
    mgr.shutdown()


def test_in_memory_resource():
    mgr = ResourceManager()
    register_builtin_loaders(mgr)
    mesh = build_cpu_mesh(
        positions=[[0, 0, 0]],
        normals=[[0, 0, 1]],
        uvs=[[0, 0]],
    )
    key = ResourceKey("mesh", "runtime/generated.mesh")
    mgr.register_value(key, mesh)
    assert mgr.is_ready(key) is True
    assert mgr.get(key) is mesh
    mgr.shutdown()


def test_cancel_before_completion():
    mgr = _manager_with_files()
    key = ResourceKey("mesh", "assets/cube.mesh")
    handle = mgr.request(key)
    mgr.release(key)  # cancels the single reference
    assert handle.state is ResourceState.CANCELLED or handle.state.is_terminal
    mgr.shutdown()


def test_main_thread_finalization_identity():
    mgr = _manager_with_files()
    main_id = threading.current_thread().ident
    finalized_on = []
    key = ResourceKey("mesh", "assets/cube.mesh")

    # Use a loader with a finalizer to confirm it runs on the main thread.
    from engine.resources.loaders import loader

    def load_bytes(data, k):
        return b"decoded"

    def finalize(resource, k):
        finalized_on.append(threading.current_thread().ident)

    mgr.register_loader("custom", loader(load_bytes, finalize=finalize))
    import tempfile, os
    d = tempfile.mkdtemp()
    with open(os.path.join(d, "c.bin"), "wb") as f:
        f.write(b"raw")
    mgr.mount_directory("assets", d)
    ckey = ResourceKey("custom", "assets/c.bin")
    mgr.request(ckey)
    # Poll until the custom resource is ready (finalizer runs on main thread)
    for _ in range(200):
        if mgr.is_ready(ckey):
            break
        mgr.tasks.finalize_main_thread()
        time.sleep(0.005)
    assert finalized_on == [main_id]
    mgr.shutdown()
