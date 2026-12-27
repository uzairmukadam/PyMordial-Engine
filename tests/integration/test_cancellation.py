"""Integration: cancellation and clean shutdown with pending resource work."""

import threading
import time

import engine


def test_cancel_and_clean_shutdown(tmp_path):
    import os
    from engine.resources.mesh_format import build_cpu_mesh, serialize_mesh

    mesh = build_cpu_mesh(
        positions=[[0, 0, 0]],
        normals=[[0, 0, 1]],
        uvs=[[0, 0]],
    )
    with open(os.path.join(tmp_path, "cube.mesh"), "wb") as f:
        f.write(serialize_mesh(mesh))

    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.resources.mount_directory("assets", str(tmp_path))
    key = engine.ResourceKey("mesh", "assets/cube.mesh")
    handle = app.resources.request(key)

    app.start()
    # Release immediately -> cancels the pending request
    app.resources.release(key)
    assert handle.state is engine.ResourceState.CANCELLED or handle.state.is_terminal
    app.shutdown()

    # No worker threads should remain (allow a moment for threads to join)
    workers = [t for t in threading.enumerate() if t.name.startswith("PyMordialTask")]
    deadline = time.time() + 2.0
    while workers and time.time() < deadline:
        time.sleep(0.01)
        workers = [t for t in threading.enumerate() if t.name.startswith("PyMordialTask")]
    assert workers == [], f"worker threads still alive: {[t.name for t in workers]}"
