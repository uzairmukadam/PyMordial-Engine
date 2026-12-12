"""Integration: Application continues stepping while a resource loads, then
finalizes it on the main thread."""

import time

import engine


def test_async_resource_with_frame_loop(tmp_path):
    import os
    from engine.resources.mesh_format import build_cpu_mesh, serialize_mesh

    mesh = build_cpu_mesh(
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        normals=[[0, 0, 1], [0, 0, 1], [0, 0, 1]],
        uvs=[[0, 0], [1, 0], [0, 1]],
    )
    with open(os.path.join(tmp_path, "cube.mesh"), "wb") as f:
        f.write(serialize_mesh(mesh))

    app = engine.Application(engine.AppConfig(name="test", fixed_hz=60.0, max_frames=0))
    app.resources.mount_directory("assets", str(tmp_path))
    key = engine.ResourceKey("mesh", "assets/cube.mesh")

    app.start()
    handle = app.resources.request(key)

    # Step several frames while the resource loads in the background
    frames = 0
    while not handle.is_ready and frames < 200:
        app.step(frame_time=0.016)
        frames += 1
        time.sleep(0.005)
    assert handle.is_ready is True
    assert handle.value.vertex_count == 3
    app.shutdown()
