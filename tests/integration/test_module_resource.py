"""Integration: a Module requests a CPU resource via public APIs."""

import time

import engine


class ResourceModule(engine.Module):
    def __init__(self) -> None:
        self.mesh = None

    def on_attach(self, app) -> None:
        key = engine.ResourceKey("mesh", "assets/cube.mesh")
        handle = app.resources.request(key)
        # Poll until ready (yield so the worker thread gets CPU time)
        for _ in range(200):
            if handle.is_ready:
                break
            app.tasks.finalize_main_thread()
            time.sleep(0.005)
        self.mesh = handle.value if handle.is_ready else None


def test_module_uses_resource_public_api(tmp_path):
    import os
    from engine.resources.mesh_format import build_cpu_mesh, serialize_mesh

    mesh = build_cpu_mesh(
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        normals=[[0, 0, 1], [0, 0, 1], [0, 0, 1]],
        uvs=[[0, 0], [1, 0], [0, 1]],
    )
    with open(os.path.join(tmp_path, "cube.mesh"), "wb") as f:
        f.write(serialize_mesh(mesh))

    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.resources.mount_directory("assets", str(tmp_path))
    mod = ResourceModule()
    app.add_module("pymordial.resmod", lambda: mod)
    app.start()
    assert mod.mesh is not None
    assert mod.mesh.vertex_count == 3
    app.shutdown()
