"""Lightweight NC-2 benchmarks.

These record timings without brittle pass/fail thresholds. Run with:

    python -m pytest tests/benchmarks -q

Timings are printed to stdout.
"""

from __future__ import annotations

import time

import engine


def _timer() -> float:
    return time.perf_counter()


def bench_entity_create():
    world = engine.World()
    n = 10_000
    start = _timer()
    ents = [world.create_entity() for _ in range(n)]
    elapsed = _timer() - start
    print(f"\n[entity] create {n}: {elapsed*1000:.3f} ms")
    return ents


def bench_entity_destroy():
    world = engine.World()
    n = 10_000
    ents = [world.create_entity() for _ in range(n)]
    for e in ents:
        world.add_component(e, int, 0)
    start = _timer()
    for e in ents:
        world.destroy_entity(e)
    elapsed = _timer() - start
    print(f"[entity] destroy {n}: {elapsed*1000:.3f} ms")


def bench_entity_reuse():
    world = engine.World()
    n = 5_000
    start = _timer()
    for _ in range(n):
        e = world.create_entity()
        world.destroy_entity(e)
    elapsed = _timer() - start
    print(f"[entity] create/destroy {n} cycles: {elapsed*1000:.3f} ms")


def bench_transform_batch():
    world = engine.World()
    n = 10_000
    ents = [world.create_entity() for _ in range(n)]
    for e in ents:
        world.add_transform(e)
        world.set_trs(e, [1.0, 2.0, 3.0], [0, 0, 0, 1], [1.0, 1.0, 1.0])
    start = _timer()
    world.refresh_transforms()
    elapsed = _timer() - start
    mats = world.matrices_view()
    print(f"[transform] batch matrix update {n}: {elapsed*1000:.3f} ms, view shape={mats.shape}")


def bench_transform_scalar():
    world = engine.World()
    n = 10_000
    ents = [world.create_entity() for _ in range(n)]
    for e in ents:
        world.add_transform(e)
        world.set_trs(e, [1.0, 2.0, 3.0], [0, 0, 0, 1], [1.0, 1.0, 1.0])
    world.refresh_transforms()
    start = _timer()
    for e in ents:
        tr = world.get_transform(e)
        _ = tr.matrix
    elapsed = _timer() - start
    print(f"[transform] scalar matrix access {n}: {elapsed*1000:.3f} ms")


def bench_component_add_get_remove():
    world = engine.World()
    n = 10_000
    ents = [world.create_entity() for _ in range(n)]
    start = _timer()
    for e in ents:
        world.add_component(e, int, 42)
    t_add = _timer() - start
    start = _timer()
    for e in ents:
        world.get_component(e, int)
    t_get = _timer() - start
    start = _timer()
    for e in ents:
        world.remove_component(e, int)
    t_rem = _timer() - start
    print(f"[component] add {n}: {t_add*1000:.3f} ms, get {n}: {t_get*1000:.3f} ms, remove {n}: {t_rem*1000:.3f} ms")


def bench_component_query():
    world = engine.World()
    n = 10_000
    ents = [world.create_entity() for _ in range(n)]
    for e in ents:
        world.add_component(e, int, 42)
        world.add_component(e, str, "x")
    start = _timer()
    count = 0
    for _ in world.query(int, str):
        count += 1
    elapsed = _timer() - start
    print(f"[component] query(int, str) {count}: {elapsed*1000:.3f} ms")


def bench_resource_resident_lookup(tmp_path):
    import os
    from engine.resources.mesh_format import build_cpu_mesh, serialize_mesh

    mesh = build_cpu_mesh(
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        normals=[[0, 0, 1], [0, 0, 1], [0, 0, 1]],
        uvs=[[0, 0], [1, 0], [0, 1]],
    )
    with open(os.path.join(tmp_path, "cube.mesh"), "wb") as f:
        f.write(serialize_mesh(mesh))

    app = engine.Application(engine.AppConfig(name="bench", max_frames=0))
    app.resources.mount_directory("assets", str(tmp_path))
    key = engine.ResourceKey("mesh", "assets/cube.mesh")
    app.resources.load(key)
    n = 10_000
    start = _timer()
    for _ in range(n):
        app.resources.get(key)
    elapsed = _timer() - start
    print(f"[resource] resident lookup {n}: {elapsed*1000:.3f} ms")
    app.shutdown()


def test_benchmarks(tmp_path):
    ents = bench_entity_create()
    bench_entity_destroy()
    bench_entity_reuse()
    bench_transform_batch()
    bench_transform_scalar()
    bench_component_add_get_remove()
    bench_component_query()
    bench_resource_resident_lookup(tmp_path)
