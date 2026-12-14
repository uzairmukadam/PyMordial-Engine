"""Lightweight NC-2 benchmarks.

These record timings without brittle pass/fail thresholds. Run with:

    python -m pytest tests/benchmarks -q

Timings are printed to stdout.
"""

from __future__ import annotations

import time

import numpy as np

import engine
from engine.audio import Audio, Sound
from engine.input import Input
from engine.tasks.system import TaskSystem
from engine.world import World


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
    bench_graphics_mesh_upload()
    bench_graphics_sprite_batch()
    bench_graphics_culling()
    bench_physics_step()
    bench_physics_body_creation()
    bench_physics_raycast()
    bench_physics_ecs_sync()
    bench_physics_step_at_scale()
    bench_physics_body_creation_at_scale()
    bench_physics_raycast_at_scale()
    bench_input_frame_processing()
    bench_async_submit_completion()
    bench_world_create_destroy()
    bench_audio_create_destroy()


def bench_physics_step():
    import engine
    from engine.physics import Physics, BodyDescription, BodyType, ColliderDescription, ColliderShape

    physics = Physics()
    physics.start()
    physics.set_gravity(0.0, -9.81, 0.0)
    bodies = []
    for _ in range(20):
        desc = BodyDescription(body_type=BodyType.DYNAMIC, position=(0.0, 10.0, 0.0))
        b = physics.create_body(desc)
        physics.create_collider(
            b,
            ColliderDescription(shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5)),
        )
        bodies.append(b)
    start = _timer()
    for _ in range(30):
        physics.step(1.0 / 60.0)
    elapsed = _timer() - start
    print(f"[physics] step 20 bodies x30: {elapsed*1000:.3f} ms")
    for b in bodies:
        physics.destroy_body(b)
    physics.shutdown()


def bench_physics_body_creation():
    import engine
    from engine.physics import Physics, BodyDescription, BodyType

    physics = Physics()
    physics.start()
    n = 10_000
    start = _timer()
    bodies = []
    for _ in range(n):
        desc = BodyDescription(body_type=BodyType.DYNAMIC)
        bodies.append(physics.create_body(desc))
    elapsed = _timer() - start
    print(f"[physics] create {n} bodies: {elapsed*1000:.3f} ms")
    start = _timer()
    for b in bodies:
        physics.destroy_body(b)
    elapsed = _timer() - start
    print(f"[physics] destroy {n} bodies: {elapsed*1000:.3f} ms")
    physics.shutdown()


def bench_physics_raycast():
    import engine
    from engine.physics import Physics, BodyDescription, BodyType, ColliderDescription, ColliderShape

    physics = Physics()
    physics.start()
    physics.set_gravity(0.0, 0.0, 0.0)
    # Static floor.
    floor = physics.create_body(BodyDescription(body_type=BodyType.STATIC))
    physics.create_collider(
        floor,
        ColliderDescription(shape=ColliderShape.BOX, dimensions=(100.0, 0.5, 100.0)),
    )
    n = 1000
    start = _timer()
    for i in range(n):
        physics.raycast((0.0, 10.0, 0.0), (0.0, -1.0, 0.0))
    elapsed = _timer() - start
    print(f"[physics] raycast {n}: {elapsed*1000:.3f} ms")
    physics.destroy_body(floor)
    physics.shutdown()


def bench_physics_ecs_sync():
    import engine
    from engine.physics import Physics, BodyDescription, BodyType, PhysicsSync

    app = engine.Application(engine.AppConfig(name="bench", max_frames=0, headless=True))
    physics = app.start_physics()
    sync = app.physics_sync
    world = app.ecs

    n = 100
    entities = []
    bodies = []
    for _ in range(n):
        e = world.create_entity()
        world.add_transform(e)
        world.set_trs(e, (0.0, 10.0, 0.0), (0, 0, 0, 1), (1.0, 1.0, 1.0))
        b = physics.create_body(BodyDescription(body_type=BodyType.DYNAMIC))
        sync.register(e, b, BodyType.DYNAMIC)
        entities.append(e)
        bodies.append(b)

    positions = world.positions_view()
    rotations = world.rotations_view()
    entities_list = world.active_transform_entities()
    entity_to_slot = {e.index: i for i, e in enumerate(entities_list)}
    entity_indices = [e.index for e in entities_list]

    start = _timer()
    for _ in range(60):
        sync.sync_to_physics(positions, rotations, entity_indices, entity_to_slot)
        physics.step(1.0 / 60.0)
        sync.sync_to_ecs(positions, rotations, entity_indices, entity_to_slot)
    elapsed = _timer() - start
    print(f"[physics] ECS sync {n} bodies x60: {elapsed*1000:.3f} ms")

    for b in bodies:
        physics.destroy_body(b)
    app.shutdown()


def bench_physics_step_at_scale():
    import engine
    from engine.physics import Physics, BodyDescription, BodyType, ColliderDescription, ColliderShape

    for n in (100, 500):
        physics = Physics()
        physics.start()
        physics.set_gravity(0.0, -9.81, 0.0)
        bodies = []
        for _ in range(n):
            desc = BodyDescription(body_type=BodyType.DYNAMIC, position=(0.0, 10.0, 0.0))
            b = physics.create_body(desc)
            physics.create_collider(
                b,
                ColliderDescription(shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5)),
            )
            bodies.append(b)
        start = _timer()
        for _ in range(30):
            physics.step(1.0 / 60.0)
        elapsed = _timer() - start
        print(f"[physics] step {n} bodies x30: {elapsed*1000:.3f} ms")
        for b in bodies:
            physics.destroy_body(b)
        physics.shutdown()


def bench_physics_body_creation_at_scale():
    import engine
    from engine.physics import Physics, BodyDescription, BodyType

    physics = Physics()
    physics.start()
    for n in (100, 1_000, 10_000):
        start = _timer()
        bodies = []
        for _ in range(n):
            desc = BodyDescription(body_type=BodyType.DYNAMIC)
            bodies.append(physics.create_body(desc))
        elapsed = _timer() - start
        print(f"[physics] create {n} bodies: {elapsed*1000:.3f} ms")
        start = _timer()
        for b in bodies:
            physics.destroy_body(b)
        elapsed = _timer() - start
        print(f"[physics] destroy {n} bodies: {elapsed*1000:.3f} ms")
    physics.shutdown()


def bench_physics_raycast_at_scale():
    import engine
    from engine.physics import Physics, BodyDescription, BodyType, ColliderDescription, ColliderShape

    physics = Physics()
    physics.start()
    physics.set_gravity(0.0, 0.0, 0.0)
    floor = physics.create_body(BodyDescription(body_type=BodyType.STATIC))
    physics.create_collider(
        floor,
        ColliderDescription(shape=ColliderShape.BOX, dimensions=(100.0, 0.5, 100.0)),
    )
    for n in (100, 1_000, 10_000):
        start = _timer()
        for _ in range(n):
            physics.raycast((0.0, 10.0, 0.0), (0.0, -1.0, 0.0))
        elapsed = _timer() - start
        print(f"[physics] raycast {n}: {elapsed*1000:.3f} ms")
    physics.destroy_body(floor)
    physics.shutdown()


def bench_graphics_mesh_upload():
    g = engine.Graphics(headless=True)
    g.start()
    from engine.resources.mesh_format import build_cpu_mesh
    mesh = build_cpu_mesh(
        positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]],
        normals=[[0, 0, 1], [0, 0, 1], [0, 0, 1]],
        uvs=[[0, 0], [1, 0], [0, 1]],
    )
    n = 1_000
    start = _timer()
    handles = []
    for _ in range(n):
        handles.append(g.create_mesh_from_cpu(mesh))
    elapsed = _timer() - start
    for h in handles:
        g.destroy_mesh(h)
    print(f"[graphics] mesh upload {n}: {elapsed*1000:.3f} ms")
    g.shutdown()


def bench_graphics_sprite_batch():
    g = engine.Graphics(headless=True)
    g.start()
    renderer = engine.ForwardRenderer2D(g.device)
    tex = g.device.create_texture(engine.TextureFormat.RGBA8_UNORM, 1, 1, data=b"\xff\xff\xff\xff")
    n = 10_000
    for i in range(n):
        renderer.submit_sprite(tex, rect=np.array([float(i), 0, 1, 1], dtype=np.float32))
    start = _timer()
    metrics = renderer.render()
    elapsed = _timer() - start
    print(f"[graphics] sprite batch {n} sprites -> {metrics['draw_calls']} draw calls: {elapsed*1000:.3f} ms")
    g.device.destroy_texture(tex)
    g.shutdown()


def bench_graphics_culling():
    g = engine.Graphics(headless=True)
    g.start()
    culler = engine.FrustumCuller()
    vp = np.eye(4, dtype=np.float32)
    culler.extract_planes(vp)
    n = 10_000
    aabbs = np.zeros((n, 6), dtype=np.float32)
    aabbs[:, 0:3] = np.random.uniform(-5, 5, size=(n, 3)).astype(np.float32)
    aabbs[:, 3:6] = 0.5
    start = _timer()
    mask = culler.cull_aabbs(aabbs, n)
    elapsed = _timer() - start
    print(f"[graphics] cull {n} AABBs: {elapsed*1000:.3f} ms, visible={int(np.count_nonzero(mask))}")
    g.shutdown()


def bench_input_frame_processing():
    import pygame
    import engine
    from engine.input import Input

    inp = Input()
    inp.start()
    try:
        n = 10_000
        start = _timer()
        for _ in range(n):
            inp.begin_frame()
            inp.process_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
            inp.process_event(pygame.event.Event(pygame.KEYUP, key=pygame.K_SPACE))
            inp.process_event(pygame.event.Event(pygame.MOUSEMOTION, pos=(100, 100), rel=(1, 1)))
            inp.process_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1))
            inp.process_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1))
            inp.end_frame()
        elapsed = _timer() - start
        print(f"[input] process {n} frames x5 events: {elapsed*1000:.3f} ms")
    finally:
        inp.shutdown()


def bench_async_submit_completion():
    import engine
    from engine.tasks.system import TaskSystem

    ts = TaskSystem()
    ts.start()
    try:
        n = 10_000
        start = _timer()
        handles = [ts.submit(lambda i=i: i * i) for i in range(n)]
        for h in handles:
            h.wait(timeout=5)
        elapsed = _timer() - start
        print(f"[async] submit+complete {n} tasks: {elapsed*1000:.3f} ms")
    finally:
        ts.shutdown(wait=True)


def bench_world_create_destroy():
    import engine
    from engine.world import World as GameWorld

    n = 10_000
    start = _timer()
    for _ in range(n):
        w = GameWorld()
        w.activate()
        for _ in range(10):
            e = w.create_entity()
            w.ecs.add_transform(e)
            w.ecs.set_trs(e, (0.0, 0.0, 0.0), (0, 0, 0, 1), (1.0, 1.0, 1.0))
        w.shutdown()
    elapsed = _timer() - start
    print(f"[world] create/destroy {n} worlds x10 entities: {elapsed*1000:.3f} ms")


def bench_audio_create_destroy():
    import engine
    from engine.audio import Audio, Sound
    import numpy as np

    sample_rate = 44100
    duration = 0.1
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    wave = np.sin(440 * 2 * np.pi * t)
    wave_stereo = np.column_stack([wave, wave]).astype(np.int16)

    audio = Audio()
    audio.start()
    try:
        n = 1_000
        start = _timer()
        for _ in range(n):
            sound = Sound(source=wave_stereo, format="wav")
            audio.load_sound(sound)
            audio.unload_sound(sound)
        elapsed = _timer() - start
        print(f"[audio] load/unload {n} sounds: {elapsed*1000:.3f} ms")
    finally:
        audio.shutdown()
