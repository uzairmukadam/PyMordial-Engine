"""Physics unit tests."""

import numpy as np
import engine
from engine.physics import (
    Physics,
    BodyDescription,
    BodyType,
    ColliderDescription,
    ColliderShape,
    CollisionFilter,
    CollisionLayer,
    RayHit,
    OverlapResult,
    CollisionEvent,
    SensorEvent,
    PhysicsDeviceError,
)


def _make_body(physics, body_type=BodyType.DYNAMIC, with_collider=True):
    desc = BodyDescription(body_type=body_type, position=(0.0, 5.0, 0.0))
    body = physics.create_body(desc)
    if with_collider:
        col_desc = ColliderDescription(shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5))
        physics.create_collider(body, col_desc)
    return body


def _make_box_collider(physics, body, half=(0.5, 0.5, 0.5)):
    desc = ColliderDescription(shape=ColliderShape.BOX, dimensions=half)
    return physics.create_collider(body, desc)


# --------------------------------------------------------------------------- #
# Initialization / optional
# --------------------------------------------------------------------------- #


def test_physics_initialization():
    physics = Physics()
    physics.start()
    assert physics.is_body_valid is not None
    caps = physics.capabilities
    assert caps.backend == "Rapier"
    assert caps.ccd is True
    physics.shutdown()


def test_physics_optional_unused():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    assert app.physics is None
    app.start()
    app.shutdown()


def test_pure_backend_available():
    physics = Physics(use_rapier=False)
    physics.start()
    assert physics.capabilities.backend == "PurePython"
    physics.shutdown()


# --------------------------------------------------------------------------- #
# Gravity / fixed stepping
# --------------------------------------------------------------------------- #


def test_gravity():
    physics = Physics()
    physics.start()
    physics.set_gravity(0.0, -9.81, 0.0)
    gx, gy, gz = physics.get_gravity()
    assert gx == 0.0
    assert abs(gy - (-9.81)) < 1e-4
    assert gz == 0.0
    physics.shutdown()


def test_fixed_stepping_dynamic_falls():
    physics = Physics()
    physics.start()
    physics.set_gravity(0.0, -9.81, 0.0)
    body = _make_body(physics, BodyType.DYNAMIC)
    start = physics.get_body_transform(body)
    start_y = start[0][1]
    for _ in range(60):
        physics.step(1.0 / 60.0)
    end = physics.get_body_transform(body)
    assert end[0][1] < start_y
    physics.shutdown()


def test_static_body_does_not_move():
    physics = Physics()
    physics.start()
    physics.set_gravity(0.0, -9.81, 0.0)
    body = _make_body(physics, BodyType.STATIC)
    start = physics.get_body_transform(body)
    for _ in range(60):
        physics.step(1.0 / 60.0)
    end = physics.get_body_transform(body)
    assert end == start
    physics.shutdown()


def test_kinematic_body_follows_ecs():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.KINEMATIC, with_collider=False)
    physics.set_body_transform(body, (1.0, 2.0, 3.0), (0, 0, 0, 1))
    physics.step(1.0 / 60.0)
    tr = physics.get_body_transform(body)
    assert tr[0] == (1.0, 2.0, 3.0)
    physics.shutdown()


# --------------------------------------------------------------------------- #
# Colliders
# --------------------------------------------------------------------------- #


def test_box_collider_raycast():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.STATIC, with_collider=False)
    physics.set_body_transform(body, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    col = _make_box_collider(physics, body, half=(0.5, 0.5, 0.5))
    hit = physics.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0))
    assert hit is not None
    assert isinstance(hit, RayHit)
    assert hit.collider == col
    assert hit.body == body
    physics.shutdown()


def test_sphere_collider():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.STATIC, with_collider=False)
    physics.set_body_transform(body, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    desc = ColliderDescription(shape=ColliderShape.SPHERE, dimensions=(1.0,))
    col = physics.create_collider(body, desc)
    hit = physics.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0))
    assert hit is not None
    assert hit.collider == col
    physics.destroy_collider(col)
    assert not physics.is_collider_valid(col)
    hit = physics.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0))
    assert hit is None
    physics.shutdown()


def test_capsule_collider():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.STATIC, with_collider=False)
    physics.set_body_transform(body, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    desc = ColliderDescription(shape=ColliderShape.CAPSULE, dimensions=(0.5, 0.5))
    col = physics.create_collider(body, desc)
    hit = physics.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0))
    assert hit is not None
    physics.shutdown()


def test_convex_hull_collider():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.STATIC, with_collider=False)
    physics.set_body_transform(body, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    verts = (
        -0.5, -0.5, -0.5, 0.5, -0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5,
        -0.5, -0.5, 0.5, 0.5, -0.5, 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, 0.5,
    )
    desc = ColliderDescription(shape=ColliderShape.CONVEX_HULL, vertices=verts)
    col = physics.create_collider(body, desc)
    hit = physics.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0))
    assert hit is not None
    physics.shutdown()


def test_triangle_mesh_collider():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.STATIC, with_collider=False)
    physics.set_body_transform(body, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    verts = (-1.0, 0.0, -1.0, 1.0, 0.0, -1.0, 1.0, 0.0, 1.0, -1.0, 0.0, 1.0)
    indices = (0, 1, 2, 0, 2, 3)
    desc = ColliderDescription(
        shape=ColliderShape.TRIANGLE_MESH, vertices=verts, indices=indices
    )
    col = physics.create_collider(body, desc)
    hit = physics.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0))
    assert hit is not None
    physics.shutdown()


def test_multiple_colliders_on_one_body():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.STATIC, with_collider=False)
    c1 = _make_box_collider(physics, body, half=(0.5, 0.5, 0.5))
    c2 = physics.create_collider(
        body, ColliderDescription(shape=ColliderShape.SPHERE, dimensions=(0.5,))
    )
    hit = physics.raycast((0.0, 5.0, 0.0), (0.0, -1.0, 0.0))
    assert hit is not None
    assert hit.collider in (c1, c2)
    physics.destroy_body(body)
    assert not physics.is_collider_valid(c1)
    assert not physics.is_collider_valid(c2)
    physics.shutdown()


# --------------------------------------------------------------------------- #
# Body removal / stale handles
# --------------------------------------------------------------------------- #


def test_body_removal():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.DYNAMIC)
    assert physics.is_body_valid(body)
    physics.destroy_body(body)
    assert not physics.is_body_valid(body)
    physics.destroy_body(body)
    assert not physics.is_body_valid(body)
    physics.shutdown()


def test_stale_handle_rejected():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.DYNAMIC)
    physics.destroy_body(body)
    physics.set_body_transform(body, (1, 2, 3), (0, 0, 0, 1))
    assert physics.get_body_transform(body) is None
    physics.apply_impulse(body, (1, 0, 0))
    physics.shutdown()


# --------------------------------------------------------------------------- #
# Forces / impulses / velocity / damping
# --------------------------------------------------------------------------- #


def test_apply_impulse_changes_velocity():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.DYNAMIC)
    physics.apply_impulse(body, (10.0, 0.0, 0.0))
    physics.step(1.0 / 60.0)
    vel = physics.get_body_linear_velocity(body)
    assert vel is not None
    assert vel[0] > 0.0
    physics.shutdown()


def test_apply_force_changes_velocity():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.DYNAMIC)
    physics.apply_force(body, (10.0, 0.0, 0.0))
    physics.step(1.0 / 60.0)
    vel = physics.get_body_linear_velocity(body)
    assert vel is not None
    assert vel[0] > 0.0
    physics.shutdown()


def test_set_and_get_linear_velocity():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.DYNAMIC)
    physics.set_body_linear_velocity(body, (1.0, 2.0, 3.0))
    vel = physics.get_body_linear_velocity(body)
    assert vel == (1.0, 2.0, 3.0)
    physics.shutdown()


def test_set_and_get_angular_velocity():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.DYNAMIC)
    physics.set_body_angular_velocity(body, (0.0, 1.0, 0.0))
    vel = physics.get_body_angular_velocity(body)
    assert vel == (0.0, 1.0, 0.0)
    physics.shutdown()


def test_damping():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.DYNAMIC)
    physics.set_body_linear_velocity(body, (10.0, 0.0, 0.0))
    physics.set_body_damping(body, 1.0, 0.0)
    physics.step(1.0 / 60.0)
    vel = physics.get_body_linear_velocity(body)
    assert vel is not None
    assert abs(vel[0]) < 10.0
    physics.shutdown()


def test_gravity_scale():
    physics = Physics()
    physics.start()
    physics.set_gravity(0.0, -9.81, 0.0)
    b1 = _make_body(physics, BodyType.DYNAMIC)
    physics.set_body_gravity_scale(b1, 0.0)
    b2 = _make_body(physics, BodyType.DYNAMIC)
    physics.set_body_gravity_scale(b2, 1.0)
    start1 = physics.get_body_transform(b1)
    start2 = physics.get_body_transform(b2)
    for _ in range(60):
        physics.step(1.0 / 60.0)
    t1 = physics.get_body_transform(b1)
    t2 = physics.get_body_transform(b2)
    assert abs(t1[0][1] - start1[0][1]) < 0.01
    assert t2[0][1] < start2[0][1]
    physics.shutdown()


def test_rotation_locked_body_keeps_orientation():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.DYNAMIC)
    physics.set_body_angular_velocity(body, (0.0, 5.0, 0.0))
    physics.set_body_rotation_locked(body, True)
    for _ in range(60):
        physics.step(1.0 / 60.0)
    transform = physics.get_body_transform(body)
    assert abs(transform[1][1]) < 1e-4
    angvel = physics.get_body_angular_velocity(body)
    assert angvel is not None
    assert all(abs(v) < 1e-4 for v in angvel)
    physics.shutdown()


# --------------------------------------------------------------------------- #
# Sleep / wake
# --------------------------------------------------------------------------- #


def test_wake_body():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.DYNAMIC)
    physics.wake_body(body)
    physics.shutdown()


# --------------------------------------------------------------------------- #
# Collision filtering
# --------------------------------------------------------------------------- #


def test_collision_filtering_prevents_collision():
    physics = Physics()
    physics.start()
    physics.set_gravity(0.0, 0.0, 0.0)
    b1 = _make_body(physics, BodyType.STATIC, with_collider=False)
    b2 = _make_body(physics, BodyType.STATIC, with_collider=False)
    c1 = _make_box_collider(physics, b1, half=(0.5, 0.5, 0.5))
    c2 = _make_box_collider(physics, b2, half=(0.5, 0.5, 0.5))
    physics.set_collider_filter(
        c1, CollisionFilter(layers=CollisionLayer.LAYER_1, mask=CollisionLayer.LAYER_1)
    )
    physics.set_collider_filter(
        c2, CollisionFilter(layers=CollisionLayer.LAYER_2, mask=CollisionLayer.LAYER_2)
    )
    physics.set_body_transform(b2, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    physics.set_body_transform(b1, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    physics.step(1.0 / 60.0)
    events = physics.poll_collision_events()
    assert len(events) == 0
    physics.shutdown()


# --------------------------------------------------------------------------- #
# Sensors
# --------------------------------------------------------------------------- #


def test_sensor_events():
    physics = Physics()
    physics.start()
    physics.set_gravity(0.0, -9.81, 0.0)
    sensor_body = _make_body(physics, BodyType.STATIC, with_collider=False)
    physics.set_body_transform(sensor_body, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    sensor_desc = ColliderDescription(
        shape=ColliderShape.BOX, dimensions=(1.0, 1.0, 1.0), is_sensor=True
    )
    sensor_col = physics.create_collider(sensor_body, sensor_desc)
    other_body = _make_body(physics, BodyType.DYNAMIC, with_collider=False)
    physics.set_body_transform(other_body, (0.0, 5.0, 0.0), (0, 0, 0, 1))
    other_col = _make_box_collider(physics, other_body, half=(0.1, 0.1, 0.1))
    device = physics.device
    for bh in (sensor_body, other_body):
        rh = device._bodies.get(bh.index)
        rapier_body = device._world.rigid_bodies.get(rh)
        rapier_body.ccd_enabled = True
    events = []
    for _ in range(120):
        physics.step(1.0 / 60.0)
        events.extend(physics.poll_sensor_events())
        if events:
            break
    assert len(events) >= 1
    assert isinstance(events[0], SensorEvent)
    physics.shutdown()


# --------------------------------------------------------------------------- #
# Collision start/stop
# --------------------------------------------------------------------------- #


def test_collision_start_stop_events():
    physics = Physics()
    physics.start()
    physics.set_gravity(0.0, -9.81, 0.0)
    b1 = _make_body(physics, BodyType.STATIC, with_collider=False)
    b2 = _make_body(physics, BodyType.DYNAMIC, with_collider=False)
    c1 = _make_box_collider(physics, b1, half=(0.5, 0.5, 0.5))
    c2 = _make_box_collider(physics, b2, half=(0.5, 0.5, 0.5))
    physics.set_body_transform(b2, (0.0, 5.0, 0.0), (0, 0, 0, 1))
    physics.set_body_transform(b1, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    device = physics.device
    for bh in (b1, b2):
        rh = device._bodies.get(bh.index)
        rapier_body = device._world.rigid_bodies.get(rh)
        rapier_body.ccd_enabled = True
    events = []
    for _ in range(120):
        physics.step(1.0 / 60.0)
        events.extend(physics.poll_collision_events())
        if events:
            break
    starts = [e for e in events if e.started]
    assert len(starts) >= 1
    physics.step(1.0 / 60.0)
    events = physics.poll_collision_events()
    starts = [e for e in events if e.started]
    assert len(starts) == 0
    physics.set_body_linear_velocity(b2, (0.0, 20.0, 0.0))
    stops = []
    for _ in range(60):
        physics.step(1.0 / 60.0)
        stops.extend(e for e in physics.poll_collision_events() if not e.started)
        if stops:
            break
    assert len(stops) >= 1
    physics.shutdown()


# --------------------------------------------------------------------------- #
# Queries
# --------------------------------------------------------------------------- #


def test_raycast_miss():
    physics = Physics()
    physics.start()
    hit = physics.raycast((0.0, 5.0, 0.0), (0.0, 1.0, 0.0))
    assert hit is None
    physics.shutdown()


def test_overlap_point():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.STATIC)
    physics.set_body_transform(body, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    _make_box_collider(physics, body, half=(0.5, 0.5, 0.5))
    results = physics.overlap_point((0.0, 0.0, 0.0))
    assert len(results) >= 1
    assert isinstance(results[0], OverlapResult)
    results = physics.overlap_point((100.0, 100.0, 100.0))
    assert len(results) == 0
    physics.shutdown()


def test_overlap_shape():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.STATIC)
    physics.set_body_transform(body, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    _make_box_collider(physics, body, half=(0.5, 0.5, 0.5))
    desc = ColliderDescription(shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5))
    results = physics.overlap_shape(desc, (0.0, 0.0, 0.0), (0, 0, 0, 1))
    assert len(results) >= 1
    results = physics.overlap_shape(desc, (100.0, 100.0, 100.0), (0, 0, 0, 1))
    assert len(results) == 0
    physics.shutdown()


# --------------------------------------------------------------------------- #
# CCD configuration
# --------------------------------------------------------------------------- #


def test_ccd_configuration():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.DYNAMIC)
    caps = physics.capabilities
    assert caps.ccd is True
    physics.shutdown()


# --------------------------------------------------------------------------- #
# ECS sync
# --------------------------------------------------------------------------- #


def test_ecs_sync_register_and_body_for():
    from engine.physics.ecs_sync import PhysicsSync

    physics = Physics()
    physics.start()
    sync = PhysicsSync(physics.device)
    world = engine.World()
    entity = world.create_entity()
    world.add_transform(entity)
    body = _make_body(physics, BodyType.DYNAMIC)
    sync.register(entity, body, BodyType.DYNAMIC)
    assert sync.body_for(entity) == body
    assert sync.body_type_for(entity) == BodyType.DYNAMIC
    sync.unregister(entity)
    assert sync.body_for(entity) is None
    physics.shutdown()


# --------------------------------------------------------------------------- #
# No backend objects leak
# --------------------------------------------------------------------------- #


def test_no_rapier_objects_public():
    physics = Physics()
    physics.start()
    body = _make_body(physics, BodyType.DYNAMIC)
    col = _make_box_collider(physics, body)
    assert body.index >= 0
    assert col.index >= 0
    assert not body.is_null
    assert not col.is_null
    physics.shutdown()
