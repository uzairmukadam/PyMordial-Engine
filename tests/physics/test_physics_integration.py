"""Physics integration tests (NC-4A)."""

import numpy as np
import engine
from engine.physics import (
    Physics,
    BodyDescription,
    BodyType,
    ColliderDescription,
    ColliderShape,
    PhysicsBody,
    PhysicsSync,
)
from engine.physics.handles import NULL_HANDLE


def test_physics_app_lifecycle():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0, headless=True))
    assert app.physics is None
    physics = app.start_physics()
    assert physics is app.physics
    app.start()
    app.step(frame_time=1.0 / 60.0)
    app.shutdown()
    assert app.physics is None


def test_physics_restart():
    app1 = engine.Application(engine.AppConfig(name="a", max_frames=0, headless=True))
    app1.start_physics()
    app1.shutdown()
    app2 = engine.Application(engine.AppConfig(name="b", max_frames=0, headless=True))
    app2.start_physics()
    app2.shutdown()


def test_ecs_to_physics_static_sync():
    """ECS transform -> Physics for static body before step."""
    app = engine.Application(engine.AppConfig(name="test", max_frames=0, headless=True))
    physics = app.start_physics()
    sync = app.physics_sync
    world = app.ecs

    entity = world.create_entity()
    world.add_transform(entity)
    world.set_trs(entity, (1.0, 2.0, 3.0), (0, 0, 0, 1), (1.0, 1.0, 1.0))

    desc = BodyDescription(body_type=BodyType.STATIC, position=(0.0, 0.0, 0.0))
    body = physics.create_body(desc)
    sync.register(entity, body, BodyType.STATIC)

    app.start()
    app.step(frame_time=1.0 / 60.0)

    tr = physics.get_body_transform(body)
    assert tr is not None
    assert tr[0] == (1.0, 2.0, 3.0)

    app.shutdown()


def test_physics_to_ecs_dynamic_sync():
    """Physics dynamic body -> ECS transform after step."""
    app = engine.Application(engine.AppConfig(name="test", max_frames=0, headless=True))
    physics = app.start_physics()
    sync = app.physics_sync
    world = app.ecs

    entity = world.create_entity()
    world.add_transform(entity)
    world.set_trs(entity, (0.0, 10.0, 0.0), (0, 0, 0, 1), (1.0, 1.0, 1.0))

    desc = BodyDescription(body_type=BodyType.DYNAMIC, position=(0.0, 10.0, 0.0))
    body = physics.create_body(desc)
    # Attach collider so body has mass and responds to gravity.
    physics.create_collider(
        body,
        ColliderDescription(shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5)),
    )
    sync.register(entity, body, BodyType.DYNAMIC)

    physics.set_gravity(0.0, -9.81, 0.0)
    app.start()
    app.step(frame_time=1.0 / 60.0)

    tr = world.get_transform(entity)
    assert tr is not None
    # Dynamic body fell under gravity.
    assert tr.position[1] < 10.0

    app.shutdown()


def test_kinematic_ecs_drives_physics():
    """ECS transform -> Physics for kinematic body before step."""
    app = engine.Application(engine.AppConfig(name="test", max_frames=0, headless=True))
    physics = app.start_physics()
    sync = app.physics_sync
    world = app.ecs

    entity = world.create_entity()
    world.add_transform(entity)
    world.set_trs(entity, (0.0, 0.0, 0.0), (0, 0, 0, 1), (1.0, 1.0, 1.0))

    desc = BodyDescription(body_type=BodyType.KINEMATIC, position=(0.0, 0.0, 0.0))
    body = physics.create_body(desc)
    sync.register(entity, body, BodyType.KINEMATIC)

    app.start()
    # Move ECS transform.
    world.set_trs(entity, (5.0, 0.0, 0.0), (0, 0, 0, 1), (1.0, 1.0, 1.0))
    app.step(frame_time=1.0 / 60.0)

    tr = physics.get_body_transform(body)
    assert tr is not None
    assert tr[0] == (5.0, 0.0, 0.0)

    app.shutdown()


def test_entity_destruction_cleanup():
    """Destroying an ECS entity removes its physics body association."""
    app = engine.Application(engine.AppConfig(name="test", max_frames=0, headless=True))
    physics = app.start_physics()
    sync = app.physics_sync
    world = app.ecs

    entity = world.create_entity()
    world.add_transform(entity)
    desc = BodyDescription(body_type=BodyType.DYNAMIC)
    body = physics.create_body(desc)
    sync.register(entity, body, BodyType.DYNAMIC)
    assert sync.has(entity)

    # Unregister from physics sync before destroying the entity (ECS does not
    # know about Physics; the caller owns this cleanup).
    sync.unregister(entity)
    world.destroy_entity(entity)
    assert not sync.has(entity)
    # Physics body still exists (physics owns its own lifecycle).
    assert physics.is_body_valid(body)
    physics.destroy_body(body)
    assert not physics.is_body_valid(body)

    # Sync should not crash on a destroyed entity during a step.
    app.start()
    app.step(frame_time=1.0 / 60.0)

    app.shutdown()


def test_physics_graphics_integration_transform_path():
    """Prove the complete transform path: ECS -> Physics -> ECS (no Graphics needed)."""
    app = engine.Application(engine.AppConfig(name="test", max_frames=0, headless=True))
    physics = app.start_physics()
    sync = app.physics_sync
    world = app.ecs

    entity = world.create_entity()
    world.add_transform(entity)
    world.set_trs(entity, (0.0, 10.0, 0.0), (0, 0, 0, 1), (1.0, 1.0, 1.0))

    desc = BodyDescription(body_type=BodyType.DYNAMIC, position=(0.0, 10.0, 0.0))
    body = physics.create_body(desc)
    # Attach collider so body has mass and responds to gravity.
    physics.create_collider(
        body,
        ColliderDescription(shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5)),
    )
    sync.register(entity, body, BodyType.DYNAMIC)

    physics.set_gravity(0.0, -9.81, 0.0)
    app.start()
    for _ in range(5):
        app.step(frame_time=1.0 / 60.0)

    tr = world.get_transform(entity)
    assert tr is not None
    assert tr.position[1] < 10.0  # fell

    app.shutdown()


def test_physics_body_component_defaults():
    comp = PhysicsBody()
    assert comp.body.is_null
    assert comp.body_type == BodyType.DYNAMIC
    assert comp.sync_enabled is True

    comp2 = PhysicsBody(body=NULL_HANDLE, body_type=BodyType.STATIC, sync_enabled=False)
    assert comp2.body_type == BodyType.STATIC
    assert comp2.sync_enabled is False


def test_multiple_bodies_batched_sync():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0, headless=True))
    physics = app.start_physics()
    sync = app.physics_sync
    world = app.ecs

    entities = []
    bodies = []
    for i in range(50):
        e = world.create_entity()
        world.add_transform(e)
        world.set_trs(e, (float(i), 0.0, 0.0), (0, 0, 0, 1), (1.0, 1.0, 1.0))
        desc = BodyDescription(body_type=BodyType.STATIC, position=(float(i), 0.0, 0.0))
        b = physics.create_body(desc)
        sync.register(e, b, BodyType.STATIC)
        entities.append(e)
        bodies.append(b)

    app.start()
    app.step(frame_time=1.0 / 60.0)

    for e, b in zip(entities, bodies):
        tr = physics.get_body_transform(b)
        assert tr is not None
        assert tr[0][0] == float(e.index)

    app.shutdown()
