"""World Core tests (NC-4B).

Tests the World abstraction: lifecycle, ECS access, physics body/collider
ownership, deterministic update, and safe cleanup.
"""

import engine
from engine.physics import BodyDescription, BodyType, ColliderDescription, ColliderShape
from engine.world import World


def test_world_creation():
    world = World()
    assert world.name == "world"
    assert world.is_active is False
    assert world.ecs is not None


def test_world_activate_deactivate():
    world = World()
    world.activate()
    assert world.is_active is True
    world.deactivate()
    assert world.is_active is False


def test_world_create_entity_requires_active():
    world = World()
    try:
        world.create_entity()
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_world_entity_lifecycle():
    world = World()
    world.activate()
    entity = world.create_entity()
    assert world.is_alive(entity) is True
    assert world.active_count == 1
    assert world.destroy_entity(entity) is True
    assert world.is_alive(entity) is False
    assert world.active_count == 0


def test_world_ecs_component_access():
    world = World()
    world.activate()
    entity = world.create_entity()
    world.ecs.add_component(entity, int, 42)
    assert world.ecs.get_component(entity, int) == 42
    world.destroy_entity(entity)


def test_world_transform_access():
    world = World()
    world.activate()
    entity = world.create_entity()
    world.ecs.add_transform(entity)
    world.ecs.set_trs(entity, (1.0, 2.0, 3.0), (0, 0, 0, 1), (1.0, 1.0, 1.0))
    tr = world.ecs.get_transform(entity)
    assert tr is not None
    assert tuple(tr.position) == (1.0, 2.0, 3.0)


def test_world_physics_body_creation():
    world = World()
    world.activate()
    physics = engine.Physics()
    physics.start()
    world.bind_physics(physics)
    try:
        entity = world.create_entity()
        body = world.create_body_for_entity(
            entity,
            BodyDescription(body_type=BodyType.DYNAMIC, position=(0.0, 5.0, 0.0)),
        )
        assert physics.is_body_valid(body)
        assert world.body_for_entity(entity) == body
        # Destroying the entity destroys the body.
        world.destroy_entity(entity)
        assert not physics.is_body_valid(body)
        assert world.body_for_entity(entity) is None
    finally:
        physics.shutdown()


def test_world_physics_collider_creation():
    world = World()
    world.activate()
    physics = engine.Physics()
    physics.start()
    world.bind_physics(physics)
    try:
        entity = world.create_entity()
        body = world.create_body_for_entity(
            entity,
            BodyDescription(body_type=BodyType.STATIC),
            collider=ColliderDescription(shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5)),
        )
        assert physics.is_body_valid(body)
        # Collider was created.
        assert world.body_for_entity(entity) == body
        world.destroy_entity(entity)
        assert not physics.is_body_valid(body)
    finally:
        physics.shutdown()


def test_world_update_noop_when_inactive():
    world = World()
    # Should not raise when inactive.
    world.update(1.0 / 60.0)


def test_world_update_active():
    world = World()
    world.activate()
    world.update(1.0 / 60.0)  # should not raise


def test_world_shutdown_cleanup():
    world = World()
    world.activate()
    physics = engine.Physics()
    physics.start()
    world.bind_physics(physics)
    try:
        entity = world.create_entity()
        body = world.create_body_for_entity(
            entity,
            BodyDescription(body_type=BodyType.DYNAMIC),
        )
        assert physics.is_body_valid(body)
        world.shutdown()
        assert not physics.is_body_valid(body)
        assert world.is_active is False
        assert world.active_count == 0
    finally:
        physics.shutdown()


def test_world_no_physics_bound():
    world = World()
    world.activate()
    entity = world.create_entity()
    try:
        world.create_body_for_entity(
            entity, BodyDescription(body_type=BodyType.DYNAMIC)
        )
        assert False, "expected RuntimeError"
    except RuntimeError:
        pass


def test_world_restart():
    world1 = World()
    world1.activate()
    entity = world1.create_entity()
    world1.shutdown()
    world2 = World()
    world2.activate()
    entity2 = world2.create_entity()
    assert world2.is_alive(entity2)
    world2.shutdown()


def test_world_app_integration():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    assert app.world is not None
    assert app.world.is_active is False
    app.start_world()
    assert app.world.is_active is True
    app.start()
    app.step(frame_time=1.0 / 60.0)
    app.shutdown()
    assert app.world.is_active is False


def test_world_no_cross_world_state_leak():
    world1 = World()
    world1.activate()
    e1 = world1.create_entity()
    world1.shutdown()

    world2 = World()
    world2.activate()
    e2 = world2.create_entity()
    assert world2.is_alive(e2)
    assert not world1.is_alive(e1)
    world2.shutdown()


def test_world_physics_body_ownership_cleanup_on_world_shutdown():
    world = World()
    world.activate()
    physics = engine.Physics()
    physics.start()
    world.bind_physics(physics)
    try:
        entity = world.create_entity()
        body = world.create_body_for_entity(
            entity,
            BodyDescription(body_type=BodyType.DYNAMIC),
            collider=ColliderDescription(shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5)),
        )
        assert physics.is_body_valid(body)
        world.shutdown()
        assert not physics.is_body_valid(body)
    finally:
        physics.shutdown()
