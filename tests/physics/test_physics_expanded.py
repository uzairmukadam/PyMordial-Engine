"""Expanded physics contract tests (both Rapier and reference backends)."""

import pytest

import engine
from engine.physics import (
    BodyDescription,
    BodyType,
    ColliderDescription,
    ColliderShape,
    JointDescription,
    JointType,
    Physics,
    PhysicsBody,
    QueryFilter,
)


@pytest.fixture(params=["rapier", "reference"])
def physics(request):
    p = Physics(use_rapier=(request.param == "rapier"))
    p.start()
    yield p
    p.shutdown()


def _box_body(physics, position=(0.0, 0.0, 0.0), half=(1.0, 1.0, 1.0), body_type=BodyType.STATIC):
    body = physics.create_body(BodyDescription(body_type=body_type, position=position))
    collider = physics.create_collider(
        body, ColliderDescription(shape=ColliderShape.BOX, dimensions=half)
    )
    return body, collider


def test_body_ccd_and_additional_mass(physics):
    body = physics.create_body(
        BodyDescription(
            body_type=BodyType.DYNAMIC,
            position=(0.0, 2.0, 0.0),
            ccd_enabled=False,
            additional_mass=2.5,
        )
    )
    assert physics.is_body_valid(body)
    physics.sleep_body(body)
    physics.set_body_additional_mass(body, 3.0)
    assert physics.is_body_valid(body)


def test_world_solver_iterations(physics):
    physics.set_solver_iterations(8)
    assert physics.get_solver_iterations() == 8


def test_interpolation_alpha_helper():
    assert Physics.interpolation_alpha(0.0, 0.5) == 0.0
    assert Physics.interpolation_alpha(0.25, 0.5) == pytest.approx(0.5)
    assert Physics.interpolation_alpha(1.0, 0.5) == 1.0
    assert Physics.interpolation_alpha(1.0, 0.0) == 0.0


def test_joint_lifecycle(physics):
    a = physics.create_body(BodyDescription(body_type=BodyType.DYNAMIC, position=(0.0, 1.0, 0.0)))
    b = physics.create_body(BodyDescription(body_type=BodyType.DYNAMIC, position=(1.0, 1.0, 0.0)))
    joint = physics.create_joint(
        JointDescription(
            joint_type=JointType.REVOLUTE,
            body_a=a,
            body_b=b,
            anchor_a=(0.0, 0.0, 0.0),
            anchor_b=(0.0, 0.0, 0.0),
            axis=(1.0, 0.0, 0.0),
            limits=(-1.0, 1.0),
            motor_velocity=1.0,
            motor_max_force=5.0,
        )
    )
    assert not joint.is_null
    assert physics.is_joint_valid(joint)
    physics.set_joint_limits(joint, -0.5, 0.5)
    physics.set_joint_motor(joint, velocity=2.0, max_force=10.0, position=0.0)
    physics.step(1.0 / 60.0)
    physics.destroy_joint(joint)
    assert not physics.is_joint_valid(joint)


def test_all_joint_types_supported(physics):
    a = physics.create_body(BodyDescription(body_type=BodyType.DYNAMIC, position=(0.0, 2.0, 0.0)))
    b = physics.create_body(BodyDescription(body_type=BodyType.DYNAMIC, position=(1.0, 2.0, 0.0)))
    for joint_type in JointType:
        joint = physics.create_joint(
            JointDescription(
                joint_type=joint_type,
                body_a=a,
                body_b=b,
                distance=2.0,
            )
        )
        assert physics.is_joint_valid(joint)
        physics.destroy_joint(joint)


def test_raycast_all_and_shape_cast(physics):
    body, collider = _box_body(physics, position=(0.0, 0.0, 0.0), half=(1.0, 1.0, 1.0))
    hits = physics.raycast_all((-5.0, 0.0, 0.0), (1.0, 0.0, 0.0), max_distance=20.0)
    assert hits and hits[0].collider == collider
    assert hits[0].distance == pytest.approx(4.0, abs=1e-3)

    hit = physics.shape_cast(
        ColliderDescription(shape=ColliderShape.SPHERE, dimensions=(0.5,)),
        (-5.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 1.0),
        (1.0, 0.0, 0.0),
        max_distance=20.0,
    )
    assert hit is not None
    assert hit.collider == collider


def test_query_filter_excludes_collider(physics):
    _b1, col1 = _box_body(physics, position=(0.0, 0.0, 0.0), half=(1.0, 1.0, 1.0))
    _b2, col2 = _box_body(physics, position=(4.0, 0.0, 0.0), half=(1.0, 1.0, 1.0))
    first = physics.raycast((-5.0, 0.0, 0.0), (1.0, 0.0, 0.0), max_distance=20.0)
    assert first is not None and first.collider == col1

    filtered = physics.raycast(
        (-5.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
        max_distance=20.0,
        query_filter=QueryFilter(exclude_collider=col1),
    )
    assert filtered is not None and filtered.collider == col2


def test_rapier_contact_event_detail_and_event_filter():
    physics = Physics()
    physics.start()
    try:
        physics.set_gravity(0.0, -9.81, 0.0)
        ground = physics.create_body(
            BodyDescription(body_type=BodyType.STATIC, position=(0.0, 0.0, 0.0))
        )
        physics.create_collider(
            ground, ColliderDescription(shape=ColliderShape.BOX, dimensions=(2.0, 0.5, 2.0))
        )
        falling = physics.create_body(
            BodyDescription(body_type=BodyType.DYNAMIC, position=(0.0, 1.2, 0.0))
        )
        physics.create_collider(
            falling, ColliderDescription(shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5))
        )
        collected = []
        for _ in range(60):
            physics.step(1.0 / 60.0)
            collected.extend(physics.poll_collision_events())
            if collected:
                break
        assert collected
        event = collected[0]
        assert event.point is not None
        assert event.normal is not None
        assert event.distance is not None

        # Predicate event filtering works.
        assert physics.poll_collision_events(predicate=lambda e: e.started) == []
    finally:
        physics.shutdown()


def test_ecs_physics_body_component_registered():
    app = engine.Application(engine.AppConfig(name="physics-ecs", headless=True))
    try:
        app.start_world()
        physics = app.start_physics()
        entity = app.world.create_entity()
        app.ecs.add_transform(entity)
        body = app.world.create_body_for_entity(
            entity,
            BodyDescription(body_type=BodyType.DYNAMIC, position=(0.0, 3.0, 0.0)),
        )
        assert app.ecs.has_component(entity, PhysicsBody)
        component = app.ecs.get_component(entity, PhysicsBody)
        assert component is not None
        assert component.body == body
        assert physics.is_body_valid(body)
    finally:
        app.shutdown()
