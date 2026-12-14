import math

from engine import Application, AppConfig, PerspectiveCamera
from pymordial_gameplay import (
    CharacterConfig,
    CharacterMotor,
    CameraRig,
)
from pymordial_physics_reference import PurePhysicsBackend


def make_motor():
    app = Application(AppConfig(name="motor", fixed_hz=60))
    physics = app.start_physics(device=PurePhysicsBackend())
    world = app.start_world()
    motor = CharacterMotor.spawn(
        world,
        physics,
        position=(0.0, 2.0, 0.0),
        config=CharacterConfig(),
    )
    return app, physics, world, motor


def test_character_initialization_and_stationary_behavior():
    app, physics, world, motor = make_motor()
    motor.fixed_update(1.0 / 60.0)
    assert motor.state.grounded is False
    assert motor.state.velocity[0] == 0.0
    assert motor.state.velocity[2] == 0.0


def test_character_accelerates_decelerates_and_limits_speed():
    app, physics, world, motor = make_motor()
    motor.set_movement_intent((1.0, 0.0))
    for _ in range(120):
        motor.fixed_update(1.0 / 60.0)
    assert motor.state.velocity[0] <= motor.config.max_speed
    assert motor.state.velocity[0] > 0.0

    motor.set_movement_intent((0.0, 0.0))
    for _ in range(120):
        motor.fixed_update(1.0 / 60.0)
    assert abs(motor.state.velocity[0]) < 0.1


def test_character_jump_request_and_facing():
    app, physics, world, motor = make_motor()
    motor.state.grounded = True
    motor.request_jump()
    motor.fixed_update(1.0 / 60.0)
    assert motor.state.jump_active
    assert motor.state.velocity[1] >= motor.config.jump_impulse

    motor.set_movement_intent((0.0, 1.0))
    motor.fixed_update(1.0 / 60.0)
    assert motor.state.movement_direction[2] > 0.0


def test_character_external_impulse():
    app, physics, world, motor = make_motor()
    motor.apply_external_impulse((1.0, 0.0, 0.0))
    motor.fixed_update(1.0 / 60.0)
    assert motor.state.velocity[0] >= 0.0


def test_camera_rig_follow_offset_snap_and_reset():
    app = Application(AppConfig(name="camera"))
    world = app.start_world()
    entity = world.create_entity()
    world.ecs.add_transform(entity)
    world.ecs.set_position(entity, (10.0, 2.0, 3.0))
    camera = PerspectiveCamera()
    rig = CameraRig(camera, world.ecs, target_entity=entity, distance=5.0)
    rig.snap_to_target()
    assert camera.target[0] == 10.0
    assert camera.target[1] == 3.2
    assert abs(float(camera.position[0] - 10.0)) < 5.1
    rig.reset(snap=True)


def test_camera_pitch_limits_and_dt_smoothing():
    app = Application(AppConfig(name="camera"))
    world = app.start_world()
    entity = world.create_entity()
    world.ecs.add_transform(entity)
    world.ecs.set_position(entity, (0.0, 0.0, 0.0))
    camera = PerspectiveCamera()
    rig = CameraRig(camera, world.ecs, target_entity=entity)

    class Actions:
        def axis2d(self, name):
            return (100.0, -1000.0)

    rig.set_actions(Actions())
    rig.update(1.0 / 60.0)
    assert rig.pitch == rig.pitch_max

    rig.target_entity = entity
    rig.update(1.0)
    assert camera.target is not None


def test_camera_arbitrary_resolver_target():
    app = Application(AppConfig(name="camera"))
    world = app.start_world()
    entity = world.create_entity()
    world.ecs.add_transform(entity)
    world.ecs.set_position(entity, (4.0, 1.0, 2.0))
    camera = PerspectiveCamera()
    rig = CameraRig(
        camera,
        world.ecs,
        target_resolver=lambda: entity,
    )
    rig.snap_to_target()
    assert camera.target[0] == 4.0
    assert camera.target[2] == 2.0
