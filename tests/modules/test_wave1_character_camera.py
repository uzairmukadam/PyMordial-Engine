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


def test_player_controller_camera_relative_and_diagonal_normalized():
    from pymordial_gameplay import (
        ActionBinding,
        ActionMap,
        ActionSet,
        ActionValueType,
        CameraRigModule,
        InputActionsModule,
        PlayerControllerModule,
    )
    from engine import Key

    app = Application(AppConfig(name="cam_rel", fixed_hz=60))
    app.start_input()
    physics = app.start_physics(device=PurePhysicsBackend())
    world = app.start_world()

    gameplay = ActionMap("Gameplay")
    gameplay.bind(
        "move",
        ActionValueType.AXIS_2D,
        ActionBinding.key_composite(Key.D, Key.A, axis="x"),
        ActionBinding.key_composite(Key.W, Key.S, axis="y"),
    )
    gameplay.bind("jump", ActionValueType.DIGITAL, ActionBinding.key_binding(Key.SPACE))
    actions = ActionSet([gameplay])

    class FakeInput:
        def __init__(self):
            self.keys_down = set()

        def key_down(self, key):
            return key in self.keys_down

        def key_pressed(self, key):
            return False

        def key_released(self, key):
            return False

        def mouse_delta(self):
            return (0.0, 0.0)

        def mouse_button_pressed(self, button):
            return False

        def gamepad_devices(self):
            return ()

    fake_input = FakeInput()
    actions_mod = InputActionsModule(actions)
    actions_mod._input = fake_input
    cam = PerspectiveCamera()
    rig = CameraRig(cam, world.ecs, yaw=0.0, pitch=-0.6)
    cam_mod = CameraRigModule()
    cam_mod.add_rig(rig)
    player_mod = PlayerControllerModule()

    app.add_module_instance(actions_mod)
    app.add_module_instance(cam_mod)
    app.add_module_instance(player_mod)
    app.start()

    motor = CharacterMotor.spawn(world, physics, position=(0.0, 2.0, 0.0))
    player_mod.bind_motor(motor)
    rig.set_target_entity(motor.entity)
    rig.snap_to_target()

    # Rotate camera 90 degrees right: forward is +X, right is +Z, left is -Z.
    rig.yaw = math.pi * 0.5
    rig.snap_to_target()

    fake_input.keys_down = {Key.W}
    actions.update(fake_input, 1.0 / 60.0)
    player_mod.on_fixed_update(app, 1.0 / 60.0)
    assert motor._intent.planar[0] > 0.99
    assert abs(motor._intent.planar[1]) < 1e-5

    fake_input.keys_down = {Key.A}
    actions.update(fake_input, 1.0 / 60.0)
    player_mod.on_fixed_update(app, 1.0 / 60.0)
    assert abs(motor._intent.planar[0]) < 1e-5
    assert motor._intent.planar[1] < -0.99

    fake_input.keys_down = {Key.D}
    actions.update(fake_input, 1.0 / 60.0)
    player_mod.on_fixed_update(app, 1.0 / 60.0)
    assert abs(motor._intent.planar[0]) < 1e-5
    assert motor._intent.planar[1] > 0.99

    # Diagonal W+D must be normalized to unit magnitude.
    fake_input.keys_down = {Key.W, Key.D}
    actions.update(fake_input, 1.0 / 60.0)
    player_mod.on_fixed_update(app, 1.0 / 60.0)
    mag = math.hypot(*motor._intent.planar)
    assert abs(mag - 1.0) < 1e-5
    app.shutdown()


def test_camera_rig_gamepad_deadzone_curve_and_speed():
    from pymordial_gameplay import ControlScheme

    app = Application(AppConfig(name="cam_pad"))
    world = app.start_world()
    entity = world.create_entity()
    world.ecs.add_transform(entity)
    world.ecs.set_position(entity, (0.0, 0.0, 0.0))
    camera = PerspectiveCamera()
    rig = CameraRig(camera, world.ecs, target_entity=entity, yaw=0.0, pitch=0.0)

    class PadActions:
        active_control_scheme = ControlScheme.GAMEPAD

        def __init__(self, val):
            self.val = val

        def axis2d(self, name):
            return self.val

    # Inside deadzone -> no drift.
    rig.set_actions(PadActions((0.08, -0.05)))
    rig.update(0.1)
    assert rig.yaw == 0.0
    assert rig.pitch == 0.0

    # Full X deflection for 0.5s -> 240 deg/s * 0.5s = 120 deg.
    rig.set_actions(PadActions((1.0, 0.0)))
    rig.update(0.5)
    assert abs(rig.yaw - math.radians(120.0)) < 1e-4

    # Small deflection -> lower angular speed than linear due to exponent 1.5.
    rig.yaw = 0.0
    rig.set_actions(PadActions((0.5, 0.0)))
    rig.update(1.0)
    expected_norm = (0.5 - 0.12) / (1.0 - 0.12)
    expected_yaw = (expected_norm ** 1.5) * math.radians(240.0)
    assert abs(rig.yaw - expected_yaw) < 1e-4

    # Frame-rate independence: two 0.25s steps == one 0.5s step.
    rig.yaw = 0.0
    rig.set_actions(PadActions((0.8, 0.0)))
    rig.update(0.25)
    rig.update(0.25)
    yaw_two_steps = rig.yaw
    rig.yaw = 0.0
    rig.update(0.5)
    assert abs(yaw_two_steps - rig.yaw) < 1e-6

    # Pitch clamping at extremes & no NaNs.
    rig.set_actions(PadActions((0.0, -1.0)))
    rig.update(5.0)
    assert rig.pitch == rig.pitch_max
    assert all(math.isfinite(float(v)) for v in camera.position)
    rig.set_actions(PadActions((0.0, 1.0)))
    rig.update(5.0)
    assert rig.pitch == rig.pitch_min
    assert all(math.isfinite(float(v)) for v in camera.position)
    app.shutdown()


def test_camera_and_character_config_validation():
    import pytest

    app = Application(AppConfig(name="cfg_val"))
    world = app.start_world()
    cam = PerspectiveCamera()

    with pytest.raises(ValueError):
        CameraRig(cam, world.ecs, distance=0.0)
    with pytest.raises(ValueError):
        CameraRig(cam, world.ecs, pitch_min=0.5, pitch_max=-0.5)
    with pytest.raises(ValueError):
        CameraRig(cam, world.ecs, pitch_max=math.pi * 0.5)
    with pytest.raises(ValueError):
        CameraRig(cam, world.ecs, gamepad_deadzone=1.0)
    with pytest.raises(ValueError):
        CameraRig(cam, world.ecs, gamepad_response_exponent=0.0)
    with pytest.raises(ValueError):
        CameraRig(cam, world.ecs, gamepad_yaw_speed=-10.0)

    with pytest.raises(ValueError):
        CharacterConfig(max_speed=-1.0)
    with pytest.raises(ValueError):
        CharacterConfig(collider_radius=0.0)
    app.shutdown()


def test_extreme_pitch_and_analog_magnitude_preserved():
    from pymordial_gameplay import (
        ActionBinding,
        ActionMap,
        ActionSet,
        ActionValueType,
        CameraRigModule,
        ControlScheme,
        InputActionsModule,
        PlayerControllerModule,
    )
    from engine import GamepadAxis, GamepadDeviceInfo, Key

    app = Application(AppConfig(name="pitch_analog", fixed_hz=60))
    app.start_input()
    physics = app.start_physics(device=PurePhysicsBackend())
    world = app.start_world()

    gameplay = ActionMap("Gameplay")
    gameplay.bind(
        "move",
        ActionValueType.AXIS_2D,
        ActionBinding.key_composite(Key.D, Key.A, axis="x"),
        ActionBinding.key_composite(Key.W, Key.S, axis="y"),
        ActionBinding.gamepad_axis(GamepadAxis.LEFT_X, deadzone=0.12),
        ActionBinding.gamepad_axis(GamepadAxis.LEFT_Y, scale=-1.0, deadzone=0.12),
    )
    gameplay.bind("jump", ActionValueType.DIGITAL, ActionBinding.key_binding(Key.SPACE))
    actions = ActionSet([gameplay])

    class FakeInput:
        def __init__(self):
            self.keys_down = set()
            self.gamepads = (GamepadDeviceInfo(1, "Pad"),)
            self.axes = {1: {}}

        def key_down(self, key):
            return key in self.keys_down

        def key_pressed(self, key):
            return False

        def key_released(self, key):
            return False

        def mouse_delta(self):
            return (0.0, 0.0)

        def mouse_button_pressed(self, button):
            return False

        def gamepad_devices(self):
            return self.gamepads

        def gamepad_button_pressed(self, device_id, button):
            return False

        def gamepad_axis(self, device_id, axis):
            return self.axes.get(device_id, {}).get(axis, 0.0)

    fake_input = FakeInput()
    actions_mod = InputActionsModule(actions)
    actions_mod._input = fake_input
    cam = PerspectiveCamera()
    rig = CameraRig(cam, world.ecs, yaw=0.0, pitch=-1.20)
    cam_mod = CameraRigModule()
    cam_mod.add_rig(rig)
    player_mod = PlayerControllerModule()

    app.add_module_instance(actions_mod)
    app.add_module_instance(cam_mod)
    app.add_module_instance(player_mod)
    app.start()

    motor = CharacterMotor.spawn(world, physics, position=(0.0, 2.0, 0.0))
    player_mod.bind_motor(motor)
    rig.set_target_entity(motor.entity)
    rig.snap_to_target()

    # Extreme downward pitch still gives unit horizontal movement for W.
    fake_input.keys_down = {Key.W}
    actions.update(fake_input, 1.0 / 60.0)
    player_mod.on_fixed_update(app, 1.0 / 60.0)
    assert abs(math.hypot(*motor._intent.planar) - 1.0) < 1e-5

    # Analog half-stick magnitude is preserved.
    fake_input.keys_down = set()
    actions.lock_scheme(ControlScheme.GAMEPAD)
    fake_input.axes[1] = {GamepadAxis.LEFT_Y: -0.5}
    actions.update(fake_input, 1.0 / 60.0)
    player_mod.on_fixed_update(app, 1.0 / 60.0)
    assert abs(math.hypot(*motor._intent.planar) - 0.5) < 1e-5
    assert motor._intent.planar[1] < -0.49
    app.shutdown()
