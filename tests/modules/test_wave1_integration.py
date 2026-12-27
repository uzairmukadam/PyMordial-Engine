from engine import Application, AppConfig, Key, PerspectiveCamera
from pymordial_gameplay import (
    ActionBinding,
    ActionMap,
    ActionSet,
    ActionValueType,
    CharacterMotor,
    CameraRig,
)
from pymordial_level import Level
from pymordial_physics_reference import PurePhysicsBackend


class FakeInput:
    def __init__(self):
        self.keys_down = set()
        self.keys_pressed = set()
        self.keys_released = set()
        self.mouse_buttons_down = set()
        self.mouse_buttons_pressed = set()
        self.mouse_buttons_released = set()
        self.mouse_delta_value = (0.0, 0.0)

    def key_down(self, key):
        return key in self.keys_down

    def key_pressed(self, key):
        return key in self.keys_pressed

    def key_released(self, key):
        return key in self.keys_released

    def mouse_button_down(self, button):
        return button in self.mouse_buttons_down

    def mouse_button_pressed(self, button):
        return button in self.mouse_buttons_pressed

    def mouse_button_released(self, button):
        return button in self.mouse_buttons_released

    def mouse_delta(self):
        return self.mouse_delta_value

    def mouse_position(self):
        return (0.0, 0.0)

    def mouse_scroll(self):
        return (0.0, 0.0)

    def gamepad_devices(self):
        return ()

    def gamepad_button_down(self, device_id, button):
        return False

    def gamepad_button_pressed(self, device_id, button):
        return False

    def gamepad_button_released(self, device_id, button):
        return False

    def gamepad_axis(self, device_id, axis):
        return 0.0


def test_input_actions_motor_camera_level_integration():
    app = Application(AppConfig(name="integration", fixed_hz=60))
    physics = app.start_physics(device=PurePhysicsBackend())
    world = app.start_world()

    level = Level("test")
    level.activate(app)
    entity = level.create_entity(app)
    world.ecs.add_transform(entity)
    world.ecs.set_position(entity, (0.0, 2.0, 0.0))

    gameplay = ActionMap("Gameplay")
    gameplay.bind(
        "move",
        ActionValueType.AXIS_2D,
        ActionBinding.key_composite(Key.D, Key.A),
    )
    gameplay.bind(
        "jump",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(Key.SPACE),
    )
    gameplay.bind(
        "camera",
        ActionValueType.AXIS_2D,
        ActionBinding.mouse_delta("delta", 1.0),
    )
    actions = ActionSet([gameplay])

    motor = CharacterMotor.spawn(world, physics, position=(0.0, 2.0, 0.0))
    motor_entity = motor.entity

    fake_input = FakeInput()
    fake_input.keys_down = {Key.D}
    actions.update(fake_input, 1.0 / 60.0)
    motor.set_movement_intent(actions.axis2d("move"), jump_requested=actions.pressed("jump"))
    motor.fixed_update(1.0 / 60.0)

    camera = PerspectiveCamera()
    rig = CameraRig(camera, world.ecs, target_entity=motor_entity)
    rig.set_actions(actions)
    rig.snap_to_target()

    assert motor.state.velocity[0] > 0.0
    assert camera.target is not None
    assert camera.target[1] >= 2.0

    level.deactivate(app)
