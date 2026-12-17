from pymordial_gameplay import (
    ActionBinding,
    ActionMap,
    ActionSet,
    ActionValueType,
    ControlScheme,
)
from engine import (
    GamepadAxis,
    GamepadButton,
    GamepadDeviceInfo,
    Key,
    MouseButton,
)


class FakeInput:
    def __init__(self):
        self.keys_down = set()
        self.keys_pressed = set()
        self.keys_released = set()
        self.mouse_buttons_down = set()
        self.mouse_buttons_pressed = set()
        self.mouse_buttons_released = set()
        self.mouse_delta_value = (0.0, 0.0)
        self.gamepads = ()
        self.gamepad_down = {}
        self.gamepad_pressed = {}
        self.gamepad_released = {}
        self.gamepad_axes = {}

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
        return self.gamepads

    def gamepad_button_down(self, device_id, button):
        return button in self.gamepad_down.get(device_id, set())

    def gamepad_button_pressed(self, device_id, button):
        return button in self.gamepad_pressed.get(device_id, set())

    def gamepad_button_released(self, device_id, button):
        return button in self.gamepad_released.get(device_id, set())

    def gamepad_axis(self, device_id, axis):
        return self.gamepad_axes.get(device_id, {}).get(axis, 0.0)


def make_actions():
    gameplay = ActionMap("Gameplay")
    gameplay.bind(
        "jump",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(Key.SPACE),
        ActionBinding.gamepad_button(GamepadButton.SOUTH),
    )
    gameplay.bind(
        "move",
        ActionValueType.AXIS_2D,
        ActionBinding.key_composite(Key.D, Key.A),
        ActionBinding.gamepad_axis(GamepadAxis.LEFT_X),
    )
    gameplay.bind(
        "throttle",
        ActionValueType.AXIS_1D,
        ActionBinding.gamepad_axis(GamepadAxis.RIGHT_TRIGGER),
    )
    gameplay.bind(
        "camera",
        ActionValueType.AXIS_2D,
        ActionBinding.mouse_delta("delta", 1.0),
        ActionBinding.gamepad_axis(GamepadAxis.RIGHT_X),
        ActionBinding.gamepad_axis(GamepadAxis.RIGHT_Y),
    )
    return ActionSet([gameplay])


def test_digital_pressed_held_released():
    actions = make_actions()
    device = FakeInput()
    device.keys_pressed = {Key.SPACE}
    device.keys_down = {Key.SPACE}
    actions.update(device)
    assert actions.pressed("jump")
    assert actions.held("jump")

    device.keys_pressed = set()
    device.keys_down = set()
    device.keys_released = {Key.SPACE}
    actions.update(device)
    assert actions.released("jump")
    assert not actions.held("jump")


def test_multiple_bindings_and_keyboard_axis():
    actions = make_actions()
    device = FakeInput()
    device.keys_down = {Key.D}
    actions.update(device)
    assert actions.axis2d("move")[0] == 1.0


def test_gamepad_axis_and_button():
    actions = make_actions()
    device = FakeInput()
    device.gamepads = (GamepadDeviceInfo(7, "Pad"),)
    device.gamepad_down[7] = {GamepadButton.SOUTH}
    device.gamepad_axes[7] = {GamepadAxis.LEFT_X: 0.65}
    actions.lock_scheme(ControlScheme.GAMEPAD)
    actions.update(device)
    assert actions.held("jump")
    assert abs(actions.axis2d("move")[0] - 0.65) < 1e-6


def test_disabled_map_cannot_drive_actions():
    actions = make_actions()
    actions.disable_map("Gameplay")
    device = FakeInput()
    device.keys_pressed = {Key.SPACE}
    device.keys_down = {Key.SPACE}
    actions.update(device)
    assert not actions.held("jump")
    assert actions.axis2d("move") == (0.0, 0.0)


def test_active_scheme_filters_inactive_bindings():
    actions = make_actions()
    device = FakeInput()
    device.keys_down = {Key.SPACE}
    device.gamepads = (GamepadDeviceInfo(3, "Pad"),)
    device.gamepad_down[3] = {GamepadButton.SOUTH}
    actions.lock_scheme(ControlScheme.GAMEPAD)
    actions.update(device)
    assert actions.held("jump")

    actions.lock_scheme(ControlScheme.KEYBOARD_MOUSE)
    actions.update(device)
    assert actions.held("jump")


def test_manual_scheme_lock_and_unlock():
    actions = make_actions()
    actions.lock_scheme(ControlScheme.GAMEPAD)
    assert actions.active_control_scheme is ControlScheme.GAMEPAD
    actions.unlock_auto(ControlScheme.KEYBOARD_MOUSE)
    assert actions.active_control_scheme is ControlScheme.KEYBOARD_MOUSE


def test_automatic_scheme_switch_and_gamepad_identity():
    actions = make_actions()
    device = FakeInput()
    device.gamepads = (GamepadDeviceInfo(12, "Pad"),)
    device.gamepad_axes[12] = {GamepadAxis.LEFT_X: 0.8}
    actions.update(device)
    assert actions.active_control_scheme is ControlScheme.GAMEPAD
    assert actions.active_gamepad_id == 12


def test_mouse_noise_does_not_switch_scheme():
    actions = make_actions()
    device = FakeInput()
    device.mouse_delta_value = (1.0, 0.5)
    actions.update(device)
    assert actions.active_control_scheme is ControlScheme.KEYBOARD_MOUSE


def test_gamepad_drift_does_not_switch_scheme():
    actions = make_actions()
    device = FakeInput()
    device.gamepads = (GamepadDeviceInfo(12, "Pad"),)
    device.gamepad_axes[12] = {GamepadAxis.LEFT_X: 0.05}
    actions.update(device)
    assert actions.active_control_scheme is ControlScheme.KEYBOARD_MOUSE


def test_programmatic_rebinding():
    actions = make_actions()
    actions.rebind("jump", ActionBinding.key_binding(Key.E))
    device = FakeInput()
    device.keys_down = {Key.E}
    actions.update(device)
    assert actions.held("jump")


def test_mouse_1d_and_2d_axis():
    actions = make_actions()
    device = FakeInput()
    device.mouse_delta_value = (4.0, -2.0)
    actions.update(device)
    assert actions.axis2d("camera") == (4.0, -2.0)


def test_gamepad_disconnect_clears_active_id_and_resets_axes():
    actions = make_actions()
    device = FakeInput()
    device.gamepads = (GamepadDeviceInfo(12, "Pad"),)
    device.gamepad_axes[12] = {GamepadAxis.LEFT_X: 0.8, GamepadAxis.RIGHT_X: 0.9}
    actions.update(device)
    assert actions.active_control_scheme is ControlScheme.GAMEPAD
    assert actions.active_gamepad_id == 12
    assert actions.axis2d("move") == (0.8, 0.0)

    # Simulate disconnect: gamepad removed from device list.
    device.gamepads = ()
    device.gamepad_axes.clear()
    actions.update(device)
    assert actions.active_gamepad_id is None
    assert actions.axis2d("move") == (0.0, 0.0)
    assert actions.axis2d("camera") == (0.0, 0.0)
