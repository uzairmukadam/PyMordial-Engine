import pytest

from engine import (
    Input,
    InputDevice,
    GamepadAxis,
    GamepadButton,
    GamepadDeviceInfo,
    InputState,
)


class FakeGamepadDevice(InputDevice):
    def __init__(self):
        self.devices = ()
        self.keys_down = set()
        self.keys_pressed = set()
        self.keys_released = set()
        self.mouse_buttons_down = set()
        self.mouse_buttons_pressed = set()
        self.mouse_buttons_released = set()
        self.mouse_delta_value = (0.0, 0.0)
        self.gamepad_buttons_down = {}
        self.gamepad_buttons_pressed = {}
        self.gamepad_buttons_released = {}
        self.gamepad_axes = {}

    def start(self):
        pass

    def shutdown(self):
        pass

    def begin_frame(self):
        pass

    def end_frame(self):
        pass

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

    def mouse_position(self):
        return (0.0, 0.0)

    def mouse_delta(self):
        return self.mouse_delta_value

    def mouse_scroll(self):
        return (0.0, 0.0)

    def gamepad_devices(self):
        return self.devices

    def gamepad_button_down(self, device_id, button):
        return button in self.gamepad_buttons_down.get(device_id, set())

    def gamepad_button_pressed(self, device_id, button):
        return button in self.gamepad_buttons_pressed.get(device_id, set())

    def gamepad_button_released(self, device_id, button):
        return button in self.gamepad_buttons_released.get(device_id, set())

    def gamepad_axis(self, device_id, axis):
        return self.gamepad_axes.get(device_id, {}).get(axis, 0.0)

    def snapshot(self):
        return InputState()


def test_gamepad_device_identity_is_provider_neutral():
    device = FakeGamepadDevice()
    device.devices = (
        GamepadDeviceInfo(4, "Pad A"),
        GamepadDeviceInfo(9, "Pad B"),
    )
    service = Input(device=device)
    assert [item.device_id for item in service.gamepad_devices()] == [4, 9]


def test_gamepad_button_axis_queries():
    device = FakeGamepadDevice()
    device.devices = (GamepadDeviceInfo(4, "Pad A"),)
    device.gamepad_buttons_down[4] = {GamepadButton.SOUTH}
    device.gamepad_buttons_pressed[4] = {GamepadButton.SOUTH}
    device.gamepad_axes[4] = {GamepadAxis.LEFT_X: 0.75}
    service = Input(device=device)

    assert service.gamepad_button_down(4, GamepadButton.SOUTH)
    assert service.gamepad_button_pressed(4, GamepadButton.SOUTH)
    assert service.gamepad_axis(4, GamepadAxis.LEFT_X) == 0.75
