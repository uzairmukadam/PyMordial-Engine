"""Tests for the first-party Input Actions module."""

import engine
from pymordial_input_actions import (
    ActionBinding,
    ActionMap,
    ActionSet,
    ActionValueType,
    ControlScheme,
    InputActionsModule,
)


class _FakeInput:
    def __init__(self) -> None:
        self.down = set()
        self.pressed = set()
        self.released = set()
        self.mouse_delta_value = (0.0, 0.0)
        self.gamepad_buttons = set()
        self.gamepad_axes = {}
        self.gamepad_ids = []

    def key_down(self, key):
        return key in self.down

    def key_pressed(self, key):
        return key in self.pressed

    def key_released(self, key):
        return key in self.released

    def mouse_button_down(self, button):
        return False

    def mouse_button_pressed(self, button):
        return False

    def mouse_button_released(self, button):
        return False

    def mouse_delta(self):
        return self.mouse_delta_value

    def mouse_scroll(self):
        return (0.0, 0.0)

    def gamepad_devices(self):
        return []

    def gamepad_button_down(self, device_id, button):
        return (device_id, button) in self.gamepad_buttons

    def gamepad_button_pressed(self, device_id, button):
        return (device_id, button) in self.gamepad_buttons

    def gamepad_button_released(self, device_id, button):
        return False

    def gamepad_axis(self, device_id, axis):
        return self.gamepad_axes.get((device_id, axis), 0.0)


def _build_set() -> ActionSet:
    gameplay = ActionMap("gameplay")
    gameplay.bind(
        "move",
        ActionValueType.AXIS_2D,
        ActionBinding.key_composite(engine.Key.W, engine.Key.S, axis="y"),
        ActionBinding.key_composite(engine.Key.D, engine.Key.A, axis="x"),
    )
    gameplay.bind(
        "jump",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.SPACE),
    )
    gameplay.bind(
        "look",
        ActionValueType.AXIS_1D,
        ActionBinding.mouse_delta("x", scale=0.5),
    )
    return ActionSet([gameplay])


def test_action_set_samples_digital_and_axis_values():
    actions = _build_set()
    inp = _FakeInput()
    inp.down = {engine.Key.W, engine.Key.D, engine.Key.SPACE}
    inp.pressed = {engine.Key.SPACE}
    inp.mouse_delta_value = (1.0, 0.0)
    actions.update(inp, 1.0 / 60.0)

    x, y = actions.axis2d("move")
    assert x == 1.0 and y == 1.0
    assert actions.held("jump") is True
    assert actions.pressed("jump") is True
    assert actions.axis("look") == 0.5


def test_action_set_released_and_rebinding():
    actions = _build_set()
    inp = _FakeInput()
    inp.released = {engine.Key.SPACE}
    actions.update(inp, 1.0 / 60.0)
    assert actions.released("jump") is True

    actions.rebind("jump", ActionBinding.key_binding(engine.Key.E))
    inp.released = set()
    inp.down = {engine.Key.E}
    actions.update(inp, 1.0 / 60.0)
    assert actions.held("jump") is True


def test_lock_scheme_and_module_lifecycle():
    actions = _build_set()
    actions.lock_scheme(ControlScheme.GAMEPAD)
    inp = _FakeInput()
    inp.down = {engine.Key.SPACE}
    actions.update(inp, 1.0 / 60.0)
    # Keyboard binding is ignored while the gamepad scheme is locked in.
    assert actions.held("jump") is False
    actions.unlock_auto(ControlScheme.KEYBOARD_MOUSE)
    actions.update(inp, 1.0 / 60.0)
    assert actions.held("jump") is True


def test_input_actions_module_registers_and_samples():
    app = engine.Application(engine.AppConfig(name="input-actions-test", headless=True))
    app.start_input()
    actions = _build_set()
    app.add_module_instance(InputActionsModule(actions))
    app.start()
    try:
        assert app.has_module("pymordial.input_actions")
        app.step(frame_time=1.0 / 60.0)
    finally:
        app.shutdown()
