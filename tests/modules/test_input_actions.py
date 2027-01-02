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


def test_context_stack_exclusive_blocking_and_buffering():
    gameplay = ActionMap("gameplay")
    gameplay.bind(
        "jump", ActionValueType.DIGITAL, ActionBinding.key_binding(engine.Key.SPACE)
    )
    gameplay.bind(
        "move", ActionValueType.AXIS_1D, ActionBinding.key_composite(engine.Key.D, engine.Key.A)
    )
    menu = ActionMap("menu", exclusive=True)
    menu.bind(
        "ui_accept", ActionValueType.DIGITAL, ActionBinding.key_binding(engine.Key.RETURN)
    )
    actions = ActionSet([gameplay, menu])
    inp = _FakeInput()
    inp.down = {engine.Key.SPACE}
    inp.pressed = {engine.Key.SPACE}
    actions.update(inp, 1.0 / 60.0)
    assert actions.held("jump") is True
    assert actions.buffered("jump") is True

    # Pushing the exclusive menu context blocks gameplay actions.
    actions.push_context("menu")
    inp.down = set()
    inp.pressed = set()
    actions.update(inp, 1.0 / 60.0)
    assert actions.held("jump") is False
    inp.down = {engine.Key.RETURN}
    inp.pressed = {engine.Key.RETURN}
    actions.update(inp, 1.0 / 60.0)
    assert actions.pressed("ui_accept") is True

    actions.pop_context()
    assert actions.active_contexts() == ("gameplay",)
    inp.down = {engine.Key.SPACE}
    inp.pressed = set()
    actions.update(inp, 1.0 / 60.0)
    assert actions.held("jump") is True


def test_input_actions_serialization_rebind_capture_and_conflicts():
    actions = _build_set()
    inp = _FakeInput()
    inp.pressed = {engine.Key.P}
    captured = actions.capture_binding(inp)
    assert captured is not None and captured.key is engine.Key.P

    actions.rebind("jump", captured)
    assert actions.find_conflicts(captured, exclude_action="jump") == ()
    actions.maps["gameplay"].bind(
        "alt_jump", ActionValueType.DIGITAL, ActionBinding.key_binding(engine.Key.P)
    )
    assert actions.find_conflicts(captured, exclude_action="jump") == ("alt_jump",)

    encoded = actions.to_json()
    restored = ActionSet.from_json(encoded)
    assert restored.maps["gameplay"].actions["jump"][1][0].key is engine.Key.P
    assert restored.active_contexts() == ("gameplay",)


def test_template_rebinding_helpers_and_persistence(tmp_path):
    from game_template.controls import (
        REBIND_TARGETS,
        apply_rebind,
        build_action_set,
        target_key,
        target_label,
    )

    actions = build_action_set()
    sprint = next(t for t in REBIND_TARGETS if t.label == "Sprint")
    assert target_key(actions, sprint) is engine.Key.LSHIFT
    assert apply_rebind(actions, sprint, engine.Key.RCTRL) is True
    assert target_key(actions, sprint) is engine.Key.RCTRL
    assert "Rctrl" in target_label(actions, sprint)

    path = tmp_path / "bindings.json"
    assert actions.save_bindings(path) is True
    restored = build_action_set()
    assert restored.load_bindings(path) is True
    assert target_key(restored, sprint) is engine.Key.RCTRL
    # Other bindings and gamepad alternatives survive the round-trip.
    sprint_bindings = restored.maps["gameplay"].actions["sprint"][1]
    assert len(sprint_bindings) == 2
    assert sprint_bindings[1].gamepad_button_id is engine.GamepadButton.LEFT_BUMPER


def test_menu_input_blocker_does_not_clear_actions():
    from types import SimpleNamespace

    # A menu registering an input blocker must not make the input module treat
    # the frame as a debug-menu block and clear sampled actions.
    app = SimpleNamespace(input_blocked=True, debug_menu=None)
    assert InputActionsModule._debug_menu_open(app) is False
    debug_app = SimpleNamespace(
        input_blocked=False,
        debug_menu=SimpleNamespace(blocks_game_input=True),
    )
    assert InputActionsModule._debug_menu_open(debug_app) is True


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
