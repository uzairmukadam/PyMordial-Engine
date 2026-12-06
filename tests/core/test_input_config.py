"""Focused tests for the I3 data-driven input configuration layer.

Covers config loading, validation, runtime rebinding, overrides, and reset.
No physical devices are required.
"""

from __future__ import annotations

import json

import pytest

from engine.input import (
    ActionType,
    BindingOverrides,
    DeviceClass,
    InputConfigError,
    InputActions,
    RebindError,
    load_input_config,
)
from engine.input.codes import Key


class FakeRawInput:
    """Minimal RawInputSource for evaluation checks."""

    def __init__(self) -> None:
        self._keys: set[int] = set()
        self._keys_pressed: set[int] = set()
        self._keys_released: set[int] = set()
        self._pad: set[int] = set()
        self._pad_pressed: set[int] = set()
        self._pad_released: set[int] = set()
        self._pad_axes: dict[int, float] = {}
        self.mouse_delta = (0, 0)
        self.is_mouse_grabbed = True

    def begin_frame(self) -> None:
        self._keys_pressed.clear()
        self._keys_released.clear()
        self._pad_pressed.clear()
        self._pad_released.clear()
        self.mouse_delta = (0, 0)

    def press_key(self, key: int) -> None:
        self._keys.add(key)
        self._keys_pressed.add(key)

    def release_key(self, key: int) -> None:
        self._keys.discard(key)
        self._keys_released.add(key)

    def is_key_down(self, key: int) -> bool:
        return key in self._keys

    def is_key_pressed(self, key: int) -> bool:
        return key in self._keys_pressed

    def is_key_released(self, key: int) -> bool:
        return key in self._keys_released

    def is_mouse_down(self, button: int) -> bool:
        return False

    def is_mouse_pressed(self, button: int) -> bool:
        return False

    def is_mouse_released(self, button: int) -> bool:
        return False

    def is_gamepad_down(self, button: int) -> bool:
        return button in self._pad

    def is_gamepad_pressed(self, button: int) -> bool:
        return button in self._pad_pressed

    def is_gamepad_released(self, button: int) -> bool:
        return button in self._pad_released

    def get_gamepad_axis(self, axis: int) -> float:
        return self._pad_axes.get(axis, 0.0)


def _base_config() -> dict:
    return {
        "device_policy": {"keyboard_mouse": True, "gamepad": True},
        "contexts": [
            {
                "name": "gameplay",
                "priority": 5,
                "enabled": True,
                "actions": [
                    {
                        "name": "jump",
                        "type": "button",
                        "bindings": [{"kind": "button", "control": "keyboard.space"}],
                    },
                    {
                        "name": "throttle",
                        "type": "axis_1d",
                        "bindings": [
                            {"kind": "digital", "positive": "keyboard.w", "negative": "keyboard.s"}
                        ],
                    },
                    {
                        "name": "move",
                        "type": "axis_2d",
                        "normalize": True,
                        "bindings": [
                            {
                                "kind": "digital",
                                "x_positive": "keyboard.d",
                                "x_negative": "keyboard.a",
                                "y_positive": "keyboard.w",
                                "y_negative": "keyboard.s",
                            }
                        ],
                    },
                ],
            }
        ],
    }


# ---------------------------------------------------------------------------
# A. Config loading
# ---------------------------------------------------------------------------


def test_load_button_axis1d_axis2d() -> None:
    stack = load_input_config(_base_config())
    ctx = stack.get("gameplay")
    assert ctx is not None
    assert ctx.priority == 5
    assert ctx.action_map.get("jump").action_type is ActionType.BUTTON
    assert ctx.action_map.get("throttle").action_type is ActionType.AXIS_1D
    assert ctx.action_map.get("move").action_type is ActionType.AXIS_2D
    assert ctx.action_map.get("move").normalize is True


def test_load_priority_and_contexts() -> None:
    cfg = _base_config()
    cfg["contexts"].append(
        {"name": "ui", "priority": 10, "actions": [
            {"name": "confirm", "type": "button", "bindings": [{"kind": "button", "control": "keyboard.enter"}]}
        ]}
    )
    stack = load_input_config(cfg)
    assert [c.name for c in stack] == ["ui", "gameplay"]


def test_load_processors() -> None:
    cfg = _base_config()
    cfg["contexts"][0]["actions"][2]["bindings"][0]["processors"] = [
        {"type": "sensitivity", "sensitivity": 0.5},
        {"type": "clamp", "min_value": -1.0, "max_value": 1.0},
    ]
    stack = load_input_config(cfg)
    binding = stack.get("gameplay").action_map.get("move").bindings[0]
    assert len(binding.processors) == 2


def test_load_device_policy() -> None:
    cfg = _base_config()
    cfg["device_policy"] = {"keyboard_mouse": True, "gamepad": False}
    stack = load_input_config(cfg)
    policy = stack.get("gameplay").action_map.policy
    assert policy.is_enabled(DeviceClass.KEYBOARD_MOUSE) is True
    assert policy.is_enabled(DeviceClass.GAMEPAD) is False


def test_loaded_config_evaluates() -> None:
    raw = FakeRawInput()
    actions = InputActions(raw)
    actions.contexts = load_input_config(_base_config())

    raw.begin_frame()
    raw.press_key(int(Key.SPACE))
    actions.update()
    assert actions.held("jump") is True


# ---------------------------------------------------------------------------
# B. Validation
# ---------------------------------------------------------------------------


def test_unknown_action_type_rejected() -> None:
    cfg = _base_config()
    cfg["contexts"][0]["actions"][0]["type"] = "trigger"
    with pytest.raises(InputConfigError, match="unknown action type"):
        load_input_config(cfg)


def test_malformed_control_rejected() -> None:
    cfg = _base_config()
    cfg["contexts"][0]["actions"][0]["bindings"][0]["control"] = "keyboard.not_a_key"
    with pytest.raises(InputConfigError, match="Unknown keyboard control"):
        load_input_config(cfg)


def test_unsupported_processor_rejected() -> None:
    cfg = _base_config()
    cfg["contexts"][0]["actions"][2]["bindings"][0]["processors"] = [{"type": "smooth"}]
    with pytest.raises(InputConfigError, match="unsupported processor"):
        load_input_config(cfg)


def test_invalid_processor_arguments_rejected() -> None:
    cfg = _base_config()
    cfg["contexts"][0]["actions"][2]["bindings"][0]["processors"] = [
        {"type": "sensitivity", "sensitivity": "fast"}
    ]
    with pytest.raises(InputConfigError, match="must be a number"):
        load_input_config(cfg)


def test_malformed_context_rejected() -> None:
    cfg = _base_config()
    cfg["contexts"][0]["priority"] = "high"
    with pytest.raises(InputConfigError, match="priority"):
        load_input_config(cfg)


def test_duplicate_action_rejected() -> None:
    cfg = _base_config()
    cfg["contexts"][0]["actions"].append(
        {"name": "jump", "type": "button", "bindings": [{"kind": "button", "control": "keyboard.f"}]}
    )
    with pytest.raises(InputConfigError, match="duplicate action"):
        load_input_config(cfg)


def test_invalid_device_policy_rejected() -> None:
    cfg = _base_config()
    cfg["device_policy"] = {"keyboard_mouse": "yes"}
    with pytest.raises(InputConfigError, match="must be a boolean"):
        load_input_config(cfg)


# ---------------------------------------------------------------------------
# C. Rebinding
# ---------------------------------------------------------------------------


def _actions_with_config() -> tuple[InputActions, FakeRawInput]:
    raw = FakeRawInput()
    actions = InputActions(raw)
    actions.contexts = load_input_config(_base_config())
    return actions, raw


def test_rebind_changes_effective_binding() -> None:
    actions, raw = _actions_with_config()
    overrides = BindingOverrides()

    overrides.rebind(actions, context="gameplay", action="jump", control="keyboard.f")

    raw.begin_frame()
    raw.press_key(int(Key.F))
    actions.update()
    assert actions.held("jump") is True

    # The old control no longer triggers the action.
    raw.begin_frame()
    raw.release_key(int(Key.F))
    raw.press_key(int(Key.SPACE))
    actions.update()
    assert actions.held("jump") is False


def test_rebind_preserves_project_default() -> None:
    actions, raw = _actions_with_config()
    overrides = BindingOverrides()
    overrides.rebind(actions, context="gameplay", action="jump", control="keyboard.f")

    # Reset restores the original Space binding.
    overrides.reset_binding(actions, context="gameplay", action="jump")
    raw.begin_frame()
    raw.press_key(int(Key.SPACE))
    actions.update()
    assert actions.held("jump") is True


def test_rebind_unknown_context_rejected() -> None:
    actions, _ = _actions_with_config()
    with pytest.raises(RebindError, match="Unknown context"):
        BindingOverrides().rebind(actions, context="nope", action="jump", control="keyboard.f")


def test_rebind_unknown_action_rejected() -> None:
    actions, _ = _actions_with_config()
    with pytest.raises(RebindError, match="Unknown action"):
        BindingOverrides().rebind(actions, context="gameplay", action="nope", control="keyboard.f")


def test_rebind_invalid_control_rejected() -> None:
    actions, _ = _actions_with_config()
    with pytest.raises(RebindError):
        BindingOverrides().rebind(actions, context="gameplay", action="jump", control="keyboard.nope")


# ---------------------------------------------------------------------------
# D. Overrides
# ---------------------------------------------------------------------------


def test_override_serialize_and_load() -> None:
    actions, raw = _actions_with_config()
    overrides = BindingOverrides()
    overrides.rebind(actions, context="gameplay", action="jump", control="keyboard.f")

    data = overrides.to_dict()
    assert data["overrides"][0]["control"] == "keyboard.f"

    # Fresh actions + fresh overrides, then load the serialized overrides.
    actions2, raw2 = _actions_with_config()
    overrides2 = BindingOverrides()
    applied = overrides2.load(actions2, json.loads(json.dumps(data)))
    assert applied == 1

    raw2.begin_frame()
    raw2.press_key(int(Key.F))
    actions2.update()
    assert actions2.held("jump") is True


def test_reset_action_restores_all_its_bindings() -> None:
    actions, raw = _actions_with_config()
    overrides = BindingOverrides()
    overrides.rebind(actions, context="gameplay", action="jump", control="keyboard.f")
    assert overrides.count() == 1

    reset = overrides.reset_action(actions, context="gameplay", action="jump")
    assert reset == 1
    assert overrides.count() == 0

    raw.begin_frame()
    raw.press_key(int(Key.SPACE))
    actions.update()
    assert actions.held("jump") is True


def test_reset_all_restores_everything() -> None:
    actions, raw = _actions_with_config()
    overrides = BindingOverrides()
    overrides.rebind(actions, context="gameplay", action="jump", control="keyboard.f")
    overrides.rebind(actions, context="gameplay", action="throttle", control="keyboard.up", slot="positive")
    assert overrides.count() == 2

    reset = overrides.reset_all(actions)
    assert reset == 2
    assert overrides.count() == 0

    raw.begin_frame()
    raw.press_key(int(Key.W))
    actions.update()
    assert actions.value("throttle") == pytest.approx(1.0)


def test_override_file_roundtrip(tmp_path) -> None:
    actions, _ = _actions_with_config()
    overrides = BindingOverrides()
    overrides.rebind(actions, context="gameplay", action="jump", control="keyboard.f")

    path = tmp_path / "overrides.json"
    overrides.save(path)

    actions2, raw2 = _actions_with_config()
    overrides2 = BindingOverrides()
    applied = overrides2.load_file(actions2, path)
    assert applied == 1

    raw2.begin_frame()
    raw2.press_key(int(Key.F))
    actions2.update()
    assert actions2.held("jump") is True
