"""Data-driven input configuration loader for PyMordial Engine.

This module converts a serializable project input configuration (JSON-compatible
``dict``) into the *existing* I1/I2 runtime objects: ``ActionContextStack`` →
``ActionContext`` → ``ActionMap`` → ``Action`` → ``Binding`` → ``Processor``.

It contains **no** input-evaluation logic. It only instantiates and configures
the established semantic-action types, so there is exactly one evaluation path.

Configuration shape (JSON)::

    {
      "device_policy": {"keyboard_mouse": true, "gamepad": true},
      "contexts": [
        {
          "name": "camera",
          "priority": 0,
          "enabled": true,
          "actions": [
            {
              "name": "move",
              "type": "axis_2d",
              "normalize": true,
              "bindings": [
                {"kind": "digital",
                 "x_positive": "keyboard.d", "x_negative": "keyboard.a",
                 "y_positive": "keyboard.w", "y_negative": "keyboard.s"},
                {"kind": "stick",
                 "x_axis": "gamepad.left_stick_x",
                 "y_axis": "gamepad.left_stick_y",
                 "invert_y": false, "deadzone": 0.15}
              ]
            }
          ]
        }
      ]
    }

Developer-facing ``invert_y`` semantics are intuitive: ``false`` = normal look
(mouse/stick up → look up), ``true`` = deliberately inverted. The raw
screen-space / SDL Y correction is applied internally by the loader and never
leaks into the configuration.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from engine.input.action_map import (
    ActionContext,
    ActionContextStack,
    ActionMap,
    ActionType,
    Axis1DBinding,
    Axis2DBinding,
    ButtonBinding,
    DeviceClass,
    DevicePolicy,
    parse_control,
)
from engine.input.processors import Clamp, DeadZone, Invert, Processor, Scale, Sensitivity


class InputConfigError(ValueError):
    """Raised when an input configuration is malformed or invalid."""


_ACTION_TYPES: dict[str, ActionType] = {
    "button": ActionType.BUTTON,
    "axis_1d": ActionType.AXIS_1D,
    "axis_2d": ActionType.AXIS_2D,
}

_PROCESSOR_TYPES = ("scale", "invert", "deadzone", "sensitivity", "clamp")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_input_config(data: dict[str, Any]) -> ActionContextStack:
    """Build an :class:`ActionContextStack` from a configuration dict."""
    if not isinstance(data, dict):
        raise InputConfigError("Input configuration must be a JSON object.")

    policy = _parse_device_policy(data.get("device_policy"))

    contexts_data = data.get("contexts")
    if not isinstance(contexts_data, list) or not contexts_data:
        raise InputConfigError("Input configuration requires a non-empty 'contexts' list.")

    stack = ActionContextStack()
    seen_contexts: set[str] = set()
    for index, ctx_data in enumerate(contexts_data):
        context = _parse_context(ctx_data, policy, index)
        if context.name in seen_contexts:
            raise InputConfigError(f"Duplicate context name {context.name!r}.")
        seen_contexts.add(context.name)
        stack.add(context)
    return stack


def load_input_config_file(path: str | Path) -> ActionContextStack:
    """Load an :class:`ActionContextStack` from a JSON file."""
    file_path = Path(path)
    try:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise InputConfigError(f"Input configuration file not found: {file_path}") from exc
    except json.JSONDecodeError as exc:
        raise InputConfigError(f"Invalid JSON in input configuration {file_path}: {exc}") from exc
    return load_input_config(raw)


# ---------------------------------------------------------------------------
# Device policy
# ---------------------------------------------------------------------------


def _parse_device_policy(data: Any) -> DevicePolicy:
    if data is None:
        return DevicePolicy()
    if not isinstance(data, dict):
        raise InputConfigError("'device_policy' must be an object.")
    policy = DevicePolicy()
    for key, value in data.items():
        if key not in ("keyboard_mouse", "gamepad"):
            raise InputConfigError(f"Unknown device policy key {key!r}.")
        if not isinstance(value, bool):
            raise InputConfigError(f"Device policy {key!r} must be a boolean, got {value!r}.")
        policy.set_enabled(
            DeviceClass.GAMEPAD if key == "gamepad" else DeviceClass.KEYBOARD_MOUSE,
            value,
        )
    return policy


# ---------------------------------------------------------------------------
# Contexts / actions / bindings
# ---------------------------------------------------------------------------


def _parse_context(data: Any, policy: DevicePolicy, index: int) -> ActionContext:
    where = f"contexts[{index}]"
    if not isinstance(data, dict):
        raise InputConfigError(f"{where} must be an object.")

    name = data.get("name")
    if not isinstance(name, str) or not name:
        raise InputConfigError(f"{where} requires a non-empty string 'name'.")

    priority = data.get("priority", 0)
    if not isinstance(priority, int) or isinstance(priority, bool):
        raise InputConfigError(f"{where} ({name!r}) 'priority' must be an integer.")

    enabled = data.get("enabled", True)
    if not isinstance(enabled, bool):
        raise InputConfigError(f"{where} ({name!r}) 'enabled' must be a boolean.")

    actions_data = data.get("actions")
    if not isinstance(actions_data, list) or not actions_data:
        raise InputConfigError(f"{where} ({name!r}) requires a non-empty 'actions' list.")

    amap = ActionMap(policy)
    seen_actions: set[str] = set()
    for a_index, action_data in enumerate(actions_data):
        action_name = _parse_action(action_data, amap, f"{where} ({name!r}) actions[{a_index}]")
        if action_name in seen_actions:
            raise InputConfigError(f"{where} ({name!r}) duplicate action {action_name!r}.")
        seen_actions.add(action_name)

    return ActionContext(name, priority=priority, enabled=enabled, action_map=amap)


def _parse_action(data: Any, amap: ActionMap, where: str) -> str:
    if not isinstance(data, dict):
        raise InputConfigError(f"{where} must be an object.")

    name = data.get("name")
    if not isinstance(name, str) or not name:
        raise InputConfigError(f"{where} requires a non-empty string 'name'.")

    type_str = data.get("type")
    if not isinstance(type_str, str) or type_str.lower() not in _ACTION_TYPES:
        raise InputConfigError(
            f"{where} ({name!r}) has unknown action type {type_str!r}; "
            f"expected one of {sorted(_ACTION_TYPES)}."
        )
    action_type = _ACTION_TYPES[type_str.lower()]

    normalize = data.get("normalize", False)
    if not isinstance(normalize, bool):
        raise InputConfigError(f"{where} ({name!r}) 'normalize' must be a boolean.")
    consume = data.get("consume", False)
    if not isinstance(consume, bool):
        raise InputConfigError(f"{where} ({name!r}) 'consume' must be a boolean.")

    action = amap.define(name, action_type, normalize=normalize, consume=consume)

    bindings_data = data.get("bindings", [])
    if not isinstance(bindings_data, list):
        raise InputConfigError(f"{where} ({name!r}) 'bindings' must be a list.")
    for b_index, binding_data in enumerate(bindings_data):
        binding = _parse_binding(binding_data, action_type, f"{where} ({name!r}) bindings[{b_index}]")
        action.add_binding(binding)
    return name


def _parse_binding(data: Any, action_type: ActionType, where: str):
    if not isinstance(data, dict):
        raise InputConfigError(f"{where} must be an object.")

    kind = data.get("kind")
    if not isinstance(kind, str):
        raise InputConfigError(f"{where} requires a string 'kind'.")

    if action_type is ActionType.BUTTON:
        if kind != "button":
            raise InputConfigError(f"{where}: BUTTON actions require kind 'button', got {kind!r}.")
        control = _control(data.get("control"), where)
        binding = ButtonBinding(control)
        _apply_processors(binding, data.get("processors"), where)
        return binding

    if action_type is ActionType.AXIS_1D:
        if kind == "digital":
            binding = Axis1DBinding.digital(
                _control(data.get("positive"), where),
                _control(data.get("negative"), where) if data.get("negative") is not None else None,
            )
        elif kind == "axis":
            binding = Axis1DBinding.axis(
                _control(data.get("control"), where),
                invert=_bool(data.get("invert", False), where, "invert"),
                deadzone=_float(data.get("deadzone", 0.15), where, "deadzone"),
            )
        else:
            raise InputConfigError(f"{where}: AXIS_1D actions require kind 'digital' or 'axis', got {kind!r}.")
        _apply_processors(binding, data.get("processors"), where)
        return binding

    # AXIS_2D
    if kind == "digital":
        binding = Axis2DBinding.digital(
            _control(data.get("x_positive"), where),
            _control(data.get("x_negative"), where),
            _control(data.get("y_positive"), where),
            _control(data.get("y_negative"), where),
            invert_y=_bool(data.get("invert_y", False), where, "invert_y"),
        )
    elif kind == "stick":
        # Developer-facing invert_y: false = normal look. Raw SDL stick Y is
        # down-positive, so the internal binding inverts unless the developer
        # asked for inverted look.
        binding = Axis2DBinding.stick(
            _control(data.get("x_axis"), where),
            _control(data.get("y_axis"), where),
            invert_y=not _bool(data.get("invert_y", False), where, "invert_y"),
            deadzone=_float(data.get("deadzone", 0.15), where, "deadzone"),
        )
    elif kind == "mouse_delta":
        # Developer-facing invert_y: false = normal look. Raw screen-space Y is
        # down-positive, so the internal binding inverts unless inverted look
        # was requested.
        binding = Axis2DBinding.mouse_delta(
            invert_y=not _bool(data.get("invert_y", False), where, "invert_y"),
        )
    else:
        raise InputConfigError(
            f"{where}: AXIS_2D actions require kind 'digital', 'stick' or 'mouse_delta', got {kind!r}."
        )
    _apply_processors(binding, data.get("processors"), where)
    return binding


# ---------------------------------------------------------------------------
# Processors
# ---------------------------------------------------------------------------


def _apply_processors(binding, processors_data: Any, where: str) -> None:
    if processors_data is None:
        return
    if not isinstance(processors_data, list):
        raise InputConfigError(f"{where} 'processors' must be a list.")
    for p_index, proc_data in enumerate(processors_data):
        binding.add_processor(_parse_processor(proc_data, f"{where} processors[{p_index}]"))


def _parse_processor(data: Any, where: str) -> Processor:
    if not isinstance(data, dict):
        raise InputConfigError(f"{where} must be an object.")
    type_str = data.get("type")
    if not isinstance(type_str, str) or type_str.lower() not in _PROCESSOR_TYPES:
        raise InputConfigError(
            f"{where} has unsupported processor type {type_str!r}; expected one of {list(_PROCESSOR_TYPES)}."
        )
    kind = type_str.lower()
    try:
        if kind == "scale":
            return Scale(
                _float(data.get("scale_x"), where, "scale_x"),
                _float(data["scale_y"], where, "scale_y") if "scale_y" in data else None,
            )
        if kind == "invert":
            return Invert(
                invert_x=_bool(data.get("invert_x", True), where, "invert_x"),
                invert_y=_bool(data.get("invert_y", True), where, "invert_y"),
            )
        if kind == "deadzone":
            return DeadZone(
                _float(data.get("deadzone"), where, "deadzone"),
                radial=_bool(data.get("radial", True), where, "radial"),
            )
        if kind == "sensitivity":
            return Sensitivity(_float(data.get("sensitivity"), where, "sensitivity"))
        # clamp
        return Clamp(
            _float(data.get("min_value", -1.0), where, "min_value"),
            _float(data.get("max_value", 1.0), where, "max_value"),
        )
    except InputConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise InputConfigError(f"{where} ({kind}) has invalid arguments: {exc}") from exc


# ---------------------------------------------------------------------------
# Primitive coercion
# ---------------------------------------------------------------------------


def _control(value: Any, where: str):
    if not isinstance(value, str):
        raise InputConfigError(f"{where} requires a control identifier string, got {value!r}.")
    try:
        return parse_control(value)
    except ValueError as exc:
        raise InputConfigError(f"{where}: {exc}") from exc


def _bool(value: Any, where: str, field: str) -> bool:
    if not isinstance(value, bool):
        raise InputConfigError(f"{where} '{field}' must be a boolean, got {value!r}.")
    return value


def _float(value: Any, where: str, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InputConfigError(f"{where} '{field}' must be a number, got {value!r}.")
    return float(value)


__all__ = ["InputConfigError", "load_input_config", "load_input_config_file"]
