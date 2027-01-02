"""Default input action maps for the game template."""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import engine
from pymordial_input_actions import (
    ActionBinding,
    ActionMap,
    ActionSet,
    ActionValueType,
    ControlScheme,
)

BINDINGS_PATH = Path.home() / ".pymordial" / "game_template_bindings.json"


def load_bindings(actions: ActionSet) -> bool:
    """Load user rebindings if a saved profile exists."""
    return actions.load_bindings(BINDINGS_PATH)


def save_bindings(actions: ActionSet) -> bool:
    """Persist current bindings to the user profile."""
    return actions.save_bindings(BINDINGS_PATH)


@dataclass(frozen=True, slots=True)
class RebindTarget:
    """One keyboard key field of an action that can be rebound in Options."""

    context: str
    action: str
    label: str
    binding_index: int
    field: str  # "key" | "positive_key" | "negative_key"


REBIND_TARGETS: tuple[RebindTarget, ...] = (
    RebindTarget("gameplay", "move", "Move Forward", 0, "positive_key"),
    RebindTarget("gameplay", "move", "Move Back", 0, "negative_key"),
    RebindTarget("gameplay", "move", "Move Right", 1, "positive_key"),
    RebindTarget("gameplay", "move", "Move Left", 1, "negative_key"),
    RebindTarget("gameplay", "sprint", "Sprint", 0, "key"),
    RebindTarget("gameplay", "jump", "Jump", 0, "key"),
    RebindTarget("gameplay", "crouch", "Crouch", 0, "key"),
    RebindTarget("gameplay", "roll", "Roll", 0, "key"),
)


def _format_key(key) -> str:
    if key is None:
        return "Unbound"
    name = str(getattr(key, "name", key))
    if len(name) == 1:
        return name.upper()
    return name.replace("KEY_", "").replace("_", " ").title()


def target_key(actions: ActionSet, target: RebindTarget):
    entry = actions.maps[target.context].actions.get(target.action)
    if entry is None:
        return None
    bindings = entry[1]
    if target.binding_index >= len(bindings):
        return None
    return getattr(bindings[target.binding_index], target.field, None)


def target_label(actions: ActionSet, target: RebindTarget) -> str:
    return _format_key(target_key(actions, target))


def apply_rebind(actions: ActionSet, target: RebindTarget, key) -> bool:
    entry = actions.maps[target.context].actions.get(target.action)
    if entry is None:
        return False
    value_type, bindings = entry
    if target.binding_index >= len(bindings):
        return False
    bindings_list = list(bindings)
    bindings_list[target.binding_index] = replace(
        bindings_list[target.binding_index], **{target.field: key}
    )
    actions.rebind_in(target.context, target.action, *bindings_list)
    return True


def capture_keyboard_binding(input_service, actions: ActionSet) -> ActionBinding | None:
    return actions.capture_binding(input_service, ControlScheme.KEYBOARD_MOUSE)


def build_action_set() -> ActionSet:
    """Create the template's gameplay and menu action maps."""
    gameplay = ActionMap("gameplay")
    gameplay.bind(
        "move",
        ActionValueType.AXIS_2D,
        ActionBinding.key_composite(engine.Key.W, engine.Key.S, axis="y"),
        ActionBinding.key_composite(engine.Key.D, engine.Key.A, axis="x"),
        ActionBinding.gamepad_axis(engine.GamepadAxis.LEFT_X, deadzone=0.15),
        ActionBinding.gamepad_axis(engine.GamepadAxis.LEFT_Y, deadzone=0.15),
    )
    gameplay.bind(
        "look",
        ActionValueType.AXIS_2D,
        ActionBinding.mouse_delta("delta", scale=0.003),
        ActionBinding.gamepad_axis(
            engine.GamepadAxis.RIGHT_X, scale=0.06, deadzone=0.15
        ),
        ActionBinding.gamepad_axis(
            engine.GamepadAxis.RIGHT_Y, scale=0.06, deadzone=0.15
        ),
    )
    gameplay.bind(
        "up_down",
        ActionValueType.AXIS_1D,
        ActionBinding.key_composite(engine.Key.SPACE, engine.Key.LCTRL),
        ActionBinding.gamepad_axis(engine.GamepadAxis.RIGHT_TRIGGER),
        ActionBinding.gamepad_axis(engine.GamepadAxis.LEFT_TRIGGER, scale=-1.0),
    )
    gameplay.bind(
        "sprint",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.LSHIFT),
        ActionBinding.gamepad_button(engine.GamepadButton.LEFT_BUMPER),
    )
    gameplay.bind(
        "jump",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.SPACE),
        ActionBinding.gamepad_button(engine.GamepadButton.SOUTH),
    )
    gameplay.bind(
        "crouch",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.C),
        ActionBinding.key_binding(engine.Key.LCTRL),
        ActionBinding.gamepad_button(engine.GamepadButton.EAST),
    )
    gameplay.bind(
        "roll",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.LALT),
        ActionBinding.gamepad_button(engine.GamepadButton.WEST),
    )

    menu = ActionMap("menu", exclusive=True)
    menu.bind(
        "ui_up",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.UP),
        ActionBinding.key_binding(engine.Key.W),
        ActionBinding.gamepad_button(engine.GamepadButton.DPAD_UP),
    )
    menu.bind(
        "ui_down",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.DOWN),
        ActionBinding.key_binding(engine.Key.S),
        ActionBinding.gamepad_button(engine.GamepadButton.DPAD_DOWN),
    )
    menu.bind(
        "ui_left",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.LEFT),
        ActionBinding.key_binding(engine.Key.A),
        ActionBinding.gamepad_button(engine.GamepadButton.DPAD_LEFT),
    )
    menu.bind(
        "ui_right",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.RIGHT),
        ActionBinding.key_binding(engine.Key.D),
        ActionBinding.gamepad_button(engine.GamepadButton.DPAD_RIGHT),
    )
    menu.bind(
        "ui_accept",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.RETURN),
        ActionBinding.key_binding(engine.Key.SPACE),
        ActionBinding.gamepad_button(engine.GamepadButton.SOUTH),
    )
    menu.bind(
        "ui_cancel",
        ActionValueType.DIGITAL,
        ActionBinding.key_binding(engine.Key.ESCAPE),
        ActionBinding.key_binding(engine.Key.BACKSPACE),
        ActionBinding.gamepad_button(engine.GamepadButton.EAST),
    )

    return ActionSet([gameplay, menu])


__all__ = [
    "BINDINGS_PATH",
    "RebindTarget",
    "REBIND_TARGETS",
    "build_action_set",
    "load_bindings",
    "save_bindings",
    "target_label",
    "apply_rebind",
    "capture_keyboard_binding",
]
