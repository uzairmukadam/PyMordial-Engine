from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable

from engine import (
    GamepadAxis,
    GamepadButton,
    Key,
    MouseButton,
    Module,
    build_manifest,
)


class ControlScheme(str, Enum):
    KEYBOARD_MOUSE = "keyboard_mouse"
    GAMEPAD = "gamepad"


class SchemeMode(str, Enum):
    AUTO = "auto"
    LOCKED = "locked"


class ActionValueType(str, Enum):
    DIGITAL = "digital"
    AXIS_1D = "axis_1d"
    AXIS_2D = "axis_2d"


class ActionType(str, Enum):
    """Compatibility alias for typed action declarations."""

    DIGITAL = "digital"
    AXIS_1D = "axis_1d"
    AXIS_2D = "axis_2d"


@dataclass(frozen=True, slots=True)
class ActionBinding:
    scheme: ControlScheme
    key: Key | None = None
    mouse_button: MouseButton | None = None
    mouse_axis: str | None = None
    gamepad_button_id: GamepadButton | None = None
    gamepad_axis_id: GamepadAxis | None = None
    gamepad_device_id: int | None = None
    positive_key: Key | None = None
    negative_key: Key | None = None
    positive_gamepad_axis: GamepadAxis | None = None
    negative_gamepad_axis: GamepadAxis | None = None
    scale: float = 1.0
    deadzone: float = 0.12
    axis: str | None = None

    @classmethod
    def key_binding(cls, key: Key) -> "ActionBinding":
        return cls(ControlScheme.KEYBOARD_MOUSE, key=key)

    @classmethod
    def mouse_button_binding(cls, button: MouseButton) -> "ActionBinding":
        return cls(ControlScheme.KEYBOARD_MOUSE, mouse_button=button)

    @classmethod
    def mouse_delta(cls, axis: str, scale: float = 1.0) -> "ActionBinding":
        return cls(ControlScheme.KEYBOARD_MOUSE, mouse_axis=axis, scale=scale)

    @classmethod
    def gamepad_button(
        cls, button: GamepadButton, device_id: int | None = None
    ) -> "ActionBinding":
        return cls(
            ControlScheme.GAMEPAD,
            gamepad_button_id=button,
            gamepad_device_id=device_id,
        )

    @classmethod
    def gamepad_axis(
        cls,
        axis: GamepadAxis,
        scale: float = 1.0,
        deadzone: float = 0.12,
        device_id: int | None = None,
    ) -> "ActionBinding":
        return cls(
            ControlScheme.GAMEPAD,
            gamepad_axis_id=axis,
            gamepad_device_id=device_id,
            scale=scale,
            deadzone=deadzone,
        )

    @classmethod
    def key_composite(
        cls, positive: Key, negative: Key, *, axis: str = "x"
    ) -> "ActionBinding":
        return cls(
            ControlScheme.KEYBOARD_MOUSE,
            positive_key=positive,
            negative_key=negative,
            axis=axis,
        )


@dataclass(slots=True)
class ActionMap:
    name: str
    actions: dict[str, tuple[ActionValueType, tuple[ActionBinding, ...]]] = field(default_factory=dict)
    enabled: bool = True

    def bind(self, name: str, value_type: ActionValueType, *bindings: ActionBinding) -> None:
        self.actions[name] = (value_type, tuple(bindings))

    def rebind(self, name: str, *bindings: ActionBinding) -> None:
        if name not in self.actions:
            raise KeyError(f"Unknown action '{name}'")
        value_type, _ = self.actions[name]
        self.actions[name] = (value_type, tuple(bindings))


@dataclass(frozen=True, slots=True)
class DigitalState:
    pressed: bool
    held: bool
    released: bool


class ActionSet:
    """Semantic action state sampled from Core Input."""

    def __init__(
        self,
        maps: Iterable[ActionMap] | None = None,
        *,
        initial_scheme: ControlScheme = ControlScheme.KEYBOARD_MOUSE,
    ) -> None:
        self.maps: dict[str, ActionMap] = {}
        for action_map in maps or ():
            self.maps[action_map.name] = action_map
        self.active_map_name: str | None = next(iter(self.maps), None)
        self.active_scheme = initial_scheme
        self.scheme_mode = SchemeMode.AUTO
        self.active_gamepad_id: int | None = None
        self.analog_switch_threshold = 0.35
        self.mouse_switch_threshold = 3.0
        self.switch_cooldown = 0.25
        self._cooldown = 0.0
        self._digital: dict[str, DigitalState] = {}
        self._axis_1d: dict[str, float] = {}
        self._axis_2d: dict[str, tuple[float, float]] = {}

    def enable_map(self, name: str) -> None:
        self.maps[name].enabled = True

    def disable_map(self, name: str) -> None:
        self.maps[name].enabled = False

    def set_active_map(self, name: str) -> None:
        if name not in self.maps:
            raise KeyError(f"Unknown action map '{name}'")
        self.active_map_name = name

    def lock_scheme(self, scheme: ControlScheme) -> None:
        self.scheme_mode = SchemeMode.LOCKED
        self.active_scheme = scheme

    def unlock_auto(self, scheme: ControlScheme | None = None) -> None:
        self.scheme_mode = SchemeMode.AUTO
        if scheme is not None:
            self.active_scheme = scheme

    def rebind(self, action_name: str, *bindings: ActionBinding) -> None:
        if self.active_map_name is None:
            raise KeyError("No active action map")
        action_map = self.maps[self.active_map_name]
        action_map.rebind(action_name, *bindings)

    @property
    def active_control_scheme(self) -> ControlScheme:
        return self.active_scheme

    @property
    def binding_information(self) -> dict[str, tuple[ActionBinding, ...]]:
        if self.active_map_name is None:
            return {}
        action_map = self.maps[self.active_map_name]
        if not action_map.enabled:
            return {}
        return {
            name: bindings
            for name, (_, bindings) in action_map.actions.items()
        }

    def _gamepad_for_binding(self, input_service, binding: ActionBinding) -> int | None:
        if binding.gamepad_device_id is not None:
            return binding.gamepad_device_id
        if self.active_gamepad_id is not None:
            return self.active_gamepad_id
        devices = input_service.gamepad_devices()
        return devices[0].device_id if devices else None

    def update(self, input_service, dt: float = 0.0) -> None:
        self._cooldown = max(0.0, self._cooldown - max(0.0, dt))
        if self.active_gamepad_id is not None:
            connected_ids = {d.device_id for d in input_service.gamepad_devices()}
            if self.active_gamepad_id not in connected_ids:
                self.active_gamepad_id = None
        if self.scheme_mode is SchemeMode.AUTO:
            self._auto_switch(input_service)

        if self.active_map_name is None:
            self._digital.clear()
            self._axis_1d.clear()
            self._axis_2d.clear()
            return
        action_map = self.maps[self.active_map_name]
        if not action_map.enabled:
            self._digital.clear()
            self._axis_1d.clear()
            self._axis_2d.clear()
            return

        for name, (value_type, bindings) in action_map.actions.items():
            relevant = tuple(b for b in bindings if b.scheme is self.active_scheme)
            if value_type is ActionValueType.DIGITAL:
                pressed = any(self._digital_binding_pressed(input_service, b) for b in relevant)
                held = any(self._digital_binding_held(input_service, b) for b in relevant)
                released = any(self._digital_binding_released(input_service, b) for b in relevant)
                self._digital[name] = DigitalState(pressed, held, released)
            elif value_type is ActionValueType.AXIS_1D:
                value = 0.0
                for binding in relevant:
                    value += self._axis_1d_binding(input_service, binding)
                self._axis_1d[name] = max(-1.0, min(1.0, value))
            elif value_type is ActionValueType.AXIS_2D:
                x = 0.0
                y = 0.0
                for binding in relevant:
                    bx, by = self._axis_2d_binding(input_service, binding)
                    x += bx
                    y += by
                self._axis_2d[name] = (x, y)

    def _keyboard_activity(self, input_service) -> bool:
        for key in Key:
            if key is not Key.UNKNOWN and input_service.key_pressed(key):
                return True
        dx, dy = input_service.mouse_delta()
        if (dx * dx + dy * dy) ** 0.5 >= self.mouse_switch_threshold:
            return True
        for button in MouseButton:
            if button is not MouseButton.UNKNOWN and input_service.mouse_button_pressed(button):
                return True
        return False

    def _gamepad_activity(self, input_service) -> tuple[int | None, bool]:
        strongest: int | None = None
        strongest_magnitude = 0.0
        for device in input_service.gamepad_devices():
            device_id = device.device_id
            active = False
            for button in GamepadButton:
                if input_service.gamepad_button_pressed(device_id, button):
                    active = True
                    break
            for axis in GamepadAxis:
                magnitude = abs(input_service.gamepad_axis(device_id, axis))
                strongest_magnitude = max(strongest_magnitude, magnitude)
                if magnitude >= self.analog_switch_threshold:
                    active = True
            if active:
                return device_id, True
        return (strongest if strongest_magnitude > 0.0 else None), False

    def _auto_switch(self, input_service) -> None:
        if self._cooldown > 0.0:
            return
        keyboard = self._keyboard_activity(input_service)
        gamepad_id, gamepad = self._gamepad_activity(input_service)
        if keyboard and not gamepad:
            if self.active_scheme is not ControlScheme.KEYBOARD_MOUSE:
                self.active_scheme = ControlScheme.KEYBOARD_MOUSE
                self._cooldown = self.switch_cooldown
        elif gamepad and not keyboard:
            if self.active_scheme is not ControlScheme.GAMEPAD:
                self.active_scheme = ControlScheme.GAMEPAD
                self.active_gamepad_id = gamepad_id
                self._cooldown = self.switch_cooldown
        elif gamepad and gamepad_id is not None:
            self.active_gamepad_id = gamepad_id

    def _digital_binding_held(self, input_service, binding: ActionBinding) -> bool:
        if binding.key is not None:
            return input_service.key_down(binding.key)
        if binding.mouse_button is not None:
            return input_service.mouse_button_down(binding.mouse_button)
        if binding.gamepad_button_id is not None:
            device_id = self._gamepad_for_binding(input_service, binding)
            return device_id is not None and input_service.gamepad_button_down(
                device_id, binding.gamepad_button_id
            )
        if binding.positive_key is not None:
            return input_service.key_down(binding.positive_key) or (
                binding.negative_key is not None and input_service.key_down(binding.negative_key)
            )
        return False

    def _digital_binding_pressed(self, input_service, binding: ActionBinding) -> bool:
        if binding.key is not None:
            return input_service.key_pressed(binding.key)
        if binding.mouse_button is not None:
            return input_service.mouse_button_pressed(binding.mouse_button)
        if binding.gamepad_button_id is not None:
            device_id = self._gamepad_for_binding(input_service, binding)
            return device_id is not None and input_service.gamepad_button_pressed(
                device_id, binding.gamepad_button_id
            )
        return False

    def _digital_binding_released(self, input_service, binding: ActionBinding) -> bool:
        if binding.key is not None:
            return input_service.key_released(binding.key)
        if binding.mouse_button is not None:
            return input_service.mouse_button_released(binding.mouse_button)
        if binding.gamepad_button_id is not None:
            device_id = self._gamepad_for_binding(input_service, binding)
            return device_id is not None and input_service.gamepad_button_released(
                device_id, binding.gamepad_button_id
            )
        return False

    def _axis_1d_binding(self, input_service, binding: ActionBinding) -> float:
        if binding.gamepad_axis_id is not None:
            device_id = self._gamepad_for_binding(input_service, binding)
            if device_id is None:
                return 0.0
            value = input_service.gamepad_axis(device_id, binding.gamepad_axis_id)
            if abs(value) < binding.deadzone:
                return 0.0
            return value * binding.scale
        if binding.mouse_axis == "x":
            return input_service.mouse_delta()[0] * binding.scale
        if binding.mouse_axis == "y":
            return input_service.mouse_delta()[1] * binding.scale
        if binding.positive_key is not None or binding.negative_key is not None:
            positive = input_service.key_down(binding.positive_key) if binding.positive_key else False
            negative = input_service.key_down(binding.negative_key) if binding.negative_key else False
            return float(positive) - float(negative)
        return 0.0

    def _axis_2d_binding(self, input_service, binding: ActionBinding) -> tuple[float, float]:
        if binding.gamepad_axis_id is not None:
            device_id = self._gamepad_for_binding(input_service, binding)
            if device_id is None:
                return (0.0, 0.0)
            value = input_service.gamepad_axis(device_id, binding.gamepad_axis_id)
            if abs(value) < binding.deadzone:
                value = 0.0
            if binding.gamepad_axis_id in (
                GamepadAxis.LEFT_X,
                GamepadAxis.RIGHT_X,
            ):
                return (value * binding.scale, 0.0)
            if binding.gamepad_axis_id in (
                GamepadAxis.LEFT_Y,
                GamepadAxis.RIGHT_Y,
            ):
                return (0.0, value * binding.scale)
        if binding.mouse_axis == "delta":
            dx, dy = input_service.mouse_delta()
            return (dx * binding.scale, dy * binding.scale)
        if binding.mouse_axis == "x":
            return (input_service.mouse_delta()[0] * binding.scale, 0.0)
        if binding.mouse_axis == "y":
            return (0.0, input_service.mouse_delta()[1] * binding.scale)
        if binding.positive_key is not None or binding.negative_key is not None:
            positive = input_service.key_down(binding.positive_key) if binding.positive_key else False
            negative = input_service.key_down(binding.negative_key) if binding.negative_key else False
            value = float(positive) - float(negative)
            if binding.axis == "y":
                return (0.0, value)
            return (value, 0.0)
        return (0.0, 0.0)

    def clear(self) -> None:
        """Reset all sampled action state to neutral (e.g. while a menu is open)."""
        self._digital.clear()
        self._axis_1d.clear()
        self._axis_2d.clear()

    def pressed(self, name: str) -> bool:
        return self._digital.get(name, DigitalState(False, False, False)).pressed

    def held(self, name: str) -> bool:
        return self._digital.get(name, DigitalState(False, False, False)).held

    def released(self, name: str) -> bool:
        return self._digital.get(name, DigitalState(False, False, False)).released

    def axis(self, name: str) -> float:
        return self._axis_1d.get(name, 0.0)

    def axis2d(self, name: str) -> tuple[float, float]:
        return self._axis_2d.get(name, (0.0, 0.0))


class InputActionsModule(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.input_actions",
        entry="pymordial_input_actions.actions:InputActionsModule",
        description="Semantic gameplay actions and control schemes",
    )

    def __init__(self, action_set: ActionSet | None = None) -> None:
        self.actions = action_set if action_set is not None else ActionSet()

    def on_attach(self, app) -> None:
        if app.input is None:
            raise RuntimeError("InputActionsModule requires app.start_input()")
        self._input = app.input

    @staticmethod
    def _debug_menu_open(app) -> bool:
        debug = getattr(app, "debug_menu", None)
        if debug is not None:
            if hasattr(debug, "blocks_game_input"):
                if bool(getattr(debug, "blocks_game_input")):
                    return True
            elif bool(getattr(debug, "is_open", False)):
                return True
        if hasattr(app, "input_blocked"):
            try:
                if bool(app.input_blocked):
                    return True
            except Exception:
                pass
        return False

    def on_fixed_update(self, app, dt: float) -> None:
        if self._debug_menu_open(app):
            self.actions.clear()
            return
        self.actions.update(self._input, dt)

    def on_update(self, app, dt: float) -> None:
        if self._debug_menu_open(app):
            self.actions.clear()
            return
        self.actions.update(self._input, dt)
