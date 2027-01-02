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

    # ------------------------------------------------------------------ serialization
    def to_dict(self) -> dict:
        def _enum_name(value):
            return value.name if isinstance(value, Enum) else value

        return {
            "scheme": self.scheme.value,
            "key": _enum_name(self.key),
            "mouse_button": _enum_name(self.mouse_button),
            "mouse_axis": self.mouse_axis,
            "gamepad_button_id": _enum_name(self.gamepad_button_id),
            "gamepad_axis_id": _enum_name(self.gamepad_axis_id),
            "gamepad_device_id": self.gamepad_device_id,
            "positive_key": _enum_name(self.positive_key),
            "negative_key": _enum_name(self.negative_key),
            "positive_gamepad_axis": _enum_name(self.positive_gamepad_axis),
            "negative_gamepad_axis": _enum_name(self.negative_gamepad_axis),
            "scale": self.scale,
            "deadzone": self.deadzone,
            "axis": self.axis,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ActionBinding":
        def _key(value):
            return Key[str(value)] if value is not None else None

        def _mouse_button(value):
            return MouseButton[str(value)] if value is not None else None

        def _gamepad_button(value):
            return GamepadButton[str(value)] if value is not None else None

        def _gamepad_axis(value):
            return GamepadAxis[str(value)] if value is not None else None

        return cls(
            scheme=ControlScheme(str(data.get("scheme", "keyboard_mouse"))),
            key=_key(data.get("key")),
            mouse_button=_mouse_button(data.get("mouse_button")),
            mouse_axis=data.get("mouse_axis"),
            gamepad_button_id=_gamepad_button(data.get("gamepad_button_id")),
            gamepad_axis_id=_gamepad_axis(data.get("gamepad_axis_id")),
            gamepad_device_id=data.get("gamepad_device_id"),
            positive_key=_key(data.get("positive_key")),
            negative_key=_key(data.get("negative_key")),
            positive_gamepad_axis=_gamepad_axis(data.get("positive_gamepad_axis")),
            negative_gamepad_axis=_gamepad_axis(data.get("negative_gamepad_axis")),
            scale=float(data.get("scale", 1.0)),
            deadzone=float(data.get("deadzone", 0.12)),
            axis=data.get("axis"),
        )


@dataclass(slots=True)
class ActionMap:
    """Named context of action bindings."""

    name: str
    actions: dict[str, tuple[ActionValueType, tuple[ActionBinding, ...]]] = field(default_factory=dict)
    enabled: bool = True
    exclusive: bool = False

    def bind(self, name: str, value_type: ActionValueType, *bindings: ActionBinding) -> None:
        self.actions[name] = (value_type, tuple(bindings))

    def rebind(self, name: str, *bindings: ActionBinding) -> None:
        if name not in self.actions:
            raise KeyError(f"Unknown action '{name}'")
        value_type, _ = self.actions[name]
        self.actions[name] = (value_type, tuple(bindings))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "enabled": self.enabled,
            "exclusive": self.exclusive,
            "actions": {
                name: {
                    "type": value_type.value,
                    "bindings": [binding.to_dict() for binding in bindings],
                }
                for name, (value_type, bindings) in self.actions.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ActionMap":
        action_map = cls(
            name=str(data.get("name", "map")),
            enabled=bool(data.get("enabled", True)),
            exclusive=bool(data.get("exclusive", False)),
        )
        for name, entry in (data.get("actions") or {}).items():
            action_map.actions[str(name)] = (
                ActionValueType(str(entry.get("type", "digital"))),
                tuple(
                    ActionBinding.from_dict(binding)
                    for binding in (entry.get("bindings") or ())
                ),
            )
        return action_map


@dataclass(frozen=True, slots=True)
class DigitalState:
    pressed: bool
    held: bool
    released: bool
    held_seconds: float = 0.0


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
        first_map = next(iter(self.maps), None)
        self._context_stack: list[str] = [first_map] if first_map else []
        self.active_scheme = initial_scheme
        self.scheme_mode = SchemeMode.AUTO
        self.active_gamepad_id: int | None = None
        self.analog_switch_threshold = 0.35
        self.mouse_switch_threshold = 3.0
        self.switch_cooldown = 0.25
        self.buffer_window = 0.15
        self._cooldown = 0.0
        self._digital: dict[str, DigitalState] = {}
        self._axis_1d: dict[str, float] = {}
        self._axis_2d: dict[str, tuple[float, float]] = {}
        self._held_seconds: dict[str, float] = {}
        self._buffered: dict[str, float] = {}
        self._defaults: dict[tuple[str, str], tuple[ActionBinding, ...]] = {
            (action_map.name, action_name): bindings
            for action_map in self.maps.values()
            for action_name, (_, bindings) in action_map.actions.items()
        }

    @property
    def active_map_name(self) -> str | None:
        for name in reversed(self._context_stack):
            action_map = self.maps.get(name)
            if action_map is not None and action_map.enabled:
                return name
        return self._context_stack[-1] if self._context_stack else None

    @active_map_name.setter
    def active_map_name(self, name: str | None) -> None:
        if name is None:
            self._context_stack = []
            return
        if name not in self.maps:
            raise KeyError(f"Unknown action map '{name}'")
        self._context_stack = [name]

    def enable_map(self, name: str) -> None:
        self.maps[name].enabled = True

    def disable_map(self, name: str) -> None:
        self.maps[name].enabled = False

    def set_active_map(self, name: str) -> None:
        if name not in self.maps:
            raise KeyError(f"Unknown action map '{name}'")
        self._context_stack = [name]

    # ------------------------------------------------------------------ context stack
    def push_context(self, name: str) -> None:
        """Push a context/action map onto the stack (e.g. menu over gameplay)."""
        if name not in self.maps:
            raise KeyError(f"Unknown action map '{name}'")
        if name in self._context_stack:
            self._context_stack.remove(name)
        self._context_stack.append(name)
        self.clear()

    def pop_context(self, name: str | None = None) -> str | None:
        """Pop the top context, or a named one, returning the removed name."""
        if not self._context_stack:
            return None
        if name is None:
            removed = self._context_stack.pop()
        elif name in self._context_stack:
            self._context_stack.remove(name)
            removed = name
        else:
            return None
        self.clear()
        return removed

    def active_contexts(self) -> tuple[str, ...]:
        return tuple(self._context_stack)

    def set_context_stack(self, names: Iterable[str]) -> None:
        for name in names:
            if name not in self.maps:
                raise KeyError(f"Unknown action map '{name}'")
        self._context_stack = list(dict.fromkeys(str(name) for name in names))
        self.clear()

    def has_context(self, name: str) -> bool:
        return str(name) in self._context_stack

    def lock_scheme(self, scheme: ControlScheme) -> None:
        self.scheme_mode = SchemeMode.LOCKED
        self.active_scheme = scheme

    def unlock_auto(self, scheme: ControlScheme | None = None) -> None:
        self.scheme_mode = SchemeMode.AUTO
        if scheme is not None:
            self.active_scheme = scheme

    def rebind(
        self, action_name: str, *bindings: ActionBinding, context: str | None = None
    ) -> None:
        name = context if context is not None else self.active_map_name
        if name is None:
            raise KeyError("No active action map")
        self.maps[name].rebind(action_name, *bindings)

    def rebind_in(self, context: str, action_name: str, *bindings: ActionBinding) -> None:
        if context not in self.maps:
            raise KeyError(f"Unknown action map '{context}'")
        self.maps[context].rebind(action_name, *bindings)

    def reset_rebindings(self) -> None:
        for action_map in self.maps.values():
            for name, (value_type, bindings) in list(action_map.actions.items()):
                defaults = self._defaults.get((action_map.name, name))
                if defaults is not None:
                    action_map.actions[name] = (value_type, defaults)

    def _remember_default(self, context: str, action_name: str) -> None:
        entry = self.maps.get(context)
        if entry is None:
            return
        action = entry.actions.get(action_name)
        if action is not None:
            key = (context, action_name)
            if key not in self._defaults:
                self._defaults[key] = action[1]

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

        # Resolve actions from the context stack: topmost context wins for a
        # given action name; an enabled exclusive context blocks lower ones.
        resolved: dict[str, tuple[ActionValueType, tuple[ActionBinding, ...]]] = {}
        for context_name in reversed(self._context_stack):
            action_map = self.maps.get(context_name)
            if action_map is None or not action_map.enabled:
                continue
            for name, entry in action_map.actions.items():
                if name not in resolved:
                    resolved[name] = entry
            if action_map.exclusive:
                break

        self._digital.clear()
        self._axis_1d.clear()
        self._axis_2d.clear()
        for name, (value_type, bindings) in resolved.items():
            relevant = tuple(b for b in bindings if b.scheme is self.active_scheme)
            if value_type is ActionValueType.DIGITAL:
                pressed = any(self._digital_binding_pressed(input_service, b) for b in relevant)
                held = any(self._digital_binding_held(input_service, b) for b in relevant)
                released = any(self._digital_binding_released(input_service, b) for b in relevant)
                previous = self._held_seconds.get(name, 0.0)
                if pressed:
                    held_seconds = 0.0
                elif held:
                    held_seconds = previous + max(0.0, dt)
                else:
                    held_seconds = 0.0
                self._held_seconds[name] = held_seconds
                self._digital[name] = DigitalState(
                    pressed, held, released, held_seconds
                )
                if pressed and self.buffer_window > 0.0:
                    self._buffered[name] = self.buffer_window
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

        # Decay input buffers (jump buffering etc.).
        if self._buffered:
            for name in list(self._buffered):
                self._buffered[name] -= max(0.0, dt)
                if self._buffered[name] <= 0.0:
                    self._buffered.pop(name, None)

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
        self._held_seconds.clear()
        self._buffered.clear()

    def pressed(self, name: str) -> bool:
        return self._digital.get(name, DigitalState(False, False, False)).pressed

    def held(self, name: str) -> bool:
        return self._digital.get(name, DigitalState(False, False, False)).held

    def released(self, name: str) -> bool:
        return self._digital.get(name, DigitalState(False, False, False)).released

    def held_duration(self, name: str) -> float:
        return float(self._held_seconds.get(name, 0.0))

    def buffered(self, name: str) -> bool:
        return self._buffered.get(name, 0.0) > 0.0

    def consume_buffer(self, name: str) -> bool:
        if self._buffered.pop(name, 0.0) > 0.0:
            return True
        return False

    def axis(self, name: str) -> float:
        return self._axis_1d.get(name, 0.0)

    def axis2d(self, name: str) -> tuple[float, float]:
        return self._axis_2d.get(name, (0.0, 0.0))

    # ------------------------------------------------------------------ binding helpers
    def capture_binding(self, input_service, scheme: ControlScheme | None = None) -> ActionBinding | None:
        """Return a binding for the next pressed key/button/axis (rebind UI)."""
        active = scheme if scheme is not None else self.active_scheme
        if active is ControlScheme.KEYBOARD_MOUSE:
            for key in Key:
                if key is not Key.UNKNOWN and input_service.key_pressed(key):
                    return ActionBinding.key_binding(key)
            for button in MouseButton:
                if button is not MouseButton.UNKNOWN and input_service.mouse_button_pressed(button):
                    return ActionBinding.mouse_button_binding(button)
            return None
        for device in input_service.gamepad_devices():
            device_id = device.device_id
            for button in GamepadButton:
                if input_service.gamepad_button_pressed(device_id, button):
                    return ActionBinding.gamepad_button(button, device_id=device_id)
            for axis in GamepadAxis:
                value = input_service.gamepad_axis(device_id, axis)
                if abs(value) >= self.analog_switch_threshold:
                    return ActionBinding.gamepad_axis(axis, device_id=device_id)
        return None

    def find_conflicts(
        self, binding: ActionBinding, *, exclude_action: str | None = None, context: str | None = None
    ) -> tuple[str, ...]:
        """Return action names in ``context`` that use the same binding."""
        name = context if context is not None else self.active_map_name
        if name is None or name not in self.maps:
            return ()
        conflicts: list[str] = []
        for action_name, (_, bindings) in self.maps[name].actions.items():
            if action_name == exclude_action:
                continue
            for existing in bindings:
                if existing == binding:
                    conflicts.append(action_name)
                    break
        return tuple(conflicts)

    # ------------------------------------------------------------------ serialization
    def to_dict(self) -> dict:
        return {
            "maps": {
                name: action_map.to_dict()
                for name, action_map in self.maps.items()
            },
            "contexts": list(self._context_stack),
            "scheme": self.active_scheme.value,
            "scheme_mode": self.scheme_mode.value,
            "buffer_window": self.buffer_window,
        }

    @classmethod
    def from_dict(cls, data: dict, *, initial_scheme: ControlScheme | None = None) -> "ActionSet":
        maps = [
            ActionMap.from_dict(entry)
            for entry in (data.get("maps") or {}).values()
        ]
        scheme_value = data.get("scheme")
        if initial_scheme is None and scheme_value:
            try:
                initial_scheme = ControlScheme(str(scheme_value))
            except ValueError:
                initial_scheme = ControlScheme.KEYBOARD_MOUSE
        action_set = cls(
            maps,
            initial_scheme=initial_scheme or ControlScheme.KEYBOARD_MOUSE,
        )
        contexts = data.get("contexts") or []
        valid = [str(name) for name in contexts if str(name) in action_set.maps]
        if valid:
            action_set.set_context_stack(valid)
        mode = str(data.get("scheme_mode", "auto"))
        if mode == "locked":
            action_set.lock_scheme(action_set.active_scheme)
        if "buffer_window" in data:
            action_set.buffer_window = max(0.0, float(data["buffer_window"]))
        return action_set

    def to_json(self) -> str:
        import json

        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_json(cls, text: str, *, initial_scheme: ControlScheme | None = None) -> "ActionSet":
        import json

        return cls.from_dict(json.loads(text), initial_scheme=initial_scheme)

    def apply_bindings(self, data: dict) -> None:
        """Apply saved bindings onto existing maps, keeping unknown actions."""
        for map_name, entry in (data.get("maps") or {}).items():
            action_map = self.maps.get(str(map_name))
            if action_map is None:
                continue
            for action_name, action_entry in (entry.get("actions") or {}).items():
                if action_name not in action_map.actions:
                    continue
                value_type, _ = action_map.actions[action_name]
                bindings = tuple(
                    ActionBinding.from_dict(binding)
                    for binding in (action_entry.get("bindings") or ())
                )
                if bindings:
                    action_map.actions[action_name] = (value_type, bindings)
                    self._defaults.setdefault(
                        (action_map.name, action_name), bindings
                    )

    def save_bindings(self, path) -> bool:
        import json
        from pathlib import Path

        try:
            target = Path(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(self.to_json(), encoding="utf-8")
            return True
        except Exception:
            return False

    def load_bindings(self, path) -> bool:
        import json
        from pathlib import Path

        try:
            source = Path(path)
            if not source.exists():
                return False
            data = json.loads(source.read_text(encoding="utf-8"))
            self.apply_bindings(data)
            return True
        except Exception:
            return False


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
        if debug is None:
            return False
        if hasattr(debug, "blocks_game_input"):
            return bool(getattr(debug, "blocks_game_input"))
        return bool(getattr(debug, "is_open", False))

    def register_debug_options(self, options) -> None:
        options.add_info(
            "INPUT",
            "CONTEXTS",
            lambda: " > ".join(self.actions.active_contexts()) or "NONE",
        )
        options.add_info(
            "INPUT",
            "SCHEME",
            lambda: self.actions.active_control_scheme.value,
        )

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
