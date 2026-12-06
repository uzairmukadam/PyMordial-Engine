"""Semantic Input Action System for PyMordial Engine.

This module layers *semantic* actions (``BUTTON``, ``AXIS_1D``, ``AXIS_2D``) on
top of the raw device state owned by :class:`engine.input.input_manager.InputManager`.

Pipeline::

    OS/device events
        -> InputManager            (raw, authoritative device state)
        -> InputActions.update()   (one consistent snapshot per frame)
        -> semantic actions        (move / look / jump / ...)
        -> camera / gameplay / UI

The raw backend stays authoritative for physical device state. This layer only
*interprets* that state into device-agnostic actions, so consumers never need to
know which device produced a value. Action definitions are supplied by projects
and modules; nothing game-specific lives here.

Design notes
------------
- Bindings reference physical controls through normalized identifiers such as
  ``"keyboard.w"``, ``"mouse.delta_x"`` or ``"gamepad.left_stick_x"``.
- One semantic action may have many bindings across device classes. There is a
  single ``"move"`` action, never ``"keyboard_move"`` / ``"gamepad_move"``.
- Device classes can be enabled/disabled per project without deleting bindings.
- ``InputActions.update()`` evaluates every action once from a single raw
  snapshot, so ``pressed``/``released`` edges stay frame-correct and mouse delta
  is read exactly once per frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable

from engine.input.codes import GamepadAxis, GamepadButton, Key, MouseButton
from engine.input.processors import DeadZone, Invert, Processor, Scale


class ActionType(Enum):
    """The value shape a semantic action exposes."""

    BUTTON = "button"
    AXIS_1D = "axis_1d"
    AXIS_2D = "axis_2d"


class DeviceClass(Enum):
    """Coarse device classes that can be enabled/disabled by a project."""

    KEYBOARD_MOUSE = "keyboard_mouse"
    GAMEPAD = "gamepad"


# ---------------------------------------------------------------------------
# Normalized control identifiers
# ---------------------------------------------------------------------------

_KEY_NAMES: dict[str, Key] = {k.name.lower(): k for k in Key}
_KEY_ALIASES: dict[str, Key] = {
    "left_shift": Key.LSHIFT,
    "right_shift": Key.RSHIFT,
    "left_ctrl": Key.LCTRL,
    "right_ctrl": Key.RCTRL,
    "left_control": Key.LCTRL,
    "right_control": Key.RCTRL,
    "left_alt": Key.LALT,
    "right_alt": Key.RALT,
    "escape": Key.ESCAPE,
    "esc": Key.ESCAPE,
    "enter": Key.RETURN,
    "return": Key.RETURN,
    "space": Key.SPACE,
    "spacebar": Key.SPACE,
    "tab": Key.TAB,
    "backspace": Key.BACKSPACE,
    "grave": Key.GRAVE,
    "backquote": Key.GRAVE,
    "minus": Key.MINUS,
    "equals": Key.EQUALS,
    "up": Key.UP,
    "down": Key.DOWN,
    "left": Key.LEFT,
    "right": Key.RIGHT,
}
for _digit in range(10):
    _KEY_ALIASES[str(_digit)] = getattr(Key, f"NUM_{_digit}")

_MOUSE_BUTTON_NAMES: dict[str, MouseButton] = {
    "left": MouseButton.LEFT,
    "middle": MouseButton.MIDDLE,
    "right": MouseButton.RIGHT,
    "extra_1": MouseButton.EXTRA_1,
    "extra_2": MouseButton.EXTRA_2,
}
_MOUSE_DELTA_NAMES = frozenset({"delta", "delta_x", "delta_y", "wheel"})

_PAD_BUTTON_NAMES: dict[str, GamepadButton] = {b.name.lower(): b for b in GamepadButton}
_PAD_BUTTON_ALIASES: dict[str, GamepadButton] = {
    "button_south": GamepadButton.A,
    "button_east": GamepadButton.B,
    "button_west": GamepadButton.X,
    "button_north": GamepadButton.Y,
    "south": GamepadButton.A,
    "east": GamepadButton.B,
    "west": GamepadButton.X,
    "north": GamepadButton.Y,
    "lb": GamepadButton.LEFT_BUMPER,
    "rb": GamepadButton.RIGHT_BUMPER,
    "lt": GamepadButton.LEFT_TRIGGER,
    "rt": GamepadButton.RIGHT_TRIGGER,
    "l3": GamepadButton.LEFT_STICK,
    "r3": GamepadButton.RIGHT_STICK,
}
_PAD_AXIS_NAMES: dict[str, GamepadAxis] = {a.name.lower(): a for a in GamepadAxis}


@dataclass(frozen=True, slots=True)
class Control:
    """A normalized reference to a single physical control.

    ``kind`` is one of ``"key"``, ``"mouse_button"``, ``"mouse_delta"``,
    ``"pad_button"`` or ``"pad_axis"``. ``component`` is only used for
    ``mouse_delta`` (``"delta"``, ``"delta_x"``, ``"delta_y"``, ``"wheel"``).
    """

    device: DeviceClass
    kind: str
    code: int | None = None
    component: str | None = None


def parse_control(identifier: str) -> Control:
    """Parse a normalized control identifier (e.g. ``"keyboard.w"``).

    Raises:
        ValueError: if the identifier is malformed or names an unknown control.
    """
    if not isinstance(identifier, str) or "." not in identifier:
        raise ValueError(f"Invalid control identifier {identifier!r}: expected '<device>.<control>'.")

    device_str, _, name = identifier.partition(".")
    device_str = device_str.strip().lower()
    name = name.strip().lower()

    if device_str in ("keyboard", "key"):
        key = _KEY_NAMES.get(name) or _KEY_ALIASES.get(name)
        if key is None:
            raise ValueError(f"Unknown keyboard control {name!r} in {identifier!r}.")
        return Control(DeviceClass.KEYBOARD_MOUSE, "key", int(key))

    if device_str == "mouse":
        if name in _MOUSE_DELTA_NAMES:
            return Control(DeviceClass.KEYBOARD_MOUSE, "mouse_delta", None, name)
        button = _MOUSE_BUTTON_NAMES.get(name)
        if button is None:
            raise ValueError(f"Unknown mouse control {name!r} in {identifier!r}.")
        return Control(DeviceClass.KEYBOARD_MOUSE, "mouse_button", int(button))

    if device_str in ("gamepad", "pad", "controller"):
        axis = _PAD_AXIS_NAMES.get(name)
        if axis is not None:
            return Control(DeviceClass.GAMEPAD, "pad_axis", int(axis))
        button = _PAD_BUTTON_NAMES.get(name) or _PAD_BUTTON_ALIASES.get(name)
        if button is None:
            raise ValueError(f"Unknown gamepad control {name!r} in {identifier!r}.")
        return Control(DeviceClass.GAMEPAD, "pad_button", int(button))

    raise ValueError(f"Unknown device class {device_str!r} in {identifier!r}.")


# ---------------------------------------------------------------------------
# Raw input snapshot
# ---------------------------------------------------------------------------


@runtime_checkable
class RawInputSource(Protocol):
    """The raw device-state surface the action layer consumes.

    ``InputManager`` satisfies this protocol. Tests may supply a synthetic
    implementation to drive deterministic input without hardware.
    """

    mouse_delta: tuple[int, int]

    def is_key_down(self, key: int) -> bool: ...
    def is_key_pressed(self, key: int) -> bool: ...
    def is_key_released(self, key: int) -> bool: ...
    def is_mouse_down(self, button: int) -> bool: ...
    def is_mouse_pressed(self, button: int) -> bool: ...
    def is_mouse_released(self, button: int) -> bool: ...
    def is_gamepad_down(self, button: int) -> bool: ...
    def is_gamepad_pressed(self, button: int) -> bool: ...
    def is_gamepad_released(self, button: int) -> bool: ...
    def get_gamepad_axis(self, axis: int) -> float: ...


class RawSnapshot:
    """A single-frame view over a raw input source.

    The mouse delta is captured once when the snapshot is refreshed so every
    action in a frame observes the same value. ``mouse_captured`` mirrors the
    source's cursor-capture state (when available) so mouse-delta controls only
    contribute while the pointer is captured for gameplay.
    """

    __slots__ = ("source", "mouse_delta", "mouse_captured")

    def __init__(self, source: RawInputSource) -> None:
        self.source = source
        self.mouse_delta: tuple[int, int] = (0, 0)
        self.mouse_captured: bool = True

    def refresh(self) -> None:
        self.mouse_delta = self.source.mouse_delta
        self.mouse_captured = bool(getattr(self.source, "is_mouse_grabbed", True))


def _control_held(snap: RawSnapshot, control: Control) -> bool:
    src = snap.source
    if control.kind == "key":
        return src.is_key_down(control.code)  # type: ignore[arg-type]
    if control.kind == "mouse_button":
        return src.is_mouse_down(control.code)  # type: ignore[arg-type]
    if control.kind == "pad_button":
        return src.is_gamepad_down(control.code)  # type: ignore[arg-type]
    return False


def _control_pressed(snap: RawSnapshot, control: Control) -> bool:
    src = snap.source
    if control.kind == "key":
        return src.is_key_pressed(control.code)  # type: ignore[arg-type]
    if control.kind == "mouse_button":
        return src.is_mouse_pressed(control.code)  # type: ignore[arg-type]
    if control.kind == "pad_button":
        return src.is_gamepad_pressed(control.code)  # type: ignore[arg-type]
    return False


def _control_released(snap: RawSnapshot, control: Control) -> bool:
    src = snap.source
    if control.kind == "key":
        return src.is_key_released(control.code)  # type: ignore[arg-type]
    if control.kind == "mouse_button":
        return src.is_mouse_released(control.code)  # type: ignore[arg-type]
    if control.kind == "pad_button":
        return src.is_gamepad_released(control.code)  # type: ignore[arg-type]
    return False


def _control_axis(snap: RawSnapshot, control: Control) -> float:
    src = snap.source
    if control.kind == "pad_axis":
        return float(src.get_gamepad_axis(control.code))  # type: ignore[arg-type]
    if control.kind == "mouse_delta":
        dx, dy = snap.mouse_delta
        if control.component == "delta_x":
            return float(dx)
        if control.component == "delta_y":
            return float(dy)
        return 0.0
    if control.kind in ("key", "mouse_button", "pad_button"):
        return 1.0 if _control_held(snap, control) else 0.0
    return 0.0


# ---------------------------------------------------------------------------
# Bindings
# ---------------------------------------------------------------------------


class Binding:
    """Base class for a single physical binding feeding a semantic action.

    A binding may carry an ordered list of :class:`~engine.input.processors.Processor`
    objects that transform its raw contribution before aggregation. Processors
    execute in declaration order.
    """

    __slots__ = ("device", "processors")

    def __init__(self, device: DeviceClass) -> None:
        self.device = device
        self.processors: list[Processor] = []

    def add_processor(self, processor: Processor) -> Binding:
        """Append a processor to this binding's ordered pipeline."""
        self.processors.append(processor)
        return self

    def _apply_1d(self, value: float) -> float:
        for processor in self.processors:
            value = processor.process_1d(value)
        return value

    def _apply_2d(self, x: float, y: float) -> tuple[float, float]:
        for processor in self.processors:
            x, y = processor.process_2d(x, y)
        return (x, y)

    def controls(self) -> frozenset:
        """The set of physical controls this binding reads (for consumption)."""
        return frozenset()

    # -- rebinding slots ---------------------------------------------------

    def slot_names(self) -> tuple[str, ...]:
        """Named control slots this binding exposes for rebinding."""
        return ()

    def get_slot(self, slot: str) -> Control:
        raise KeyError(f"Binding has no slot {slot!r}.")

    def set_slot(self, slot: str, control: Control) -> None:
        raise KeyError(f"Binding has no slot {slot!r}.")

    def evaluate_button(self, snap: RawSnapshot) -> tuple[bool, bool, bool]:
        return (False, False, False)

    def evaluate_axis_1d(self, snap: RawSnapshot) -> float:
        return 0.0

    def evaluate_axis_2d(self, snap: RawSnapshot) -> tuple[float, float]:
        return (0.0, 0.0)


class ButtonBinding(Binding):
    """A discrete control (key, mouse button, or gamepad button)."""

    __slots__ = ("control",)

    def __init__(self, control: Control | str) -> None:
        ctrl = parse_control(control) if isinstance(control, str) else control
        super().__init__(ctrl.device)
        self.control = ctrl

    def controls(self) -> frozenset:
        return frozenset((self.control,))

    def slot_names(self) -> tuple[str, ...]:
        return ("control",)

    def get_slot(self, slot: str) -> Control:
        if slot != "control":
            raise KeyError(f"ButtonBinding has no slot {slot!r}.")
        return self.control

    def set_slot(self, slot: str, control: Control) -> None:
        if slot != "control":
            raise KeyError(f"ButtonBinding has no slot {slot!r}.")
        self.control = control
        self.device = control.device

    def evaluate_button(self, snap: RawSnapshot) -> tuple[bool, bool, bool]:
        return (
            _control_held(snap, self.control),
            _control_pressed(snap, self.control),
            _control_released(snap, self.control),
        )

    def evaluate_axis_1d(self, snap: RawSnapshot) -> float:
        return 1.0 if _control_held(snap, self.control) else 0.0


class Axis1DBinding(Binding):
    """A scalar source: a digital key pair or a single analog axis."""

    __slots__ = ("source_kind", "positive", "negative", "axis_control", "invert", "deadzone", "scale")

    def __init__(
        self,
        device: DeviceClass,
        source_kind: str,
        *,
        positive: Control | None = None,
        negative: Control | None = None,
        axis: Control | None = None,
        invert: bool = False,
        deadzone: float = 0.15,
        scale: float = 1.0,
    ) -> None:
        super().__init__(device)
        self.source_kind = source_kind
        self.positive = positive
        self.negative = negative
        self.axis_control = axis
        self.invert = invert
        self.deadzone = deadzone
        self.scale = scale
        # Rationalize the legacy inline parameters into the single processor
        # pipeline so there is exactly one processing path. Order matches the
        # historical behaviour: dead zone -> invert -> scale.
        if source_kind == "axis" and axis is not None and axis.kind == "pad_axis" and deadzone > 0.0:
            self.processors.append(DeadZone(deadzone))
        if invert:
            self.processors.append(Invert(invert_x=True))
        if scale != 1.0:
            self.processors.append(Scale(scale))

    def controls(self) -> frozenset:
        result = set()
        if self.axis_control is not None:
            result.add(self.axis_control)
        if self.positive is not None:
            result.add(self.positive)
        if self.negative is not None:
            result.add(self.negative)
        return frozenset(result)

    def slot_names(self) -> tuple[str, ...]:
        if self.source_kind == "axis":
            return ("axis",)
        return ("positive", "negative")

    def get_slot(self, slot: str) -> Control:
        if slot == "axis" and self.axis_control is not None:
            return self.axis_control
        if slot == "positive" and self.positive is not None:
            return self.positive
        if slot == "negative" and self.negative is not None:
            return self.negative
        raise KeyError(f"Axis1DBinding has no slot {slot!r}.")

    def set_slot(self, slot: str, control: Control) -> None:
        if slot == "axis":
            self.axis_control = control
        elif slot == "positive":
            self.positive = control
        elif slot == "negative":
            self.negative = control
        else:
            raise KeyError(f"Axis1DBinding has no slot {slot!r}.")
        self.device = control.device

    @classmethod
    def digital(
        cls,
        positive: str | Control | None,
        negative: str | Control | None = None,
        *,
        device: DeviceClass = DeviceClass.KEYBOARD_MOUSE,
        scale: float = 1.0,
    ) -> Axis1DBinding:
        pos = parse_control(positive) if isinstance(positive, str) else positive
        neg = parse_control(negative) if isinstance(negative, str) else negative
        return cls(device, "digital", positive=pos, negative=neg, scale=scale)

    @classmethod
    def axis(
        cls,
        control: str | Control,
        *,
        invert: bool = False,
        deadzone: float = 0.15,
        scale: float = 1.0,
    ) -> Axis1DBinding:
        ctrl = parse_control(control) if isinstance(control, str) else control
        return cls(ctrl.device, "axis", axis=ctrl, invert=invert, deadzone=deadzone, scale=scale)

    @classmethod
    def mouse_delta(cls, component: str = "delta_x", *, scale: float = 1.0) -> Axis1DBinding:
        ctrl = parse_control(f"mouse.{component}")
        return cls(DeviceClass.KEYBOARD_MOUSE, "axis", axis=ctrl, deadzone=0.0, scale=scale)

    def evaluate_axis_1d(self, snap: RawSnapshot) -> float:
        if self.source_kind == "axis" and self.axis_control is not None:
            value = _control_axis(snap, self.axis_control)
            return self._apply_1d(value)

        value = 0.0
        if self.positive is not None and _control_held(snap, self.positive):
            value += 1.0
        if self.negative is not None and _control_held(snap, self.negative):
            value -= 1.0
        return self._apply_1d(value)


class Axis2DBinding(Binding):
    """A 2D source: a digital key cross, an analog stick, or mouse delta."""

    __slots__ = (
        "source_kind",
        "x_positive",
        "x_negative",
        "y_positive",
        "y_negative",
        "x_axis",
        "y_axis",
        "invert_y",
        "deadzone",
        "scale",
    )

    def __init__(
        self,
        device: DeviceClass,
        source_kind: str,
        *,
        x_positive: Control | None = None,
        x_negative: Control | None = None,
        y_positive: Control | None = None,
        y_negative: Control | None = None,
        x_axis: Control | None = None,
        y_axis: Control | None = None,
        invert_y: bool = False,
        deadzone: float = 0.15,
        scale: float = 1.0,
    ) -> None:
        super().__init__(device)
        self.source_kind = source_kind
        self.x_positive = x_positive
        self.x_negative = x_negative
        self.y_positive = y_positive
        self.y_negative = y_negative
        self.x_axis = x_axis
        self.y_axis = y_axis
        self.invert_y = invert_y
        self.deadzone = deadzone
        self.scale = scale
        # Rationalize legacy inline parameters into the single processor
        # pipeline. Order matches historical behaviour: dead zone -> invert Y -> scale.
        if source_kind == "axis" and deadzone > 0.0:
            self.processors.append(DeadZone(deadzone, radial=True))
        if invert_y:
            self.processors.append(Invert(invert_x=False, invert_y=True))
        if scale != 1.0:
            self.processors.append(Scale(scale))

    def controls(self) -> frozenset:
        result = set()
        for ctrl in (
            self.x_positive,
            self.x_negative,
            self.y_positive,
            self.y_negative,
            self.x_axis,
            self.y_axis,
        ):
            if ctrl is not None:
                result.add(ctrl)
        return frozenset(result)

    def slot_names(self) -> tuple[str, ...]:
        if self.source_kind == "axis":
            return ("x_axis", "y_axis")
        if self.source_kind == "mouse_delta":
            return ()
        return ("x_positive", "x_negative", "y_positive", "y_negative")

    def get_slot(self, slot: str) -> Control:
        value = getattr(self, slot, None)
        if value is None:
            raise KeyError(f"Axis2DBinding has no slot {slot!r}.")
        return value

    def set_slot(self, slot: str, control: Control) -> None:
        if slot not in self.slot_names():
            raise KeyError(f"Axis2DBinding has no slot {slot!r}.")
        setattr(self, slot, control)
        self.device = control.device

    @classmethod
    def digital(
        cls,
        x_positive: str | Control,
        x_negative: str | Control,
        y_positive: str | Control,
        y_negative: str | Control,
        *,
        device: DeviceClass = DeviceClass.KEYBOARD_MOUSE,
        invert_y: bool = False,
        scale: float = 1.0,
    ) -> Axis2DBinding:
        def _c(value: str | Control) -> Control:
            return parse_control(value) if isinstance(value, str) else value

        return cls(
            device,
            "digital",
            x_positive=_c(x_positive),
            x_negative=_c(x_negative),
            y_positive=_c(y_positive),
            y_negative=_c(y_negative),
            invert_y=invert_y,
            scale=scale,
        )

    @classmethod
    def stick(
        cls,
        x_axis: str | Control,
        y_axis: str | Control,
        *,
        invert_y: bool = False,
        deadzone: float = 0.15,
        scale: float = 1.0,
    ) -> Axis2DBinding:
        x_ctrl = parse_control(x_axis) if isinstance(x_axis, str) else x_axis
        y_ctrl = parse_control(y_axis) if isinstance(y_axis, str) else y_axis
        return cls(
            DeviceClass.GAMEPAD,
            "axis",
            x_axis=x_ctrl,
            y_axis=y_ctrl,
            invert_y=invert_y,
            deadzone=deadzone,
            scale=scale,
        )

    @classmethod
    def left_stick(cls, *, invert_y: bool = False, deadzone: float = 0.15, scale: float = 1.0) -> Axis2DBinding:
        return cls.stick(
            "gamepad.left_stick_x",
            "gamepad.left_stick_y",
            invert_y=invert_y,
            deadzone=deadzone,
            scale=scale,
        )

    @classmethod
    def right_stick(cls, *, invert_y: bool = False, deadzone: float = 0.15, scale: float = 1.0) -> Axis2DBinding:
        return cls.stick(
            "gamepad.right_stick_x",
            "gamepad.right_stick_y",
            invert_y=invert_y,
            deadzone=deadzone,
            scale=scale,
        )

    @classmethod
    def mouse_delta(cls, *, invert_y: bool = False, scale: float = 1.0) -> Axis2DBinding:
        return cls(
            DeviceClass.KEYBOARD_MOUSE,
            "mouse_delta",
            invert_y=invert_y,
            deadzone=0.0,
            scale=scale,
        )

    def evaluate_axis_2d(self, snap: RawSnapshot) -> tuple[float, float]:
        if self.source_kind == "axis" and self.x_axis is not None and self.y_axis is not None:
            x = _control_axis(snap, self.x_axis)
            y = _control_axis(snap, self.y_axis)
            return self._apply_2d(x, y)

        if self.source_kind == "mouse_delta":
            # Mouse-delta controls only contribute while the pointer is captured
            # for gameplay; an uncaptured cursor must not drive the camera.
            if not snap.mouse_captured:
                return (0.0, 0.0)
            dx, dy = snap.mouse_delta
            return self._apply_2d(float(dx), float(dy))

        x = 0.0
        y = 0.0
        if self.x_positive is not None and _control_held(snap, self.x_positive):
            x += 1.0
        if self.x_negative is not None and _control_held(snap, self.x_negative):
            x -= 1.0
        if self.y_positive is not None and _control_held(snap, self.y_positive):
            y += 1.0
        if self.y_negative is not None and _control_held(snap, self.y_negative):
            y -= 1.0
        return self._apply_2d(x, y)


# ---------------------------------------------------------------------------
# Device policy
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class DevicePolicy:
    """Which device classes may contribute to semantic actions."""

    keyboard_mouse: bool = True
    gamepad: bool = True

    def is_enabled(self, device: DeviceClass) -> bool:
        if device is DeviceClass.GAMEPAD:
            return self.gamepad
        return self.keyboard_mouse

    def set_enabled(self, device: DeviceClass, enabled: bool) -> None:
        if device is DeviceClass.GAMEPAD:
            self.gamepad = bool(enabled)
        else:
            self.keyboard_mouse = bool(enabled)


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------


class Action:
    """A named semantic action with one or more bindings and a cached value.

    ``consume`` marks the action as consuming the physical controls it uses when
    it is active, so lower-priority contexts do not also trigger from them.
    """

    __slots__ = (
        "name",
        "action_type",
        "bindings",
        "normalize",
        "consume",
        "_held",
        "_pressed",
        "_released",
        "_value1d",
        "_value2d",
    )

    def __init__(
        self,
        name: str,
        action_type: ActionType,
        *,
        normalize: bool = False,
        consume: bool = False,
    ) -> None:
        self.name = name
        self.action_type = action_type
        self.bindings: list[Binding] = []
        self.normalize = normalize
        self.consume = consume
        self._held = False
        self._pressed = False
        self._released = False
        self._value1d = 0.0
        self._value2d: tuple[float, float] = (0.0, 0.0)

    def add_binding(self, binding: Binding) -> Action:
        self.bindings.append(binding)
        return self

    def reset(self) -> None:
        """Zero the cached value (used when the owning context is disabled)."""
        self._held = False
        self._pressed = False
        self._released = False
        self._value1d = 0.0
        self._value2d = (0.0, 0.0)

    def is_active(self) -> bool:
        """True when the action currently contributes a non-zero value."""
        if self.action_type is ActionType.BUTTON:
            return self._held
        if self.action_type is ActionType.AXIS_1D:
            return self._value1d != 0.0
        return self._value2d != (0.0, 0.0)

    def evaluate(self, snap: RawSnapshot, policy: DevicePolicy, consumed: set | None = None) -> None:
        if self.action_type is ActionType.BUTTON:
            held = False
            pressed = False
            released = False
            for binding in self.bindings:
                if not policy.is_enabled(binding.device):
                    continue
                if consumed is not None and not binding.controls().isdisjoint(consumed):
                    continue
                b_held, b_pressed, b_released = binding.evaluate_button(snap)
                held = held or b_held
                pressed = pressed or b_pressed
                released = released or b_released
            self._held = held
            self._pressed = pressed
            # A release only counts when no other binding still holds the action.
            self._released = released and not held
            return

        if self.action_type is ActionType.AXIS_1D:
            total = 0.0
            for binding in self.bindings:
                if not policy.is_enabled(binding.device):
                    continue
                if consumed is not None and not binding.controls().isdisjoint(consumed):
                    continue
                total += binding.evaluate_axis_1d(snap)
            self._value1d = max(-1.0, min(1.0, total))
            return

        x = 0.0
        y = 0.0
        for binding in self.bindings:
            if not policy.is_enabled(binding.device):
                continue
            if consumed is not None and not binding.controls().isdisjoint(consumed):
                continue
            bx, by = binding.evaluate_axis_2d(snap)
            x += bx
            y += by
        if self.normalize:
            length = math.hypot(x, y)
            if length > 1.0:
                x /= length
                y /= length
        self._value2d = (x, y)

    @property
    def held(self) -> bool:
        return self._held

    @property
    def pressed(self) -> bool:
        return self._pressed

    @property
    def released(self) -> bool:
        return self._released

    @property
    def value(self) -> float | tuple[float, float] | bool:
        if self.action_type is ActionType.BUTTON:
            return self._held
        if self.action_type is ActionType.AXIS_1D:
            return self._value1d
        return self._value2d


# ---------------------------------------------------------------------------
# Action map + consumer facade
# ---------------------------------------------------------------------------


class ActionMap:
    """Declarative collection of semantic actions and their bindings."""

    __slots__ = ("_actions", "policy")

    def __init__(self, policy: DevicePolicy | None = None) -> None:
        self._actions: dict[str, Action] = {}
        self.policy = policy if policy is not None else DevicePolicy()

    # -- declaration -------------------------------------------------------

    def define(
        self,
        name: str,
        action_type: ActionType,
        *,
        normalize: bool = False,
        consume: bool = False,
    ) -> Action:
        """Declare (or replace) an action of the given type."""
        action = Action(name, action_type, normalize=normalize, consume=consume)
        self._actions[name] = action
        return action

    def define_button(self, name: str, *, consume: bool = False) -> Action:
        return self.define(name, ActionType.BUTTON, consume=consume)

    def define_axis_1d(self, name: str, *, consume: bool = False) -> Action:
        return self.define(name, ActionType.AXIS_1D, consume=consume)

    def define_axis_2d(self, name: str, *, normalize: bool = False, consume: bool = False) -> Action:
        return self.define(name, ActionType.AXIS_2D, normalize=normalize, consume=consume)

    def bind(self, name: str, binding: Binding) -> Action:
        """Attach a binding to an existing action."""
        action = self._actions.get(name)
        if action is None:
            raise KeyError(f"Cannot bind unknown action {name!r}; define it first.")
        return action.add_binding(binding)

    def bind_button(self, name: str, control: str | Control) -> Action:
        return self.bind(name, ButtonBinding(control))

    # -- device policy -----------------------------------------------------

    def set_device_enabled(self, device: DeviceClass, enabled: bool) -> None:
        self.policy.set_enabled(device, enabled)

    def is_device_enabled(self, device: DeviceClass) -> bool:
        return self.policy.is_enabled(device)

    # -- evaluation --------------------------------------------------------

    def update(self, snapshot: RawSnapshot, consumed: set | None = None) -> set:
        """Evaluate every action from a single raw snapshot.

        ``consumed`` is the set of physical controls already claimed by a
        higher-priority context; bindings using those controls are skipped.
        Returns the controls newly consumed by active ``consume`` actions in
        this map (to be added to the caller's consumed set).
        """
        newly_consumed: set = set()
        for action in self._actions.values():
            action.evaluate(snapshot, self.policy, consumed)
            if action.consume and action.is_active():
                for binding in action.bindings:
                    if self.policy.is_enabled(binding.device):
                        newly_consumed |= binding.controls()
        return newly_consumed

    # -- queries -----------------------------------------------------------

    def get(self, name: str) -> Action | None:
        return self._actions.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._actions

    def names(self) -> tuple[str, ...]:
        return tuple(self._actions)

    def value(self, name: str) -> float | tuple[float, float] | bool:
        return self._require(name).value

    def pressed(self, name: str) -> bool:
        return self._require(name).pressed

    def held(self, name: str) -> bool:
        return self._require(name).held

    def released(self, name: str) -> bool:
        return self._require(name).released

    def _require(self, name: str) -> Action:
        action = self._actions.get(name)
        if action is None:
            raise KeyError(f"Unknown input action {name!r}.")
        return action


class ActionContext:
    """A named semantic action map with an enabled flag and a priority.

    Higher-priority active contexts are evaluated first. When an action marked
    ``consume`` is active, the physical controls it uses are claimed so that
    lower-priority contexts cannot also trigger from them.
    """

    __slots__ = ("name", "priority", "enabled", "action_map")

    def __init__(
        self,
        name: str,
        *,
        priority: int = 0,
        enabled: bool = True,
        action_map: ActionMap | None = None,
    ) -> None:
        self.name = name
        self.priority = priority
        self.enabled = enabled
        self.action_map = action_map if action_map is not None else ActionMap()

    def reset(self) -> None:
        for action in self.action_map._actions.values():
            action.reset()


class ActionContextStack:
    """Ordered collection of :class:`ActionContext` evaluated by priority."""

    __slots__ = ("_contexts",)

    def __init__(self) -> None:
        self._contexts: list[ActionContext] = []

    def add(self, context: ActionContext) -> ActionContext:
        self._contexts.append(context)
        self._contexts.sort(key=lambda c: c.priority, reverse=True)
        return context

    def remove(self, name: str) -> None:
        self._contexts = [c for c in self._contexts if c.name != name]

    def get(self, name: str) -> ActionContext | None:
        for context in self._contexts:
            if context.name == name:
                return context
        return None

    def __contains__(self, name: object) -> bool:
        return any(c.name == name for c in self._contexts)

    def __iter__(self):
        return iter(self._contexts)

    def update(self, snapshot: RawSnapshot) -> None:
        """Evaluate active contexts in priority order, honouring consumption."""
        consumed: set = set()
        for context in self._contexts:
            if not context.enabled:
                context.reset()
                continue
            consumed |= context.action_map.update(snapshot, consumed)

    def value(self, name: str) -> float | tuple[float, float] | bool:
        return self._require(name).value

    def pressed(self, name: str) -> bool:
        return self._require(name).pressed

    def held(self, name: str) -> bool:
        return self._require(name).held

    def released(self, name: str) -> bool:
        return self._require(name).released

    def _require(self, name: str) -> Action:
        for context in self._contexts:
            action = context.action_map.get(name)
            if action is not None:
                return action
        raise KeyError(f"Unknown input action {name!r}.")


class InputActions:
    """Consumer-facing facade over semantic action contexts and a raw source.

    Call :meth:`update` exactly once per frame (after the raw backend has polled
    events) and then query actions. Queries never re-poll the raw backend, so
    every consumer in a frame observes the same snapshot.
    """

    __slots__ = ("_input", "contexts", "_snapshot")

    def __init__(
        self,
        input_source: RawInputSource,
        contexts: ActionContextStack | ActionMap | None = None,
    ) -> None:
        self._input = input_source
        if isinstance(contexts, ActionMap):
            # Backwards-compatible: a bare ActionMap becomes the default context.
            stack = ActionContextStack()
            stack.add(ActionContext("default", priority=0, action_map=contexts))
            self.contexts = stack
        elif contexts is not None:
            self.contexts = contexts
        else:
            self.contexts = ActionContextStack()
        self._snapshot = RawSnapshot(input_source)

    def add_context(self, context: ActionContext) -> ActionContext:
        return self.contexts.add(context)

    def update(self) -> None:
        """Refresh the raw snapshot and evaluate all contexts once."""
        self._snapshot.refresh()
        self.contexts.update(self._snapshot)

    def value(self, name: str) -> float | tuple[float, float] | bool:
        return self.contexts.value(name)

    def pressed(self, name: str) -> bool:
        return self.contexts.pressed(name)

    def held(self, name: str) -> bool:
        return self.contexts.held(name)

    def released(self, name: str) -> bool:
        return self.contexts.released(name)

    def set_device_enabled(self, device: DeviceClass, enabled: bool) -> None:
        for context in self.contexts:
            context.action_map.set_device_enabled(device, enabled)


__all__ = [
    "Action",
    "ActionContext",
    "ActionContextStack",
    "ActionMap",
    "ActionType",
    "Axis1DBinding",
    "Axis2DBinding",
    "Binding",
    "ButtonBinding",
    "Control",
    "DeviceClass",
    "DevicePolicy",
    "InputActions",
    "RawInputSource",
    "RawSnapshot",
    "parse_control",
]
