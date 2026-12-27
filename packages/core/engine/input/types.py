"""Input Core types.

Backend-neutral input concepts. Key/button codes are expressed as small,
immutable, hashable identifiers so application code never needs to touch
backend/window-library key codes directly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, IntFlag


class Key(IntEnum):
    """Keyboard key identifiers.

    Values are backend-neutral; the input backend translates backend key codes
    to these identifiers. Application code should use these rather than backend
    key codes.
    """

    UNKNOWN = 0

    # Alphanumeric
    A = 4
    B = 5
    C = 6
    D = 7
    E = 8
    F = 9
    G = 10
    H = 11
    I = 12
    J = 13
    K = 14
    L = 15
    M = 16
    N = 17
    O = 18
    P = 19
    Q = 20
    R = 21
    S = 22
    T = 23
    U = 24
    V = 25
    W = 26
    X = 27
    Y = 28
    Z = 29

    # Numbers
    KEY_0 = 30
    KEY_1 = 31
    KEY_2 = 32
    KEY_3 = 33
    KEY_4 = 34
    KEY_5 = 35
    KEY_6 = 36
    KEY_7 = 37
    KEY_8 = 38
    KEY_9 = 39

    # Navigation / editing
    RETURN = 40
    ESCAPE = 41
    BACKSPACE = 42
    TAB = 43
    SPACE = 44
    MINUS = 45
    EQUALS = 46
    LEFTBRACKET = 47
    RIGHTBRACKET = 48
    BACKSLASH = 49
    SEMICOLON = 50
    APOSTROPHE = 51
    GRAVE = 52
    COMMA = 53
    PERIOD = 54
    SLASH = 55

    CAPSLOCK = 57
    F1 = 58
    F2 = 59
    F3 = 60
    F4 = 61
    F5 = 62
    F6 = 63
    F7 = 64
    F8 = 65
    F9 = 66
    F10 = 67
    F11 = 68
    F12 = 69

    PRINTSCREEN = 70
    SCROLLLOCK = 71
    PAUSE = 72
    INSERT = 73
    HOME = 74
    PAGEUP = 75
    DELETE = 76
    END = 77
    PAGEDOWN = 78
    RIGHT = 79
    LEFT = 80
    DOWN = 81
    UP = 82

    NUMLOCKCLEAR = 83
    KP_DIVIDE = 84
    KP_MULTIPLY = 85
    KP_MINUS = 86
    KP_PLUS = 87
    KP_ENTER = 88
    KP_1 = 89
    KP_2 = 90
    KP_3 = 91
    KP_4 = 92
    KP_5 = 93
    KP_6 = 94
    KP_7 = 95
    KP_8 = 96
    KP_9 = 97
    KP_0 = 98
    KP_PERIOD = 99

    LCTRL = 224
    LSHIFT = 225
    LALT = 226
    LGUI = 227
    RCTRL = 228
    RSHIFT = 229
    RALT = 230
    RGUI = 231


class MouseButton(IntEnum):
    """Mouse button identifiers."""

    UNKNOWN = 0
    LEFT = 1
    RIGHT = 2
    MIDDLE = 3
    X1 = 4
    X2 = 5


class InputDevice(IntEnum):
    """Input device categories."""

    KEYBOARD = 1
    MOUSE = 2
    GAMEPAD = 3


class GamepadButton(IntEnum):
    """Backend-neutral physical gamepad button identifiers."""

    SOUTH = 1
    EAST = 2
    WEST = 3
    NORTH = 4
    LEFT_BUMPER = 5
    RIGHT_BUMPER = 6
    LEFT_STICK = 7
    RIGHT_STICK = 8
    START = 9
    SELECT = 10
    DPAD_UP = 11
    DPAD_DOWN = 12
    DPAD_LEFT = 13
    DPAD_RIGHT = 14


class GamepadAxis(IntEnum):
    """Backend-neutral gamepad axis identifiers."""

    LEFT_X = 1
    LEFT_Y = 2
    RIGHT_X = 3
    RIGHT_Y = 4
    LEFT_TRIGGER = 5
    RIGHT_TRIGGER = 6


@dataclass(frozen=True, slots=True)
class GamepadDeviceInfo:
    """Stable provider-neutral identity for a connected gamepad."""

    device_id: int
    name: str = ""


@dataclass(slots=True)
class GamepadState:
    """Per-gamepad state for the current frame."""

    device_id: int
    name: str = ""
    connected: bool = True
    buttons: dict[GamepadButton, bool] = field(default_factory=dict)
    pressed: set[GamepadButton] = field(default_factory=set)
    released: set[GamepadButton] = field(default_factory=set)
    axes: dict[GamepadAxis, float] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class KeyEvent:
    """A discrete key transition event."""

    key: Key
    pressed: bool  # True = pressed this frame, False = released this frame


@dataclass(frozen=True, slots=True)
class MouseButtonEvent:
    """A discrete mouse button transition event."""

    button: MouseButton
    pressed: bool  # True = pressed this frame, False = released this frame


@dataclass(frozen=True, slots=True)
class MouseMotionEvent:
    """Mouse movement within a frame."""

    x: float
    y: float
    dx: float
    dy: float


@dataclass(frozen=True, slots=True)
class MouseWheelEvent:
    """Mouse scroll wheel movement within a frame."""

    x: float
    y: float


@dataclass(slots=True)
class KeyState:
    """Per-key state for the current frame."""

    key: Key
    down: bool = False  # held this frame
    pressed: bool = False  # transitioned to down this frame
    released: bool = False  # transitioned to up this frame


@dataclass(slots=True)
class MouseButtonState:
    """Per-mouse-button state for the current frame."""

    button: MouseButton
    down: bool = False
    pressed: bool = False
    released: bool = False


@dataclass(slots=True)
class MouseState:
    """Aggregate mouse state for the current frame."""

    x: float = 0.0
    y: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    scroll_x: float = 0.0
    scroll_y: float = 0.0
    buttons: dict[MouseButton, MouseButtonState] = field(default_factory=dict)


@dataclass(slots=True)
class KeyboardState:
    """Aggregate keyboard state for the current frame."""

    keys: dict[Key, KeyState] = field(default_factory=dict)


@dataclass(slots=True)
class InputState:
    """Complete input snapshot for a single frame."""

    keyboard: KeyboardState = field(default_factory=KeyboardState)
    mouse: MouseState = field(default_factory=MouseState)
    gamepads: dict[int, GamepadState] = field(default_factory=dict)


__all__ = [
    "Key",
    "MouseButton",
    "InputDevice",
    "KeyEvent",
    "MouseButtonEvent",
    "MouseMotionEvent",
    "MouseWheelEvent",
    "KeyState",
    "MouseButtonState",
    "MouseState",
    "KeyboardState",
    "InputDevice",
    "GamepadButton",
    "GamepadAxis",
    "GamepadDeviceInfo",
    "GamepadState",
    "InputState",
]
