"""Input Core.

High-level Input API plus a backend-neutral InputDevice contract.
Concrete implementations live in the first-party providers package.

Input owns per-frame input state. Application owns Input and wires it into the
frame loop. Input is optional and lazy: app.start_input() initializes it only
when needed.
"""

from engine.input.device import InputDevice, InputDeviceError
from engine.input.input import Input
from engine.input.types import (
    GamepadAxis,
    GamepadButton,
    GamepadDeviceInfo,
    GamepadState,
    InputState,
    Key,
    KeyEvent,
    KeyState,
    MouseButton,
    MouseButtonEvent,
    MouseButtonState,
    MouseMotionEvent,
    MouseState,
    MouseWheelEvent,
    KeyboardState,
)

__all__ = [
    # device
    "InputDevice",
    "InputDeviceError",
    # high-level
    "Input",
    # backend
    # types
    "InputState",
    "Key",
    "KeyEvent",
    "KeyState",
    "MouseButton",
    "MouseButtonEvent",
    "MouseButtonState",
    "MouseMotionEvent",
    "MouseState",
    "MouseWheelEvent",
    "KeyboardState",
    "GamepadAxis",
    "GamepadButton",
    "GamepadDeviceInfo",
    "GamepadState",
]
