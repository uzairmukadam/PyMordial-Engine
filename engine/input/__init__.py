"""Input Core (NC-4B).

High-level Input API plus a backend-neutral InputDevice contract. The pygame
backend lives in engine.input.backend.pygame and is private to the backend
boundary.

Input owns per-frame input state. Application owns Input and wires it into the
frame loop. Input is optional and lazy: app.start_input() initializes it only
when needed.
"""

from engine.input.backend.pygame import PygameInputDevice
from engine.input.device import InputDevice, InputDeviceError
from engine.input.input import Input
from engine.input.types import (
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
    "PygameInputDevice",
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
]
