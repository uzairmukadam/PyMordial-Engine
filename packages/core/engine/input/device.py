"""Input device contract.

The InputDevice is the internal surface between the high-level Input API and
the backend. It expresses input concepts, not renamed backend/window-library
calls. Backend objects remain private to the backend module.
"""

from __future__ import annotations

from typing import Optional

from engine.input.types import (
    GamepadAxis,
    GamepadButton,
    GamepadDeviceInfo,
    InputDevice,
    Key,
    KeyEvent,
    MouseButton,
    MouseButtonEvent,
    MouseMotionEvent,
    MouseWheelEvent,
)


class InputDeviceError(Exception):
    """Raised for input device/backend failures."""


class InputDevice:
    """Input device contract.

    A concrete backend implements these methods. Higher layers hold an
    InputDevice and never touch backend objects directly.
    """

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Initialize the input backend."""
        raise NotImplementedError

    def shutdown(self) -> None:
        """Release input backend resources."""
        raise NotImplementedError

    # ------------------------------------------------------------------ frame
    def begin_frame(self) -> None:
        """Reset transient per-frame state (pressed/released/scroll/delta)."""
        raise NotImplementedError

    def poll_events(self) -> tuple[object, ...]:
        """Poll and return backend events for the current frame.

        The backend owns native event queue/window interaction. Runtime must
        not interpret or import backend event objects.
        """
        return ()

    def end_frame(self) -> None:
        """Finalize per-frame state after events have been processed."""
        raise NotImplementedError

    # ------------------------------------------------------------------ event processing
    def process_event(self, event) -> None:
        """Process one backend event into internal state.

        The exact event object type is backend-defined; callers should not
        inspect it.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------ state queries
    def key_down(self, key: Key) -> bool:
        """Return True if the key is held this frame."""
        raise NotImplementedError

    def key_pressed(self, key: Key) -> bool:
        """Return True if the key transitioned to down this frame."""
        raise NotImplementedError

    def key_released(self, key: Key) -> bool:
        """Return True if the key transitioned to up this frame."""
        raise NotImplementedError

    def mouse_button_down(self, button: MouseButton) -> bool:
        """Return True if the mouse button is held this frame."""
        raise NotImplementedError

    def mouse_button_pressed(self, button: MouseButton) -> bool:
        """Return True if the mouse button transitioned to down this frame."""
        raise NotImplementedError

    def mouse_button_released(self, button: MouseButton) -> bool:
        """Return True if the mouse button transitioned to up this frame."""
        raise NotImplementedError

    def mouse_position(self) -> tuple[float, float]:
        """Return the current mouse position (x, y)."""
        raise NotImplementedError

    def mouse_delta(self) -> tuple[float, float]:
        """Return the mouse movement delta (dx, dy) this frame."""
        raise NotImplementedError

    def mouse_scroll(self) -> tuple[float, float]:
        """Return the mouse scroll delta (x, y) this frame."""
        raise NotImplementedError

    def set_window_title(self, title: str) -> None:
        """Set the provider-owned window title when a window is available."""
        return None

    def set_mouse_captured(self, captured: bool) -> None:
        """Enable or disable persistent mouse capture when supported."""
        return None

    @property
    def mouse_captured(self) -> bool:
        """Return True when mouse capture is currently active."""
        return False

    @property
    def quit_requested(self) -> bool:
        """Return True when the input provider has observed a window quit."""
        return False

    # ------------------------------------------------------------------ gamepads
    def gamepad_devices(self) -> tuple[GamepadDeviceInfo, ...]:
        """Return currently connected backend-neutral gamepad identities."""
        return ()

    def gamepad_button_down(self, device_id: int, button: GamepadButton) -> bool:
        raise NotImplementedError

    def gamepad_button_pressed(self, device_id: int, button: GamepadButton) -> bool:
        raise NotImplementedError

    def gamepad_button_released(self, device_id: int, button: GamepadButton) -> bool:
        raise NotImplementedError

    def gamepad_axis(self, device_id: int, axis: GamepadAxis) -> float:
        raise NotImplementedError

    # ------------------------------------------------------------------ snapshot
    def snapshot(self) -> "InputState":
        """Return a complete input snapshot for the current frame."""
        raise NotImplementedError


__all__ = [
    "InputDevice",
    "InputDeviceError",
]
