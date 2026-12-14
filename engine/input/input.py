"""High-level Input API (NC-4B).

Input owns per-frame input state and integrates with the NC-1 fixed-step
Runtime. It wraps an InputDevice (pygame backend by default) and exposes
backend-neutral key/button identifiers.

Application owns Input and wires it into the frame loop. Input is optional and
lazy: app.start_input() initializes it only when needed.
"""

from __future__ import annotations

from typing import Optional

from engine.input.device import InputDevice
from engine.input.types import (
    InputState,
    Key,
    KeyState,
    MouseButton,
    MouseButtonState,
    MouseState,
    KeyboardState,
)


class Input:
    """High-level input service.

    Owns an InputDevice and provides the public input API. Keys and mouse
    buttons are referenced through backend-neutral identifiers.
    """

    def __init__(self, device: Optional[InputDevice] = None) -> None:
        if device is not None and not isinstance(device, InputDevice):
            raise TypeError("Input device must implement InputDevice")
        if device is None:
            from providers.input.composition import create_default_input_device

            device = create_default_input_device()
        self._device: InputDevice = device
        self._started = False

    # ------------------------------------------------------------------ lifecycle
    @property
    def device(self) -> InputDevice:
        return self._device

    def start(self) -> None:
        if self._started:
            return
        self._device.start()
        self._started = True

    def shutdown(self) -> None:
        if not self._started:
            return
        self._device.shutdown()
        self._started = False

    # ------------------------------------------------------------------ frame
    def begin_frame(self) -> None:
        """Reset transient per-frame state. Called once per frame before events."""
        self._device.begin_frame()

    def poll_events(self) -> tuple[object, ...]:
        """Return native/backend events translated only by the input device."""
        return tuple(self._device.poll_events())

    def end_frame(self) -> None:
        """Finalize per-frame state. Called once per frame after events."""
        self._device.end_frame()

    def process_event(self, event) -> None:
        """Process one backend event into internal state."""
        self._device.process_event(event)

    # ------------------------------------------------------------------ queries
    def key_down(self, key: Key) -> bool:
        """Return True if the key is held this frame."""
        return self._device.key_down(key)

    def key_pressed(self, key: Key) -> bool:
        """Return True if the key transitioned to down this frame."""
        return self._device.key_pressed(key)

    def key_released(self, key: Key) -> bool:
        """Return True if the key transitioned to up this frame."""
        return self._device.key_released(key)

    def mouse_button_down(self, button: MouseButton) -> bool:
        """Return True if the mouse button is held this frame."""
        return self._device.mouse_button_down(button)

    def mouse_button_pressed(self, button: MouseButton) -> bool:
        """Return True if the mouse button transitioned to down this frame."""
        return self._device.mouse_button_pressed(button)

    def mouse_button_released(self, button: MouseButton) -> bool:
        """Return True if the mouse button transitioned to up this frame."""
        return self._device.mouse_button_released(button)

    def mouse_position(self) -> tuple[float, float]:
        """Return the current mouse position (x, y)."""
        return self._device.mouse_position()

    def mouse_delta(self) -> tuple[float, float]:
        """Return the mouse movement delta (dx, dy) this frame."""
        return self._device.mouse_delta()

    def mouse_scroll(self) -> tuple[float, float]:
        """Return the mouse scroll delta (x, y) this frame."""
        return self._device.mouse_scroll()

    def snapshot(self) -> InputState:
        """Return a complete input snapshot for the current frame."""
        return self._device.snapshot()


__all__ = ["Input"]
