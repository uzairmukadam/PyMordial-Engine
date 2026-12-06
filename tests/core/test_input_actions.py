"""Focused tests for the semantic Input Action layer (``engine.input.action_map``).

These tests drive the action layer with deterministic synthetic raw input, so no
physical keyboard, mouse, or controller is required. They verify the semantic
contract only: BUTTON transitions, AXIS_1D/AXIS_2D values, multi-binding
aggregation, device policies, and device-agnostic consumption.
"""

from __future__ import annotations

import pygame
import pytest

from engine.input import (
    ActionMap,
    ActionType,
    Axis1DBinding,
    Axis2DBinding,
    DeviceClass,
    InputActions,
    InputManager,
    parse_control,
)
from engine.input.codes import GamepadAxis, GamepadButton, Key, MouseButton


class FakeRawInput:
    """Deterministic raw input source implementing the RawInputSource protocol."""

    def __init__(self) -> None:
        self.mouse_delta = (0, 0)
        self._keys_down: set[int] = set()
        self._keys_pressed: set[int] = set()
        self._keys_released: set[int] = set()
        self._mouse_down: set[int] = set()
        self._mouse_pressed: set[int] = set()
        self._mouse_released: set[int] = set()
        self._pad_down: set[int] = set()
        self._pad_pressed: set[int] = set()
        self._pad_released: set[int] = set()
        self._pad_axes: dict[int, float] = {}

    def begin_frame(self) -> None:
        self._keys_pressed.clear()
        self._keys_released.clear()
        self._mouse_pressed.clear()
        self._mouse_released.clear()
        self._pad_pressed.clear()
        self._pad_released.clear()
        self.mouse_delta = (0, 0)

    def press_key(self, key: int) -> None:
        self._keys_down.add(key)
        self._keys_pressed.add(key)

    def release_key(self, key: int) -> None:
        self._keys_down.discard(key)
        self._keys_released.add(key)

    def press_pad(self, button: int) -> None:
        self._pad_down.add(button)
        self._pad_pressed.add(button)

    def release_pad(self, button: int) -> None:
        self._pad_down.discard(button)
        self._pad_released.add(button)

    def set_pad_axis(self, axis: int, value: float) -> None:
        self._pad_axes[axis] = value

    # RawInputSource protocol
    def is_key_down(self, key: int) -> bool:
        return key in self._keys_down

    def is_key_pressed(self, key: int) -> bool:
        return key in self._keys_pressed

    def is_key_released(self, key: int) -> bool:
        return key in self._keys_released

    def is_mouse_down(self, button: int) -> bool:
        return button in self._mouse_down

    def is_mouse_pressed(self, button: int) -> bool:
        return button in self._mouse_pressed

    def is_mouse_released(self, button: int) -> bool:
        return button in self._mouse_released

    def is_gamepad_down(self, button: int) -> bool:
        return button in self._pad_down

    def is_gamepad_pressed(self, button: int) -> bool:
        return button in self._pad_pressed

    def is_gamepad_released(self, button: int) -> bool:
        return button in self._pad_released

    def get_gamepad_axis(self, axis: int) -> float:
        return self._pad_axes.get(axis, 0.0)


def _make_actions(raw: FakeRawInput) -> InputActions:
    """Build the example action map from the prompt (move/look/jump)."""
    amap = ActionMap()
    amap.define_axis_2d("move", normalize=True)
    amap.bind("move", Axis2DBinding.digital("keyboard.d", "keyboard.a", "keyboard.w", "keyboard.s"))
    amap.bind("move", Axis2DBinding.left_stick(invert_y=True))

    amap.define_axis_2d("look")
    amap.bind("look", Axis2DBinding.mouse_delta())
    amap.bind("look", Axis2DBinding.right_stick(invert_y=True))

    amap.define_button("jump")
    amap.bind_button("jump", "keyboard.space")
    amap.bind_button("jump", "gamepad.button_south")

    return InputActions(raw, amap)


# ---------------------------------------------------------------------------
# 1. BUTTON transitions: released -> pressed -> held -> released
# ---------------------------------------------------------------------------


def test_button_transitions() -> None:
    raw = FakeRawInput()
    actions = _make_actions(raw)

    # Frame 0: nothing pressed.
    actions.update()
    assert actions.pressed("jump") is False
    assert actions.held("jump") is False
    assert actions.released("jump") is False

    # Frame 1: key goes down -> pressed + held.
    raw.begin_frame()
    raw.press_key(int(Key.SPACE))
    actions.update()
    assert actions.pressed("jump") is True
    assert actions.held("jump") is True
    assert actions.released("jump") is False

    # Frame 2: still down -> held only (no repeat press).
    raw.begin_frame()
    actions.update()
    assert actions.pressed("jump") is False
    assert actions.held("jump") is True
    assert actions.released("jump") is False

    # Frame 3: key up -> released, not held.
    raw.begin_frame()
    raw.release_key(int(Key.SPACE))
    actions.update()
    assert actions.pressed("jump") is False
    assert actions.held("jump") is False
    assert actions.released("jump") is True


# ---------------------------------------------------------------------------
# 2. AXIS_1D values
# ---------------------------------------------------------------------------


def test_axis_1d_digital_and_analog() -> None:
    raw = FakeRawInput()
    amap = ActionMap()
    amap.define_axis_1d("throttle")
    amap.bind("throttle", Axis1DBinding.digital("keyboard.w", "keyboard.s"))
    amap.bind("throttle", Axis1DBinding.axis("gamepad.left_stick_y", invert=True, deadzone=0.15))
    actions = InputActions(raw, amap)

    actions.update()
    assert actions.value("throttle") == pytest.approx(0.0)

    raw.begin_frame()
    raw.press_key(int(Key.W))
    actions.update()
    assert actions.value("throttle") == pytest.approx(1.0)

    raw.begin_frame()
    raw.release_key(int(Key.W))
    raw.press_key(int(Key.S))
    actions.update()
    assert actions.value("throttle") == pytest.approx(-1.0)

    # Analog stick: raw -1.0 (invert -> +1.0), deadzone rescales to full range.
    raw.begin_frame()
    raw.release_key(int(Key.S))
    raw.set_pad_axis(int(GamepadAxis.LEFT_STICK_Y), -1.0)
    actions.update()
    assert actions.value("throttle") == pytest.approx(1.0, abs=1e-6)

    # Inside the deadzone reads as zero.
    raw.begin_frame()
    raw.set_pad_axis(int(GamepadAxis.LEFT_STICK_Y), -0.1)
    actions.update()
    assert actions.value("throttle") == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# 3. AXIS_2D values
# ---------------------------------------------------------------------------


def test_axis_2d_digital_cross() -> None:
    raw = FakeRawInput()
    actions = _make_actions(raw)

    raw.begin_frame()
    raw.press_key(int(Key.W))
    raw.press_key(int(Key.D))
    actions.update()
    x, y = actions.value("move")
    # Diagonal is normalized to unit length.
    assert x == pytest.approx(0.70710678)
    assert y == pytest.approx(0.70710678)
    assert (x * x + y * y) == pytest.approx(1.0)


def test_axis_2d_mouse_delta() -> None:
    raw = FakeRawInput()
    actions = _make_actions(raw)

    raw.begin_frame()
    raw.mouse_delta = (12, -7)
    actions.update()
    x, y = actions.value("look")
    assert x == pytest.approx(12.0)
    assert y == pytest.approx(-7.0)


# ---------------------------------------------------------------------------
# 4. Multiple bindings feed the same semantic action
# ---------------------------------------------------------------------------


def test_multiple_bindings_feed_one_action() -> None:
    raw = FakeRawInput()
    actions = _make_actions(raw)

    # Keyboard contributes.
    raw.begin_frame()
    raw.press_key(int(Key.W))
    actions.update()
    assert actions.value("move")[1] == pytest.approx(1.0)

    # Gamepad left stick contributes to the same action (invert_y: up = +1).
    raw.begin_frame()
    raw.release_key(int(Key.W))
    raw.set_pad_axis(int(GamepadAxis.LEFT_STICK_Y), -1.0)
    actions.update()
    assert actions.value("move")[1] == pytest.approx(1.0)

    # Both at once sum (clamped/normalized) rather than replacing each other.
    raw.begin_frame()
    raw.press_key(int(Key.W))
    actions.update()
    x, y = actions.value("move")
    assert y == pytest.approx(1.0)  # normalized: (0, 2) -> (0, 1)


# ---------------------------------------------------------------------------
# 5 & 6. Device policies: disabled classes do not contribute; re-enabling restores
# ---------------------------------------------------------------------------


def test_disabled_device_class_does_not_contribute() -> None:
    raw = FakeRawInput()
    actions = _make_actions(raw)

    actions.set_device_enabled(DeviceClass.KEYBOARD_MOUSE, False)

    raw.begin_frame()
    raw.press_key(int(Key.W))
    raw.press_key(int(Key.SPACE))
    actions.update()
    assert actions.value("move") == (0.0, 0.0)
    assert actions.pressed("jump") is False
    assert actions.held("jump") is False

    # Gamepad still works while keyboard/mouse is disabled.
    raw.begin_frame()
    raw.release_key(int(Key.W))
    raw.release_key(int(Key.SPACE))
    raw.press_pad(int(GamepadButton.A))
    actions.update()
    assert actions.pressed("jump") is True


def test_reenabling_device_restores_contribution() -> None:
    raw = FakeRawInput()
    actions = _make_actions(raw)

    actions.set_device_enabled(DeviceClass.GAMEPAD, False)
    raw.begin_frame()
    raw.press_pad(int(GamepadButton.A))
    actions.update()
    assert actions.held("jump") is False

    actions.set_device_enabled(DeviceClass.GAMEPAD, True)
    raw.begin_frame()
    actions.update()
    assert actions.held("jump") is True


# ---------------------------------------------------------------------------
# 7. Consumers do not depend on the originating device
# ---------------------------------------------------------------------------


def test_action_is_device_agnostic() -> None:
    raw = FakeRawInput()
    actions = _make_actions(raw)

    # Same semantic query, two different physical devices.
    raw.begin_frame()
    raw.press_key(int(Key.SPACE))
    actions.update()
    assert actions.pressed("jump") is True

    raw.begin_frame()
    raw.release_key(int(Key.SPACE))
    raw.press_pad(int(GamepadButton.A))
    actions.update()
    assert actions.pressed("jump") is True


# ---------------------------------------------------------------------------
# 8. Existing raw input behavior is not broken
# ---------------------------------------------------------------------------


def test_raw_input_manager_still_works() -> None:
    im = InputManager(register_defaults=True)
    im.begin_frame()
    im.process_event(pygame.event.Event(pygame.KEYDOWN, key=int(Key.W)))
    im.update_axes()
    assert im.is_key_down(Key.W) is True
    assert im.get_axis("move_forward") == pytest.approx(1.0)

    # The new raw accessor used by the action layer.
    im.process_event(pygame.event.Event(pygame.JOYAXISMOTION, axis=int(GamepadAxis.LEFT_STICK_X), value=32767))
    im.update_axes()
    assert im.get_gamepad_axis(GamepadAxis.LEFT_STICK_X) == pytest.approx(1.0, abs=1e-3)


def test_action_layer_over_real_input_manager() -> None:
    """The action layer consumes a real InputManager through the same protocol."""
    im = InputManager(register_defaults=True)
    amap = ActionMap()
    amap.define_button("jump")
    amap.bind_button("jump", "keyboard.space")
    actions = InputActions(im, amap)

    im.begin_frame()
    im.process_event(pygame.event.Event(pygame.KEYDOWN, key=int(Key.SPACE)))
    im.update_axes()
    actions.update()
    assert actions.pressed("jump") is True

    im.begin_frame()
    im.update_axes()
    actions.update()
    assert actions.held("jump") is True
    assert actions.pressed("jump") is False


# -------------------------------------------------------------------
# -------------------------------------------------------------------
# Identifier parsing
# ---------------------------------------------------------------------------


def test_parse_control_identifiers() -> None:
    assert parse_control("keyboard.w").code == int(Key.W)
    assert parse_control("keyboard.space").code == int(Key.SPACE)
    assert parse_control("keyboard.left_shift").code == int(Key.LSHIFT)
    assert parse_control("mouse.left").code == int(MouseButton.LEFT)
    assert parse_control("mouse.delta_x").component == "delta_x"
    assert parse_control("gamepad.left_stick_x").code == int(GamepadAxis.LEFT_STICK_X)
    assert parse_control("gamepad.button_south").code == int(GamepadButton.A)

    with pytest.raises(ValueError):
        parse_control("keyboard.not_a_key")
    with pytest.raises(ValueError):
        parse_control("nonsense")


def test_action_type_enum() -> None:
    assert ActionType.BUTTON.value == "button"
    assert ActionType.AXIS_1D.value == "axis_1d"
    assert ActionType.AXIS_2D.value == "axis_2d"
