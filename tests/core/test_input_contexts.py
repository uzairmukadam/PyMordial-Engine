"""Focused tests for semantic action contexts, priority, and consumption.

Uses a synthetic raw input source so no physical devices are required.
"""

from __future__ import annotations

import pytest

from engine.input import (
    ActionContext,
    ActionContextStack,
    ActionMap,
    Axis1DBinding,
    Axis2DBinding,
    DeviceClass,
    InputActions,
)
from engine.input.codes import GamepadAxis, Key


class FakeRawInput:
    """Minimal RawInputSource for context tests."""

    def __init__(self) -> None:
        self._keys: set[int] = set()
        self._keys_pressed: set[int] = set()
        self._keys_released: set[int] = set()
        self._pad: set[int] = set()
        self._pad_pressed: set[int] = set()
        self._pad_released: set[int] = set()
        self._pad_axes: dict[int, float] = {}
        self.mouse_delta = (0, 0)
        self.is_mouse_grabbed = True

    def begin_frame(self) -> None:
        self._keys_pressed.clear()
        self._keys_released.clear()
        self._pad_pressed.clear()
        self._pad_released.clear()
        self.mouse_delta = (0, 0)

    def press_key(self, key: int) -> None:
        self._keys.add(key)
        self._keys_pressed.add(key)

    def release_key(self, key: int) -> None:
        self._keys.discard(key)
        self._keys_released.add(key)

    def press_pad(self, button: int) -> None:
        self._pad.add(button)
        self._pad_pressed.add(button)

    def release_pad(self, button: int) -> None:
        self._pad.discard(button)
        self._pad_released.add(button)

    def set_pad_axis(self, axis: int, value: float) -> None:
        self._pad_axes[axis] = value

    def is_key_down(self, key: int) -> bool:
        return key in self._keys

    def is_key_pressed(self, key: int) -> bool:
        return key in self._keys_pressed

    def is_key_released(self, key: int) -> bool:
        return key in self._keys_released

    def is_mouse_down(self, button: int) -> bool:
        return False

    def is_mouse_pressed(self, button: int) -> bool:
        return False

    def is_mouse_released(self, button: int) -> bool:
        return False

    def is_gamepad_down(self, button: int) -> bool:
        return button in self._pad

    def is_gamepad_pressed(self, button: int) -> bool:
        return button in self._pad_pressed

    def is_gamepad_released(self, button: int) -> bool:
        return button in self._pad_released

    def get_gamepad_axis(self, axis: int) -> float:
        return self._pad_axes.get(axis, 0.0)


def _jump_context(name: str, priority: int, *, consume: bool = True) -> ActionContext:
    amap = ActionMap()
    amap.define_button("jump", consume=consume)
    amap.bind_button("jump", "keyboard.space")
    return ActionContext(name, priority=priority, action_map=amap)


def test_disabled_context_contributes_nothing() -> None:
    raw = FakeRawInput()
    actions = InputActions(raw)
    ctx = _jump_context("gameplay", 0)
    ctx.enabled = False
    actions.add_context(ctx)

    raw.begin_frame()
    raw.press_key(int(Key.SPACE))
    actions.update()
    assert actions.held("jump") is False


def test_enabled_context_works() -> None:
    raw = FakeRawInput()
    actions = InputActions(raw)
    actions.add_context(_jump_context("gameplay", 0))

    raw.begin_frame()
    raw.press_key(int(Key.SPACE))
    actions.update()
    assert actions.held("jump") is True


def test_higher_priority_context_wins_with_consumption() -> None:
    raw = FakeRawInput()
    actions = InputActions(raw)

    # Lower-priority gameplay context also binds Space to "jump".
    actions.add_context(_jump_context("gameplay", 0))

    # Higher-priority UI context consumes Space for "confirm".
    ui_map = ActionMap()
    ui_map.define_button("confirm", consume=True)
    ui_map.bind_button("confirm", "keyboard.space")
    actions.add_context(ActionContext("ui", priority=10, action_map=ui_map))

    raw.begin_frame()
    raw.press_key(int(Key.SPACE))
    actions.update()

    assert actions.held("confirm") is True
    # The consumed control must not also trigger the lower-priority action.
    assert actions.held("jump") is False


def test_lower_priority_resumes_when_higher_disabled() -> None:
    raw = FakeRawInput()
    actions = InputActions(raw)
    actions.add_context(_jump_context("gameplay", 0))

    ui_map = ActionMap()
    ui_map.define_button("confirm", consume=True)
    ui_map.bind_button("confirm", "keyboard.space")
    ui_ctx = ActionContext("ui", priority=10, action_map=ui_map)
    actions.add_context(ui_ctx)

    raw.begin_frame()
    raw.press_key(int(Key.SPACE))
    actions.update()
    assert actions.held("jump") is False

    # Disable the higher-priority context; the lower one resumes.
    ui_ctx.enabled = False
    raw.begin_frame()
    actions.update()
    assert actions.held("jump") is True


def test_unrelated_controls_continue_functioning() -> None:
    raw = FakeRawInput()
    actions = InputActions(raw)

    gameplay = ActionMap()
    gameplay.define_button("jump", consume=True)
    gameplay.bind_button("jump", "keyboard.space")
    gameplay.define_axis_1d("throttle")
    gameplay.bind("throttle", Axis1DBinding.digital("keyboard.w", "keyboard.s"))
    actions.add_context(ActionContext("gameplay", priority=0, action_map=gameplay))

    ui_map = ActionMap()
    ui_map.define_button("confirm", consume=True)
    ui_map.bind_button("confirm", "keyboard.space")
    actions.add_context(ActionContext("ui", priority=10, action_map=ui_map))

    raw.begin_frame()
    raw.press_key(int(Key.SPACE))
    raw.press_key(int(Key.W))
    actions.update()

    # Space is consumed by UI, but W is unrelated and still drives throttle.
    assert actions.held("confirm") is True
    assert actions.held("jump") is False
    assert actions.value("throttle") == pytest.approx(1.0)


def test_context_stack_orders_by_priority() -> None:
    stack = ActionContextStack()
    stack.add(ActionContext("low", priority=0))
    stack.add(ActionContext("high", priority=100))
    stack.add(ActionContext("mid", priority=50))
    assert [c.name for c in stack] == ["high", "mid", "low"]


def test_device_policy_disables_gamepad_bindings() -> None:
    raw = FakeRawInput()
    actions = InputActions(raw)
    amap = ActionMap()
    amap.define_axis_2d("move")
    amap.bind("move", Axis2DBinding.left_stick())
    actions.add_context(ActionContext("gameplay", priority=0, action_map=amap))

    raw.begin_frame()
    raw.set_pad_axis(int(GamepadAxis.LEFT_STICK_X), 1.0)
    actions.update()
    assert actions.value("move")[0] == pytest.approx(1.0)

    actions.set_device_enabled(DeviceClass.GAMEPAD, False)
    raw.begin_frame()
    raw.set_pad_axis(int(GamepadAxis.LEFT_STICK_X), 1.0)
    actions.update()
    assert actions.value("move") == pytest.approx((0.0, 0.0))
