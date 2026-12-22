"""Pygame input provider.

Translates pygame events into PyMordial input concepts. All pygame objects
remain private to this module; higher layers hold an InputDevice and opaque
PyMordial key/button identifiers only.
"""

from __future__ import annotations

from typing import Optional

import pygame

from engine.graphics.device import (
    DisplayConfig,
    DisplayMetrics,
    WindowPresenter,
    compute_render_size,
)
from engine.input.device import InputDevice, InputDeviceError
from engine.input.types import (
    GamepadAxis,
    GamepadButton,
    GamepadDeviceInfo,
    GamepadState,
    Key,
    KeyEvent,
    MouseButton,
    MouseButtonEvent,
    MouseMotionEvent,
    MouseWheelEvent,
)

# --------------------------------------------------------------------------- #
# Pygame -> PyMordial key mapping
# --------------------------------------------------------------------------- #

_PYGAME_TO_KEY = {
    pygame.K_a: Key.A,
    pygame.K_b: Key.B,
    pygame.K_c: Key.C,
    pygame.K_d: Key.D,
    pygame.K_e: Key.E,
    pygame.K_f: Key.F,
    pygame.K_g: Key.G,
    pygame.K_h: Key.H,
    pygame.K_i: Key.I,
    pygame.K_j: Key.J,
    pygame.K_k: Key.K,
    pygame.K_l: Key.L,
    pygame.K_m: Key.M,
    pygame.K_n: Key.N,
    pygame.K_o: Key.O,
    pygame.K_p: Key.P,
    pygame.K_q: Key.Q,
    pygame.K_r: Key.R,
    pygame.K_s: Key.S,
    pygame.K_t: Key.T,
    pygame.K_u: Key.U,
    pygame.K_v: Key.V,
    pygame.K_w: Key.W,
    pygame.K_x: Key.X,
    pygame.K_y: Key.Y,
    pygame.K_z: Key.Z,
    pygame.K_0: Key.KEY_0,
    pygame.K_1: Key.KEY_1,
    pygame.K_2: Key.KEY_2,
    pygame.K_3: Key.KEY_3,
    pygame.K_4: Key.KEY_4,
    pygame.K_5: Key.KEY_5,
    pygame.K_6: Key.KEY_6,
    pygame.K_7: Key.KEY_7,
    pygame.K_8: Key.KEY_8,
    pygame.K_9: Key.KEY_9,
    pygame.K_RETURN: Key.RETURN,
    pygame.K_ESCAPE: Key.ESCAPE,
    pygame.K_BACKSPACE: Key.BACKSPACE,
    pygame.K_TAB: Key.TAB,
    pygame.K_SPACE: Key.SPACE,
    pygame.K_MINUS: Key.MINUS,
    pygame.K_EQUALS: Key.EQUALS,
    pygame.K_LEFTBRACKET: Key.LEFTBRACKET,
    pygame.K_RIGHTBRACKET: Key.RIGHTBRACKET,
    pygame.K_BACKSLASH: Key.BACKSLASH,
    pygame.K_SEMICOLON: Key.SEMICOLON,
    pygame.K_QUOTE: Key.APOSTROPHE,
    pygame.K_BACKQUOTE: Key.GRAVE,
    pygame.K_COMMA: Key.COMMA,
    pygame.K_PERIOD: Key.PERIOD,
    pygame.K_SLASH: Key.SLASH,
    pygame.K_CAPSLOCK: Key.CAPSLOCK,
    pygame.K_F1: Key.F1,
    pygame.K_F2: Key.F2,
    pygame.K_F3: Key.F3,
    pygame.K_F4: Key.F4,
    pygame.K_F5: Key.F5,
    pygame.K_F6: Key.F6,
    pygame.K_F7: Key.F7,
    pygame.K_F8: Key.F8,
    pygame.K_F9: Key.F9,
    pygame.K_F10: Key.F10,
    pygame.K_F11: Key.F11,
    pygame.K_F12: Key.F12,
    pygame.K_PRINT: Key.PRINTSCREEN,
    pygame.K_SCROLLLOCK: Key.SCROLLLOCK,
    pygame.K_PAUSE: Key.PAUSE,
    pygame.K_INSERT: Key.INSERT,
    pygame.K_HOME: Key.HOME,
    pygame.K_PAGEUP: Key.PAGEUP,
    pygame.K_DELETE: Key.DELETE,
    pygame.K_END: Key.END,
    pygame.K_PAGEDOWN: Key.PAGEDOWN,
    pygame.K_RIGHT: Key.RIGHT,
    pygame.K_LEFT: Key.LEFT,
    pygame.K_DOWN: Key.DOWN,
    pygame.K_UP: Key.UP,
    pygame.K_NUMLOCK: Key.NUMLOCKCLEAR,
    pygame.K_KP_DIVIDE: Key.KP_DIVIDE,
    pygame.K_KP_MULTIPLY: Key.KP_MULTIPLY,
    pygame.K_KP_MINUS: Key.KP_MINUS,
    pygame.K_KP_PLUS: Key.KP_PLUS,
    pygame.K_KP_ENTER: Key.KP_ENTER,
    pygame.K_KP_1: Key.KP_1,
    pygame.K_KP_2: Key.KP_2,
    pygame.K_KP_3: Key.KP_3,
    pygame.K_KP_4: Key.KP_4,
    pygame.K_KP_5: Key.KP_5,
    pygame.K_KP_6: Key.KP_6,
    pygame.K_KP_7: Key.KP_7,
    pygame.K_KP_8: Key.KP_8,
    pygame.K_KP_9: Key.KP_9,
    pygame.K_KP_0: Key.KP_0,
    pygame.K_KP_PERIOD: Key.KP_PERIOD,
    pygame.K_LCTRL: Key.LCTRL,
    pygame.K_LSHIFT: Key.LSHIFT,
    pygame.K_LALT: Key.LALT,
    pygame.K_LGUI: Key.LGUI,
    pygame.K_RCTRL: Key.RCTRL,
    pygame.K_RSHIFT: Key.RSHIFT,
    pygame.K_RALT: Key.RALT,
    pygame.K_RGUI: Key.RGUI,
}

_PYGAME_TO_MOUSE_BUTTON = {
    pygame.BUTTON_LEFT: MouseButton.LEFT,
    pygame.BUTTON_RIGHT: MouseButton.RIGHT,
    pygame.BUTTON_MIDDLE: MouseButton.MIDDLE,
    pygame.BUTTON_X1: MouseButton.X1,
    pygame.BUTTON_X2: MouseButton.X2,
}

_PYGAME_TO_GAMEPAD_BUTTON = {
    0: GamepadButton.SOUTH,
    1: GamepadButton.EAST,
    2: GamepadButton.WEST,
    3: GamepadButton.NORTH,
    4: GamepadButton.LEFT_BUMPER,
    5: GamepadButton.RIGHT_BUMPER,
    6: GamepadButton.SELECT,
    7: GamepadButton.START,
    8: GamepadButton.LEFT_STICK,
    9: GamepadButton.RIGHT_STICK,
}

_PYGAME_TO_GAMEPAD_AXIS = {
    0: GamepadAxis.LEFT_X,
    1: GamepadAxis.LEFT_Y,
    2: GamepadAxis.RIGHT_X,
    3: GamepadAxis.RIGHT_Y,
    4: GamepadAxis.LEFT_TRIGGER,
    5: GamepadAxis.RIGHT_TRIGGER,
}

# Resizable OpenGL window owned by the input backend.
_DISPLAY_FLAGS = pygame.DOUBLEBUF | pygame.OPENGL | getattr(pygame, "RESIZABLE", 0)


class PygameWindowPresenter:
    """Window presenter for the pygame-owned window.

    Performs buffer swapping via ``pygame.display.flip()`` for the window
    created and owned by the pygame input backend.

    ``resize_window`` and ``apply_display_config`` are optional extensions of
    the ``WindowPresenter`` protocol implemented here so the testbed can
    resize the pygame-owned window at runtime.
    """

    def __init__(self) -> None:
        self._generation = 0

    def present(self) -> None:
        """Present the completed frame to the visible pygame window."""
        pygame.display.flip()

    def resize_window(self, width: int, height: int) -> None:
        """Request the pygame backend resize the window/drawable.

        Non-positive dimensions are ignored.
        """
        if width <= 0 or height <= 0:
            return
        pygame.display.set_mode((width, height), _DISPLAY_FLAGS)

    def apply_display_config(self, config: DisplayConfig) -> DisplayMetrics:
        """Apply a display configuration and return resolved metrics.

        Resizes the pygame display surface, applies vsync/swap interval, and
        reports the actual drawable size, refresh rate, and monotonic
        generation.
        """
        flags = _DISPLAY_FLAGS
        pygame.display.set_mode((config.window_width, config.window_height), flags)

        if config.vsync:
            try:
                pygame.display.set_swap_interval(1)
            except Exception:
                pass
        else:
            try:
                pygame.display.set_swap_interval(0)
            except Exception:
                pass

        requested = (int(config.window_width), int(config.window_height))
        surface = pygame.display.get_surface()
        surface_size: tuple[int, int] | None = None
        if surface is not None:
            surface_size = surface.get_size()
        # On pygame-ce's OPENGL displays the cached surface size can be stale
        # after a window resize; the SDL window size is authoritative. Trust
        # the surface when it already matches the requested config (e.g.
        # mocked displays), otherwise prefer the live SDL window size.
        win_size: tuple[int, int] | None = None
        try:
            win_w, win_h = pygame.display.get_window_size()
            if win_w > 0 and win_h > 0:
                win_size = (int(win_w), int(win_h))
        except Exception:
            pass
        if surface_size == requested:
            drawable_w, drawable_h = surface_size
        elif win_size is not None:
            drawable_w, drawable_h = win_size
        elif surface_size is not None:
            drawable_w, drawable_h = surface_size
        else:
            drawable_w, drawable_h = requested

        try:
            refresh_hz = float(pygame.display.get_current_refresh_rate())
        except Exception:
            refresh_hz = 0.0

        scale = config.scaling.scale if config.scaling else 1.0
        render_w, render_h = compute_render_size(drawable_w, drawable_h, scale)

        self._generation += 1
        return DisplayMetrics(
            window_size=(drawable_w, drawable_h),
            drawable_size=(drawable_w, drawable_h),
            render_size=(render_w, render_h),
            dpi_scale=1.0,
            active_refresh_hz=refresh_hz,
            active_color_space=config.color_space,
            generation=self._generation,
        )


class PygameInputDevice(InputDevice):
    """Pygame-based input device."""

    __slots__ = (
        "_started",
        "_keys_down",
        "_keys_pressed",
        "_keys_released",
        "_mouse_buttons_down",
        "_mouse_buttons_pressed",
        "_mouse_buttons_released",
        "_mouse_x",
        "_mouse_y",
        "_mouse_dx",
        "_mouse_dy",
        "_mouse_scroll_x",
        "_mouse_scroll_y",
        "_quit_requested",
        "_mouse_capture_requested",
        "_window_focused",
        "_discard_next_mouse_motion",
        "_gamepads",
        "_gamepad_buttons_down",
        "_gamepad_buttons_pressed",
        "_gamepad_buttons_released",
        "_gamepad_axes",
        "_pending_resize",
        "_presenter",
    )

    def __init__(self) -> None:
        self._started = False
        self._keys_down: set[Key] = set()
        self._keys_pressed: set[Key] = set()
        self._keys_released: set[Key] = set()
        self._mouse_buttons_down: set[MouseButton] = set()
        self._mouse_buttons_pressed: set[MouseButton] = set()
        self._mouse_buttons_released: set[MouseButton] = set()
        self._mouse_x = 0.0
        self._mouse_y = 0.0
        self._mouse_dx = 0.0
        self._mouse_dy = 0.0
        self._mouse_scroll_x = 0.0
        self._mouse_scroll_y = 0.0
        self._quit_requested = False
        self._mouse_capture_requested = False
        self._window_focused = True
        self._discard_next_mouse_motion = False
        self._gamepads: dict[int, object] = {}
        self._gamepad_buttons_down: dict[int, set[GamepadButton]] = {}
        self._gamepad_buttons_pressed: dict[int, set[GamepadButton]] = {}
        self._gamepad_buttons_released: dict[int, set[GamepadButton]] = {}
        self._gamepad_axes: dict[int, dict[GamepadAxis, float]] = {}
        self._pending_resize: Optional[tuple[int, int]] = None
        self._presenter: Optional[PygameWindowPresenter] = None

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._started:
            return
        try:
            pygame.display.init()
            pygame.joystick.init()
            if pygame.display.get_surface() is None:
                pygame.display.set_mode((1280, 720), _DISPLAY_FLAGS)
            pygame.display.set_caption("PyMordial Playability Testbed")
        except Exception as exc:
            raise InputDeviceError(f"Failed to initialize input backend: {exc}") from exc
        for index in range(pygame.joystick.get_count()):
            joystick = pygame.joystick.Joystick(index)
            joystick.init()
            device_id = joystick.get_instance_id()
            self._gamepads[device_id] = joystick
            self._gamepad_buttons_down.setdefault(device_id, set())
            self._gamepad_buttons_pressed.setdefault(device_id, set())
            self._gamepad_buttons_released.setdefault(device_id, set())
            self._gamepad_axes.setdefault(device_id, {})
        self._window_focused = True
        self._discard_next_mouse_motion = False
        self._started = True
        if self._mouse_capture_requested:
            self._apply_mouse_capture(True)

    def shutdown(self) -> None:
        if not self._started:
            return
        self._apply_mouse_capture(False)
        self._mouse_capture_requested = False
        self._window_focused = False
        self._discard_next_mouse_motion = False
        self._keys_down.clear()
        self._keys_pressed.clear()
        self._keys_released.clear()
        self._mouse_buttons_down.clear()
        self._mouse_buttons_pressed.clear()
        self._mouse_buttons_released.clear()
        self._mouse_x = 0.0
        self._mouse_y = 0.0
        self._mouse_dx = 0.0
        self._mouse_dy = 0.0
        self._mouse_scroll_x = 0.0
        self._mouse_scroll_y = 0.0
        self._quit_requested = False
        self._gamepads.clear()
        self._gamepad_buttons_down.clear()
        self._gamepad_buttons_pressed.clear()
        self._gamepad_buttons_released.clear()
        self._gamepad_axes.clear()
        self._started = False

    # ------------------------------------------------------------------ frame
    def begin_frame(self) -> None:
        self._keys_pressed.clear()
        self._keys_released.clear()
        self._mouse_buttons_pressed.clear()
        self._mouse_buttons_released.clear()
        self._mouse_dx = 0.0
        self._mouse_dy = 0.0
        self._mouse_scroll_x = 0.0
        self._mouse_scroll_y = 0.0
        for sets in self._gamepad_buttons_pressed.values():
            sets.clear()
        for sets in self._gamepad_buttons_released.values():
            sets.clear()

    def poll_events(self) -> tuple[object, ...]:
        """Drain pygame's event queue for the Runtime's input frame."""
        return tuple(pygame.event.get())

    def end_frame(self) -> None:
        # Nothing to finalize; transient state is reset at begin_frame.
        return None

    # ------------------------------------------------------------------ event processing
    def process_event(self, event) -> None:
        if not self._started:
            return
        etype = event.type
        if etype == pygame.QUIT:
            self._quit_requested = True
        elif etype == pygame.KEYDOWN:
            key = _PYGAME_TO_KEY.get(event.key)
            if key is not None:
                self._keys_down.add(key)
                self._keys_pressed.add(key)
                self._keys_released.discard(key)
        elif etype == pygame.KEYUP:
            key = _PYGAME_TO_KEY.get(event.key)
            if key is not None:
                self._keys_down.discard(key)
                self._keys_pressed.discard(key)
                self._keys_released.add(key)
        elif etype == pygame.MOUSEBUTTONDOWN:
            button = _PYGAME_TO_MOUSE_BUTTON.get(event.button)
            if button is not None:
                self._mouse_buttons_down.add(button)
                self._mouse_buttons_pressed.add(button)
                self._mouse_buttons_released.discard(button)
        elif etype == pygame.MOUSEBUTTONUP:
            button = _PYGAME_TO_MOUSE_BUTTON.get(event.button)
            if button is not None:
                self._mouse_buttons_down.discard(button)
                self._mouse_buttons_pressed.discard(button)
                self._mouse_buttons_released.add(button)
        elif etype == pygame.MOUSEMOTION:
            self._mouse_x = float(event.pos[0])
            self._mouse_y = float(event.pos[1])
            if not self._window_focused:
                return
            if self._discard_next_mouse_motion:
                self._discard_next_mouse_motion = False
                return
            self._mouse_dx += float(event.rel[0])
            self._mouse_dy += float(event.rel[1])
        elif etype in (
            getattr(pygame, "WINDOWFOCUSLOST", -1),
            getattr(pygame, "WINDOWMINIMIZED", -1),
        ):
            self._window_focused = False
            self._keys_down.clear()
            self._keys_pressed.clear()
            self._mouse_buttons_down.clear()
            self._mouse_buttons_pressed.clear()
            self._mouse_dx = 0.0
            self._mouse_dy = 0.0
            self._mouse_scroll_x = 0.0
            self._mouse_scroll_y = 0.0
            if self._mouse_capture_requested:
                self._apply_mouse_capture(False)
        elif etype in (
            getattr(pygame, "WINDOWFOCUSGAINED", -1),
            getattr(pygame, "WINDOWRESTORED", -1),
        ):
            self._window_focused = True
            self._mouse_dx = 0.0
            self._mouse_dy = 0.0
            self._discard_next_mouse_motion = True
            if self._mouse_capture_requested:
                self._apply_mouse_capture(True)
        elif etype == pygame.MOUSEWHEEL:
            self._mouse_scroll_x += float(event.x)
            self._mouse_scroll_y += float(event.y)
        elif etype == pygame.VIDEORESIZE or etype == getattr(
            pygame, "WINDOWRESIZED", -1
        ):
            w = int(getattr(event, "w", getattr(event, "data1", 0)))
            h = int(getattr(event, "h", getattr(event, "data2", 0)))
            self._pending_resize = (w, h)
        elif etype == pygame.JOYDEVICEADDED:
            joystick = pygame.joystick.Joystick(event.device_index)
            joystick.init()
            device_id = joystick.get_instance_id()
            self._gamepads[device_id] = joystick
            self._gamepad_buttons_down.setdefault(device_id, set())
            self._gamepad_buttons_pressed.setdefault(device_id, set())
            self._gamepad_buttons_released.setdefault(device_id, set())
            self._gamepad_axes.setdefault(device_id, {})
        elif etype == pygame.JOYDEVICEREMOVED:
            device_id = getattr(event, "instance_id", getattr(event, "device_index", -1))
            self._gamepads.pop(device_id, None)
            self._gamepad_buttons_down.pop(device_id, None)
            self._gamepad_buttons_pressed.pop(device_id, None)
            self._gamepad_buttons_released.pop(device_id, None)
            self._gamepad_axes.pop(device_id, None)
        elif etype == pygame.JOYBUTTONDOWN:
            device_id = event.instance_id
            button = _PYGAME_TO_GAMEPAD_BUTTON.get(event.button)
            if button is not None:
                down = self._gamepad_buttons_down.setdefault(device_id, set())
                pressed = self._gamepad_buttons_pressed.setdefault(device_id, set())
                released = self._gamepad_buttons_released.setdefault(device_id, set())
                down.add(button)
                pressed.add(button)
                released.discard(button)
        elif etype == pygame.JOYBUTTONUP:
            device_id = event.instance_id
            button = _PYGAME_TO_GAMEPAD_BUTTON.get(event.button)
            if button is not None:
                down = self._gamepad_buttons_down.setdefault(device_id, set())
                pressed = self._gamepad_buttons_pressed.setdefault(device_id, set())
                released = self._gamepad_buttons_released.setdefault(device_id, set())
                down.discard(button)
                pressed.discard(button)
                released.add(button)
        elif etype == pygame.JOYAXISMOTION:
            device_id = event.instance_id
            axis = _PYGAME_TO_GAMEPAD_AXIS.get(event.axis)
            if axis is not None:
                self._gamepad_axes.setdefault(device_id, {})[axis] = float(event.value)
        elif etype == pygame.JOYHATMOTION:
            device_id = event.instance_id
            down = self._gamepad_buttons_down.setdefault(device_id, set())
            for button in (GamepadButton.DPAD_UP, GamepadButton.DPAD_DOWN,
                           GamepadButton.DPAD_LEFT, GamepadButton.DPAD_RIGHT):
                down.discard(button)
            hx, hy = event.value
            if hy > 0:
                down.add(GamepadButton.DPAD_UP)
            elif hy < 0:
                down.add(GamepadButton.DPAD_DOWN)
            if hx < 0:
                down.add(GamepadButton.DPAD_LEFT)
            elif hx > 0:
                down.add(GamepadButton.DPAD_RIGHT)

    # ------------------------------------------------------------------ state queries
    def key_down(self, key: Key) -> bool:
        return key in self._keys_down

    def key_pressed(self, key: Key) -> bool:
        return key in self._keys_pressed

    def key_released(self, key: Key) -> bool:
        return key in self._keys_released

    def mouse_button_down(self, button: MouseButton) -> bool:
        return button in self._mouse_buttons_down

    def mouse_button_pressed(self, button: MouseButton) -> bool:
        return button in self._mouse_buttons_pressed

    def mouse_button_released(self, button: MouseButton) -> bool:
        return button in self._mouse_buttons_released

    def mouse_position(self) -> tuple[float, float]:
        return (self._mouse_x, self._mouse_y)

    def mouse_delta(self) -> tuple[float, float]:
        return (self._mouse_dx, self._mouse_dy)

    def mouse_scroll(self) -> tuple[float, float]:
        return (self._mouse_scroll_x, self._mouse_scroll_y)

    def set_window_title(self, title: str) -> None:
        pygame.display.set_caption(title)

    def _apply_mouse_capture(self, active: bool) -> None:
        if pygame.display.get_surface() is None:
            return
        pygame.event.set_grab(active)
        pygame.mouse.set_visible(not active)
        if active:
            # Drain any pending relative delta so enabling capture does not jump.
            pygame.mouse.get_rel()

    def set_mouse_captured(self, captured: bool) -> None:
        self._mouse_capture_requested = bool(captured)
        if not self._started:
            return
        if self._mouse_capture_requested and self._window_focused:
            self._mouse_dx = 0.0
            self._mouse_dy = 0.0
            self._discard_next_mouse_motion = True
            self._apply_mouse_capture(True)
        else:
            self._apply_mouse_capture(False)

    @property
    def mouse_captured(self) -> bool:
        return bool(
            self._started
            and self._mouse_capture_requested
            and self._window_focused
        )

    @property
    def presenter(self) -> Optional[PygameWindowPresenter]:
        """Return the window presenter for the pygame-owned window.

        Returns None until the window has been created (start() called).
        The presenter instance is cached so generation state persists across
        calls.
        """
        if not self._started or pygame.display.get_surface() is None:
            return None
        if self._presenter is None:
            self._presenter = PygameWindowPresenter()
        return self._presenter

    # ------------------------------------------------------------------ pending resize
    @property
    def drawable_size(self) -> tuple[int, int]:
        """Return the current drawable size of the window surface."""
        try:
            win_w, win_h = pygame.display.get_window_size()
            if win_w > 0 and win_h > 0:
                return int(win_w), int(win_h)
        except Exception:
            pass
        surface = pygame.display.get_surface()
        if surface is not None:
            return surface.get_size()
        return (1280, 720)

    @property
    def pending_resize(self) -> Optional[tuple[int, int]]:
        """Return the pending resize dimensions, if any, without clearing."""
        return self._pending_resize

    def drain_pending_resize(self) -> Optional[tuple[int, int]]:
        """Return and clear the pending resize dimensions."""
        pending = self._pending_resize
        self._pending_resize = None
        return pending

    @property
    def quit_requested(self) -> bool:
        return self._quit_requested

    def gamepad_devices(self) -> tuple[GamepadDeviceInfo, ...]:
        return tuple(
            GamepadDeviceInfo(device_id=device_id, name=joystick.get_name())
            for device_id, joystick in sorted(self._gamepads.items())
        )

    def gamepad_button_down(self, device_id: int, button: GamepadButton) -> bool:
        return button in self._gamepad_buttons_down.get(device_id, ())

    def gamepad_button_pressed(self, device_id: int, button: GamepadButton) -> bool:
        return button in self._gamepad_buttons_pressed.get(device_id, ())

    def gamepad_button_released(self, device_id: int, button: GamepadButton) -> bool:
        return button in self._gamepad_buttons_released.get(device_id, ())

    def gamepad_axis(self, device_id: int, axis: GamepadAxis) -> float:
        return float(self._gamepad_axes.get(device_id, {}).get(axis, 0.0))

    # ------------------------------------------------------------------ snapshot
    def snapshot(self) -> "InputState":
        from engine.input.types import (
            InputState, KeyboardState, MouseState, KeyState, MouseButtonState,
        )

        keys = {
            key: KeyState(
                key=key,
                down=key in self._keys_down,
                pressed=key in self._keys_pressed,
                released=key in self._keys_released,
            )
            for key in self._keys_down | self._keys_pressed | self._keys_released
        }
        buttons = {
            button: MouseButtonState(
                button=button,
                down=button in self._mouse_buttons_down,
                pressed=button in self._mouse_buttons_pressed,
                released=button in self._mouse_buttons_released,
            )
            for button in (
                self._mouse_buttons_down
                | self._mouse_buttons_pressed
                | self._mouse_buttons_released
            )
        }
        return InputState(
            keyboard=KeyboardState(keys=keys),
            mouse=MouseState(
                x=self._mouse_x,
                y=self._mouse_y,
                dx=self._mouse_dx,
                dy=self._mouse_dy,
                scroll_x=self._mouse_scroll_x,
                scroll_y=self._mouse_scroll_y,
                buttons=buttons,
            ),
            gamepads={
                device_id: GamepadState(
                    device_id=device_id,
                    name=joystick.get_name(),
                    buttons={
                        button: button in self._gamepad_buttons_down.get(device_id, ())
                        for button in GamepadButton
                    },
                    pressed=set(self._gamepad_buttons_pressed.get(device_id, set())),
                    released=set(self._gamepad_buttons_released.get(device_id, set())),
                    axes=dict(self._gamepad_axes.get(device_id, {})),
                )
                for device_id, joystick in self._gamepads.items()
            },
        )


__all__ = ["PygameInputDevice"]
