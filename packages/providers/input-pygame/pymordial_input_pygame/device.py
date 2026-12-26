"""Pygame input provider.

Translates pygame events into PyMordial input concepts. All pygame objects
remain private to this module; higher layers hold an InputDevice and opaque
PyMordial key/button identifiers only.
"""

from __future__ import annotations

import sys
from typing import Optional

import pygame

from engine.graphics.device import (
    DisplayConfig,
    DisplayMetrics,
    DisplayMode,
    STANDARD_RESOLUTIONS,
    WindowPresenter,
    compute_render_size,
    resolve_effective_scale,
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
_BASE_GL_FLAGS = pygame.DOUBLEBUF | pygame.OPENGL
_DISPLAY_FLAGS = _BASE_GL_FLAGS | getattr(pygame, "RESIZABLE", 0)
_NOFRAME_FLAG = getattr(pygame, "NOFRAME", 0)
_FULLSCREEN_FLAG = getattr(pygame, "FULLSCREEN", 0)
_RESIZABLE_FLAG = getattr(pygame, "RESIZABLE", 0)


def _enable_process_dpi_awareness() -> None:
    """Opt into sharp native pixels on HiDPI Windows displays (safe no-op elsewhere)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        user32 = getattr(ctypes, "windll", None)
        if user32 is None:
            return
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        try:
            user32.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
            return
        except Exception:
            pass
        try:
            user32.shcore.SetProcessDpiAwareness(2)
            return
        except Exception:
            pass
        try:
            user32.user32.SetProcessDPIAware()
        except Exception:
            pass
    except Exception:
        pass


def _query_dpi_scale(display_index: int = 0) -> float:
    """Query best-effort OS DPI scale factor for the active window/display."""
    # Prefer SDL window/drawable ratio when available (macOS Retina, Wayland, etc.).
    try:
        if hasattr(pygame, "Window") and hasattr(pygame.Window, "from_display_module"):
            win = pygame.Window.from_display_module()
            win_w, _win_h = win.size
            if hasattr(win, "display_scale"):
                scale = float(win.display_scale)
                if scale > 0.25:
                    return scale
            if hasattr(win, "get_surface"):
                surf = win.get_surface()
                if surf is not None and win_w > 0:
                    sw = surf.get_size()[0]
                    if sw > 0 and sw != win_w:
                        return max(0.25, float(sw) / float(win_w))
    except Exception:
        pass
    # Windows fallback: GetDpiForSystem / 96.0
    if sys.platform == "win32":
        try:
            import ctypes

            get_dpi = getattr(ctypes.windll.user32, "GetDpiForSystem", None)
            if callable(get_dpi):
                dpi = int(get_dpi())
                if dpi >= 48:
                    return max(0.25, float(dpi) / 96.0)
        except Exception:
            pass
    return 1.0


def _apply_swap_interval(vsync_mode: str) -> str:
    """Apply SDL swap interval for 'off', 'on', or 'adaptive'.

    Returns the effective mode actually applied.
    """
    if vsync_mode == "off":
        try:
            pygame.display.set_swap_interval(0)
        except Exception:
            pass
        return "off"
    if vsync_mode == "adaptive":
        try:
            result = pygame.display.set_swap_interval(-1)
            if result is None or result == 0:
                return "adaptive"
        except Exception:
            pass
        # Driver rejected adaptive vsync; fall back to standard vsync.
        try:
            pygame.display.set_swap_interval(1)
        except Exception:
            pass
        return "on"
    try:
        pygame.display.set_swap_interval(1)
    except Exception:
        pass
    return "on"


def _set_window_always_on_top(enabled: bool) -> None:
    try:
        if hasattr(pygame, "Window") and hasattr(pygame.Window, "from_display_module"):
            win = pygame.Window.from_display_module()
            win.always_on_top = bool(enabled)
    except Exception:
        pass


def _set_window_min_size(min_w: int, min_h: int) -> None:
    try:
        if min_w > 0 and min_h > 0 and hasattr(pygame, "Window") and hasattr(pygame.Window, "from_display_module"):
            win = pygame.Window.from_display_module()
            win.minimum_size = (int(min_w), int(min_h))
    except Exception:
        pass


def _call_set_mode(
    size: tuple[int, int],
    flags: int,
    display_index: int = 0,
    vsync: Optional[int] = None,
) -> None:
    """Call ``pygame.display.set_mode`` with optional display/vsync kwargs."""
    # Keep the simple 2-arg call for default monitor so mocks and older SDL
    # builds behave identically and avoid unnecessary kwargs.
    if display_index == 0 and vsync is None:
        pygame.display.set_mode(size, flags)
        return
    kwargs: dict[str, object] = {}
    if display_index > 0:
        kwargs["display"] = int(display_index)
    if vsync is not None:
        kwargs["vsync"] = int(vsync)
    try:
        pygame.display.set_mode(size, flags, **kwargs)
    except TypeError:
        pygame.display.set_mode(size, flags)


class PygameWindowPresenter:
    """Window presenter for the pygame-owned window.

    Performs buffer swapping via ``pygame.display.flip()`` for the window
    created and owned by the pygame input backend, and implements full
    display mode, resolution, multi-monitor, DPI, and vsync control.
    """

    def __init__(self) -> None:
        self._generation = 0
        self._windowed_size: tuple[int, int] = (1280, 720)
        self._last_size: Optional[tuple[int, int]] = None
        self._last_flags: Optional[int] = None
        self._last_display_index: Optional[int] = None
        self._last_vsync_mode: str = "on"

    def present(self) -> None:
        """Present the completed frame to the visible pygame window."""
        pygame.display.flip()

    def resize_window(self, width: int, height: int) -> None:
        """Request the pygame backend resize the window/drawable.

        Non-positive dimensions are ignored.
        """
        if width <= 0 or height <= 0:
            return
        w, h = int(width), int(height)
        self._windowed_size = (w, h)
        pygame.display.set_mode((w, h), _DISPLAY_FLAGS)
        self._last_size = (w, h)
        self._last_flags = _DISPLAY_FLAGS

    def sync_window_size(self, width: int, height: int) -> None:
        """Record a passive OS window resize without calling ``set_mode``."""
        if width <= 0 or height <= 0:
            return
        size = (int(width), int(height))
        self._last_size = size
        if self._last_flags is None or not (self._last_flags & (_NOFRAME_FLAG | _FULLSCREEN_FLAG)):
            self._windowed_size = size

    def query_capabilities(self) -> dict:
        """Query display modes, resolutions, refresh rates, monitors, and DPI."""
        display_count = 1
        try:
            if hasattr(pygame.display, "get_num_displays"):
                display_count = max(1, int(pygame.display.get_num_displays()))
        except Exception:
            display_count = 1

        desktop_sizes: list[tuple[int, int]] = []
        try:
            if hasattr(pygame.display, "get_desktop_sizes"):
                desktop_sizes = [
                    (int(w), int(h))
                    for (w, h) in pygame.display.get_desktop_sizes()
                    if int(w) > 0 and int(h) > 0
                ]
        except Exception:
            desktop_sizes = []
        if not desktop_sizes:
            try:
                info = pygame.display.Info()
                if info.current_w > 0 and info.current_h > 0:
                    desktop_sizes = [(int(info.current_w), int(info.current_h))]
            except Exception:
                pass
        if not desktop_sizes:
            desktop_sizes = [(1280, 720)]

        display_index = 0
        try:
            if hasattr(pygame, "Window") and hasattr(pygame.Window, "from_display_module"):
                win = pygame.Window.from_display_module()
                disp = getattr(win, "display_index", 0)
                if disp is not None:
                    display_index = max(0, min(int(disp), len(desktop_sizes) - 1))
        except Exception:
            display_index = 0

        desktop_size = desktop_sizes[min(display_index, len(desktop_sizes) - 1)]

        desktop_refresh_hz = 0.0
        refresh_rates_set: set[float] = set()
        try:
            if hasattr(pygame.display, "get_desktop_refresh_rates"):
                raw_rates = pygame.display.get_desktop_refresh_rates()
                for r in raw_rates:
                    if float(r) > 0.0:
                        refresh_rates_set.add(round(float(r), 2))
                if raw_rates and display_index < len(raw_rates):
                    desktop_refresh_hz = float(raw_rates[display_index])
        except Exception:
            pass
        try:
            cur_hz = float(pygame.display.get_current_refresh_rate())
            if cur_hz > 0.0:
                refresh_rates_set.add(round(cur_hz, 2))
                if desktop_refresh_hz <= 0.0:
                    desktop_refresh_hz = cur_hz
        except Exception:
            pass
        if desktop_refresh_hz <= 0.0:
            desktop_refresh_hz = 60.0

        # Collect hardware-reported resolutions and merge with standard presets
        # that fit inside the desktop size so users always have a full AAA list.
        resolutions_set: set[tuple[int, int]] = set()
        try:
            hw_modes = pygame.display.list_modes(flags=_BASE_GL_FLAGS | _FULLSCREEN_FLAG)
            if isinstance(hw_modes, list):
                for w, h in hw_modes:
                    if int(w) > 0 and int(h) > 0:
                        resolutions_set.add((int(w), int(h)))
        except Exception:
            pass
        max_w, max_h = desktop_size
        resolutions_set.add(desktop_size)
        for rw, rh in STANDARD_RESOLUTIONS:
            if rw <= max_w and rh <= max_h:
                resolutions_set.add((rw, rh))

        resolutions = tuple(sorted(resolutions_set))
        refresh_rates = tuple(sorted(refresh_rates_set or {round(desktop_refresh_hz, 2)}))
        modes = tuple(
            DisplayMode(width=rw, height=rh, refresh_hz=hz)
            for (rw, rh) in resolutions
            for hz in refresh_rates
        )

        return {
            "desktop_size": desktop_size,
            "desktop_refresh_hz": desktop_refresh_hz,
            "display_index": display_index,
            "display_count": display_count,
            "display_name": f"Display {display_index + 1}",
            "supported_modes": modes,
            "resolutions": resolutions,
            "refresh_rates": refresh_rates,
            "dpi_scale": _query_dpi_scale(display_index),
            "supports_vsync": hasattr(pygame.display, "set_swap_interval"),
            "supports_adaptive_vsync": hasattr(pygame.display, "set_swap_interval"),
            "supports_borderless": _NOFRAME_FLAG != 0,
            "supports_fullscreen": _FULLSCREEN_FLAG != 0,
            "supports_dpi_scaling": True,
        }

    def _resolve_target_size_and_flags(
        self,
        config: DisplayConfig,
    ) -> tuple[tuple[int, int], int, str]:
        wm = config.window_mode
        req_w = max(1, int(config.window_width))
        req_h = max(1, int(config.window_height))
        mode_kind = wm.kind

        if mode_kind == "fullscreen":
            # Exclusive fullscreen: honor requested resolution.
            flags = _BASE_GL_FLAGS | _FULLSCREEN_FLAG
            return (req_w, req_h), flags, "fullscreen"

        if mode_kind == "borderless":
            flags = _BASE_GL_FLAGS | _NOFRAME_FLAG
            if wm.fullscreen:
                # Borderless fullscreen: match active monitor desktop resolution.
                try:
                    if hasattr(pygame.display, "get_desktop_sizes"):
                        sizes = pygame.display.get_desktop_sizes()
                        idx = max(0, min(int(config.display_index), len(sizes) - 1))
                        dw, dh = int(sizes[idx][0]), int(sizes[idx][1])
                        if dw > 0 and dh > 0:
                            return (dw, dh), flags, "borderless"
                except Exception:
                    pass
            return (req_w, req_h), flags, "borderless"

        # Standard windowed mode.
        flags = _BASE_GL_FLAGS | (_RESIZABLE_FLAG if wm.resizable else 0)
        return (req_w, req_h), flags, "windowed"

    def _current_window_and_drawable_size(
        self,
        requested: tuple[int, int],
    ) -> tuple[tuple[int, int], tuple[int, int]]:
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
            drawable_size = surface_size
            resolved_win = win_size if win_size is not None else surface_size
        elif win_size is not None:
            drawable_size = win_size
            resolved_win = win_size
        elif surface_size is not None:
            drawable_size = surface_size
            resolved_win = surface_size
        else:
            drawable_size = requested
            resolved_win = requested
        return resolved_win, drawable_size

    def apply_display_config(self, config: DisplayConfig) -> DisplayMetrics:
        """Apply a display configuration and return resolved metrics.

        Supports windowed, borderless window, borderless fullscreen, and
        exclusive fullscreen modes, multi-monitor selection, adaptive/standard
        vsync, minimum window size, always-on-top, and skips redundant
        ``set_mode`` calls when only vsync/scale/fps_limit change.
        """
        target_size, flags, mode_kind = self._resolve_target_size_and_flags(config)
        display_index = max(0, int(config.display_index))
        vsync_mode = config.effective_vsync_mode

        # Remember windowed size before entering fullscreen/borderless so
        # returning to windowed restores it naturally.
        if mode_kind == "windowed":
            self._windowed_size = target_size

        mode_changed = (
            self._last_size != target_size
            or self._last_flags != flags
            or self._last_display_index != display_index
        )
        if mode_changed:
            _call_set_mode(target_size, flags, display_index=display_index)
            self._last_size = target_size
            self._last_flags = flags
            self._last_display_index = display_index

        _set_window_always_on_top(config.window_mode.always_on_top)
        if mode_kind == "windowed" and config.min_window_size:
            _set_window_min_size(config.min_window_size[0], config.min_window_size[1])

        active_vsync = _apply_swap_interval(vsync_mode)
        self._last_vsync_mode = active_vsync

        window_size, drawable_size = self._current_window_and_drawable_size(target_size)
        drawable_w, drawable_h = drawable_size

        try:
            refresh_hz = float(pygame.display.get_current_refresh_rate())
        except Exception:
            refresh_hz = 0.0

        scale = resolve_effective_scale(config.scaling)
        render_w, render_h = compute_render_size(drawable_w, drawable_h, scale)
        dpi_scale = _query_dpi_scale(display_index)

        self._generation += 1
        return DisplayMetrics(
            window_size=window_size,
            drawable_size=drawable_size,
            render_size=(render_w, render_h),
            dpi_scale=dpi_scale,
            active_refresh_hz=refresh_hz,
            active_color_space=config.color_space,
            generation=self._generation,
            active_vsync=active_vsync,
            active_window_mode=mode_kind,
            active_fps_limit=float(config.fps_limit),
            display_index=display_index,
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
        "_pending_display_change",
        "_window_minimized",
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
        self._pending_display_change = False
        self._window_minimized = False
        self._presenter: Optional[PygameWindowPresenter] = None

    # ------------------------------------------------------------------ lifecycle
    def start(
        self,
        width: int = 1280,
        height: int = 720,
        vsync: bool = True,
        resizable: bool = True,
    ) -> None:
        if self._started:
            return
        try:
            _enable_process_dpi_awareness()
            pygame.display.init()
            pygame.joystick.init()
            if pygame.display.get_surface() is None:
                flags = _BASE_GL_FLAGS | (_RESIZABLE_FLAG if resizable else 0)
                pygame.display.set_mode((max(1, int(width)), max(1, int(height))), flags)
                _apply_swap_interval("on" if vsync else "off")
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
        elif etype == getattr(pygame, "WINDOWMINIMIZED", -1):
            self._window_minimized = True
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
        elif etype == getattr(pygame, "WINDOWFOCUSLOST", -1):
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
        elif etype == getattr(pygame, "WINDOWRESTORED", -1):
            self._window_minimized = False
            self._window_focused = True
            self._mouse_dx = 0.0
            self._mouse_dy = 0.0
            self._discard_next_mouse_motion = True
            if self._mouse_capture_requested:
                self._apply_mouse_capture(True)
            w, h = self.drawable_size
            if w > 0 and h > 0:
                self._pending_resize = (w, h)
        elif etype == getattr(pygame, "WINDOWFOCUSGAINED", -1):
            self._window_focused = True
            self._mouse_dx = 0.0
            self._mouse_dy = 0.0
            self._discard_next_mouse_motion = True
            if self._mouse_capture_requested:
                self._apply_mouse_capture(True)
        elif etype == pygame.MOUSEWHEEL:
            self._mouse_scroll_x += float(event.x)
            self._mouse_scroll_y += float(event.y)
        elif etype in (
            pygame.VIDEORESIZE,
            getattr(pygame, "WINDOWRESIZED", -1),
            getattr(pygame, "WINDOWSIZECHANGED", -1),
            getattr(pygame, "WINDOWMAXIMIZED", -1),
        ):
            w = int(getattr(event, "w", getattr(event, "x", getattr(event, "data1", 0))) or 0)
            h = int(getattr(event, "h", getattr(event, "y", getattr(event, "data2", 0))) or 0)
            if w <= 0 or h <= 0:
                w, h = self.drawable_size
            if w > 0 and h > 0 and not self._window_minimized:
                self._pending_resize = (w, h)
        elif etype == getattr(pygame, "WINDOWDISPLAYCHANGED", -1):
            self._pending_display_change = True
            w, h = self.drawable_size
            if w > 0 and h > 0 and not self._window_minimized:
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
    def window_minimized(self) -> bool:
        """True while the OS window is minimized."""
        return bool(self._window_minimized)

    @property
    def refresh_hz(self) -> float:
        """Return the active monitor's reported refresh rate in Hz (0 if unknown)."""
        try:
            return float(pygame.display.get_current_refresh_rate())
        except Exception:
            return 0.0

    @property
    def dpi_scale(self) -> float:
        """Return the best-effort OS DPI scale factor."""
        return _query_dpi_scale()

    @property
    def pending_resize(self) -> Optional[tuple[int, int]]:
        """Return the pending resize dimensions, if any, without clearing."""
        return self._pending_resize

    def drain_pending_resize(self) -> Optional[tuple[int, int]]:
        """Return and clear the pending resize dimensions."""
        pending = self._pending_resize
        self._pending_resize = None
        return pending

    def drain_pending_display_change(self) -> bool:
        """Return and clear whether the window moved to another display."""
        changed = bool(self._pending_display_change)
        self._pending_display_change = False
        return changed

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
