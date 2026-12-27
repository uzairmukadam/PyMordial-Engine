"""Pygame window presenter for the Core window layer.

Owns window presentation (buffer swap) and display configuration application
(resolution, window mode, vsync, monitor selection, DPI, scaling) for the
pygame-owned window. All pygame objects remain private to this module.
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
    resolve_render_size,
)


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

    def current_drawable_size(self) -> tuple[int, int]:
        """Return the current window/drawable pixel size (best effort)."""
        surface = pygame.display.get_surface()
        if surface is not None:
            w, h = surface.get_size()
            if w > 0 and h > 0:
                return (int(w), int(h))
        try:
            w, h = pygame.display.get_window_size()
            if w > 0 and h > 0:
                return (int(w), int(h))
        except Exception:
            pass
        return (1280, 720)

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
            resolved_win = surface_size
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

        render_w, render_h = resolve_render_size(drawable_w, drawable_h, config.scaling)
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




def ensure_pygame_window(
    width: int,
    height: int,
    *,
    vsync: bool = True,
    resizable: bool = True,
    title: str = "PyMordial",
) -> PygameWindowPresenter:
    """Create the pygame display window if one does not already exist."""
    _enable_process_dpi_awareness()
    pygame.display.init()
    if pygame.display.get_surface() is None:
        flags = _BASE_GL_FLAGS | (_RESIZABLE_FLAG if resizable else 0)
        pygame.display.set_mode((max(1, int(width)), max(1, int(height))), flags)
        _apply_swap_interval("on" if vsync else "off")
    try:
        pygame.display.set_caption(title)
    except Exception:
        pass
    return PygameWindowPresenter()


__all__ = [
    "PygameWindowPresenter",
    "ensure_pygame_window",
]


# Private helpers re-exported for the input backend (window creation).
__helpers__ = (
    "_BASE_GL_FLAGS",
    "_DISPLAY_FLAGS",
    "_NOFRAME_FLAG",
    "_FULLSCREEN_FLAG",
    "_RESIZABLE_FLAG",
    "_enable_process_dpi_awareness",
    "_query_dpi_scale",
    "_apply_swap_interval",
    "_call_set_mode",
)
