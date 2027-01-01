"""In-engine debug menus (F1 performance, F2 graphics, F3 custom).

The menus are Core-owned developer tooling. They are only created when the
debug menu feature is enabled (environment variable or AppConfig flag), and
they require no external UI library: panels are submitted through the existing
screen-space overlay path using the renderer's overlay provider hook.

Key bindings
    F1  cycle performance menu: basic -> extended -> off
    F2  toggle graphics debug menu
    F3  toggle module/custom debug menu
    ESC close the active menu
    UP/W, DOWN/S    move selection
    LEFT/A, RIGHT/D adjust the selected option
    ENTER/SPACE     activate the selected option
    Mouse           hover/click rows (mouse capture is released while open)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from engine.input.types import Key, MouseButton

from .metrics import PerformanceMetrics, PerformanceMonitor, format_bytes
from .options import DebugOption, DebugOptions

MENU_OFF = "off"
MENU_PERF = "perf"
MENU_GRAPHICS = "graphics"
MENU_CUSTOM = "custom"

_PERF_BASIC = "basic"
_PERF_EXTENDED = "extended"

_PANEL_COLOR_PERF = (0.35, 0.95, 0.55, 1.0)
_PANEL_COLOR_GRAPHICS = (0.45, 0.75, 1.0, 1.0)
_PANEL_COLOR_CUSTOM = (1.0, 0.78, 0.38, 1.0)


@dataclass(frozen=True, slots=True)
class DebugOverlayPanel:
    """Panel snapshot consumed by the renderer's dev overlay path."""

    title: str
    lines: tuple[str, ...] = ()
    color: tuple[float, float, float, float] = (0.35, 0.85, 1.0, 1.0)
    highlight: int = -1

    def __post_init__(self) -> None:
        if not isinstance(self.lines, tuple):
            object.__setattr__(self, "lines", tuple(self.lines))


@dataclass(frozen=True, slots=True)
class DebugOverlaySnapshot:
    mode: str = "off"
    panels: tuple[DebugOverlayPanel, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.panels, tuple):
            object.__setattr__(self, "panels", tuple(self.panels))


def _toggle_pair(target: Any, attr: str):
    def getter() -> bool:
        return bool(getattr(target, attr))

    def setter(value: bool) -> None:
        setattr(target, attr, bool(value))

    return getter, setter


class DebugMenuSystem:
    """Owns the three debug menus and their input/overlay integration."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self.active: str = MENU_OFF
        self.perf_mode: str = _PERF_BASIC
        self.options = DebugOptions()
        self.monitor = PerformanceMonitor()
        self._graphics = None
        self._renderer = None
        self._graphics_options = DebugOptions()
        self._selection: int = 0
        self._capture_suspended = False
        self._contributor_ids: set[int] = set()
        self._last_panels: tuple[DebugOverlayPanel, ...] = ()
        self._last_rows: list[tuple[int, int, int]] = []
        self._last_size: tuple[int, int] = (0, 0)
        self._app = None
        self._imgui_backend = None
        self._imgui_checked = False

    # ------------------------------------------------------------------ state
    @property
    def is_open(self) -> bool:
        return self.enabled and self.active != MENU_OFF

    @property
    def blocks_game_input(self) -> bool:
        """True only for interactive menus (F2/F3). F1 is read-only."""
        return self.enabled and self.active in (MENU_GRAPHICS, MENU_CUSTOM)

    @property
    def active_menu(self) -> str:
        return self.active

    @property
    def custom_options(self) -> DebugOptions:
        return self.options

    @property
    def graphics_options(self) -> DebugOptions:
        return self._graphics_options

    @property
    def renderer(self):
        return self._renderer

    @property
    def graphics(self):
        return self._graphics

    # ------------------------------------------------------------------ binding
    def bind_graphics(self, graphics) -> None:
        """Attach the Graphics service (used for GPU/RAM metrics)."""
        self._graphics = graphics
        self._graphics_options = self._graphics_options or DebugOptions()
        if self._renderer is not None:
            self._build_graphics_options(self._renderer)

    def bind_renderer(self, renderer) -> None:
        """Attach the renderer whose settings the graphics menu edits."""
        if renderer is self._renderer:
            return
        self._renderer = renderer
        self._build_graphics_options(renderer)
        self._try_init_imgui()

    def _try_init_imgui(self) -> None:
        if self._imgui_checked:
            return
        self._imgui_checked = True
        if not self.enabled or self._graphics is None:
            return
        try:
            from engine.debug.imgui_backend import ImGuiDebugBackend

            if not ImGuiDebugBackend.is_available():
                return
            backend = ImGuiDebugBackend()
            if backend.initialize(self._graphics):
                self._imgui_backend = backend
        except Exception:
            self._imgui_backend = None

    def shutdown(self) -> None:
        if self._imgui_backend is not None:
            try:
                self._imgui_backend.shutdown()
            except Exception:
                pass
            self._imgui_backend = None

    def register_contributor(self, contributor: Any) -> None:
        """Register a module/game object that defines custom F3 options.

        The contributor may be a callable taking a ``DebugOptions`` registry
        or any object exposing ``register_debug_options(options)``.
        """
        if contributor is None:
            return
        marker = id(contributor)
        if marker in self._contributor_ids:
            return
        method = getattr(contributor, "register_debug_options", None)
        if callable(method):
            method(self.options)
            self._contributor_ids.add(marker)
            return
        if callable(contributor):
            contributor(self.options)
            self._contributor_ids.add(marker)
            return
        raise TypeError(
            "Debug option contributor must be callable or expose "
            "register_debug_options(options)"
        )

    def refresh_modules(self, app) -> None:
        """Ask attached modules to contribute custom debug options."""
        modules = getattr(app, "modules", None)
        attached = getattr(modules, "attached", ()) if modules is not None else ()
        for record in attached:
            instance = getattr(record, "instance", None)
            if instance is None:
                continue
            if callable(getattr(instance, "register_debug_options", None)):
                try:
                    self.register_contributor(instance)
                except Exception:
                    continue

    # ------------------------------------------------------------------ menu open/close
    def _set_active(self, menu: str) -> None:
        if menu != self.active:
            self.active = menu
            self._selection = 0
            self._last_rows = []
            self._last_panels = ()

    def open_menu(self, menu: str) -> None:
        if menu in (MENU_PERF, MENU_GRAPHICS, MENU_CUSTOM):
            if menu == MENU_GRAPHICS:
                self._refresh_graphics_options()
            self._set_active(menu)

    def _refresh_graphics_options(self) -> None:
        """Rebuild graphics options so choice lists match current output."""
        if self._renderer is not None:
            self._build_graphics_options(self._renderer)

    def close(self) -> None:
        self._set_active(MENU_OFF)

    def _suspend_mouse(self, app) -> None:
        input_service = getattr(app, "input", None)
        if input_service is None:
            return
        if not getattr(input_service, "mouse_captured", False):
            return
        self._capture_suspended = True
        try:
            input_service.set_mouse_captured(False)
        except Exception:
            pass

    def _restore_mouse(self, app) -> None:
        if not self._capture_suspended:
            return
        self._capture_suspended = False
        input_service = getattr(app, "input", None)
        if input_service is None:
            return
        try:
            input_service.set_mouse_captured(True)
        except Exception:
            pass

    # ------------------------------------------------------------------ update
    def update(self, app, dt: Optional[float] = None) -> None:
        """Per-frame update: frame timing, hotkeys, navigation and mouse."""
        if not self.enabled:
            return
        self._app = app
        if dt is not None:
            self.monitor.record_frame(float(dt))
        elif getattr(getattr(app, "loop", None), "frame_time_ms", None):
            self.monitor.record_frame(float(app.loop.frame_time_ms) / 1000.0)

        input_service = getattr(app, "input", None)
        if input_service is None:
            return

        # Global menu hotkeys.
        if input_service.key_pressed(Key.F1):
            if self.active == MENU_PERF:
                if self.perf_mode == _PERF_BASIC:
                    self.perf_mode = _PERF_EXTENDED
                else:
                    self.close()
            else:
                self.perf_mode = _PERF_BASIC
                self._set_active(MENU_PERF)
        if input_service.key_pressed(Key.F2):
            if self.active == MENU_GRAPHICS:
                self.close()
            else:
                self._refresh_graphics_options()
                self._set_active(MENU_GRAPHICS)
        if input_service.key_pressed(Key.F3):
            if self.active == MENU_CUSTOM:
                self.close()
            else:
                self._set_active(MENU_CUSTOM)
        if input_service.key_pressed(Key.ESCAPE):
            self.close()

        if self.active == MENU_OFF:
            self._restore_mouse(app)
            return
        if not self.blocks_game_input:
            # F1 is a read-only performance overlay and must not intercept
            # gameplay input or release mouse capture.
            self._restore_mouse(app)
            return

        self._suspend_mouse(app)
        if self._imgui_backend is not None:
            # ImGui owns widget interaction; only the hotkeys above and
            # application input-blocker state are managed by the menu system.
            return

        options = self._active_options()
        if self.active in (MENU_GRAPHICS, MENU_CUSTOM):
            self._handle_keyboard(input_service, options)
            self._handle_mouse(input_service, options)

    def _active_options(self) -> tuple[DebugOption, ...]:
        if self.active == MENU_GRAPHICS:
            return self._graphics_options.interactive_options()
        if self.active == MENU_CUSTOM:
            return self.options.interactive_options()
        return ()

    def _clamp_selection(self, options: tuple[DebugOption, ...]) -> None:
        if not options:
            self._selection = 0
            return
        self._selection %= len(options)

    def _handle_keyboard(self, input_service, options: tuple[DebugOption, ...]) -> None:
        self._clamp_selection(options)
        if not options:
            return
        down = input_service.key_pressed(Key.DOWN) or input_service.key_pressed(Key.S)
        up = input_service.key_pressed(Key.UP) or input_service.key_pressed(Key.W)
        if down:
            self._selection = (self._selection + 1) % len(options)
        if up:
            self._selection = (self._selection - 1) % len(options)
        option = options[self._selection]
        left = input_service.key_pressed(Key.LEFT) or input_service.key_pressed(Key.A)
        right = input_service.key_pressed(Key.RIGHT) or input_service.key_pressed(Key.D)
        if left:
            option.activate(-1)
        if right:
            option.activate(1)
        if input_service.key_pressed(Key.RETURN) or input_service.key_pressed(Key.SPACE):
            option.activate(0)

    def _row_at_mouse(self, x: float, y: float) -> int | None:
        if not self._last_panels or not self._last_rows or not self._last_size:
            return None
        from engine.graphics.renderer.overlay import (
            LINE_HEIGHT,
            PANEL_PADDING,
            compute_panel_rects,
        )

        width, height = self._last_size
        if width <= 0 or height <= 0:
            return None
        snapshot = DebugOverlaySnapshot(mode=self.active, panels=self._last_panels)
        rects = compute_panel_rects(snapshot, width, height)  # type: ignore[arg-type]
        for panel_index, line_index, selection_index in self._last_rows:
            if panel_index >= len(rects):
                continue
            px, py, pw, _ph = rects[panel_index]
            row_y0 = py + PANEL_PADDING + LINE_HEIGHT * (1 + line_index)
            row_y1 = row_y0 + LINE_HEIGHT
            if px <= x <= px + pw and row_y0 <= y <= row_y1:
                return selection_index
        return None

    def _handle_mouse(self, input_service, options: tuple[DebugOption, ...]) -> None:
        self._clamp_selection(options)
        if not options:
            return
        try:
            x, y = input_service.mouse_position()
        except Exception:
            return
        hit = self._row_at_mouse(float(x), float(y))
        if hit is not None and hit < len(options):
            self._selection = hit
            if input_service.mouse_button_pressed(MouseButton.LEFT):
                options[hit].activate(0)
                return
        try:
            _, scroll_y = input_service.mouse_scroll()
        except Exception:
            scroll_y = 0.0
        if scroll_y:
            self._selection = (self._selection - int(scroll_y)) % len(options)

    # ------------------------------------------------------------------ graphics options
    def _build_graphics_options(self, renderer) -> None:
        options = DebugOptions()
        settings = getattr(renderer, "settings", None)
        if settings is None:
            self._graphics_options = options
            return
        try:
            from engine.graphics.renderer.renderer import DebugView, TriangleDebugMode
        except Exception:  # pragma: no cover - defensive
            DebugView = None  # type: ignore[assignment]
            TriangleDebugMode = None  # type: ignore[assignment]

        def add_toggle(section: str, label: str, target: Any, attr: str) -> None:
            if target is None or not hasattr(target, attr):
                return
            getter, setter = _toggle_pair(target, attr)
            options.add_toggle(section, label, getter, setter)

        # ------------------------------------------------------------------ WINDOW
        window_section = "WINDOW"
        graphics = self._graphics
        if graphics is not None:
            def _display_cfg():
                return getattr(graphics, "display_config", None)

            def _current_vsync() -> str:
                try:
                    return str(graphics.display_metrics.active_vsync)
                except Exception:
                    return str(
                        getattr(
                            graphics.display_config,
                            "effective_vsync_mode",
                            "on",
                        )
                    )

            def _current_window_mode() -> str:
                try:
                    return str(graphics.display_metrics.active_window_mode)
                except Exception:
                    return str(
                        getattr(
                            getattr(graphics.display_config, "window_mode", None),
                            "kind",
                            "windowed",
                        )
                    )

            def _current_render_scale() -> float:
                try:
                    metrics = graphics.display_metrics
                    drawable_w = max(1, int(metrics.drawable_size[0]))
                    return float(int(metrics.render_size[0])) / float(drawable_w)
                except Exception:
                    return float(
                        getattr(
                            getattr(graphics.display_config, "scaling", None),
                            "scale",
                            1.0,
                        )
                    )

            if hasattr(graphics, "set_vsync") and _display_cfg() is not None:
                options.add_choice(
                    window_section,
                    "VSYNC",
                    ("off", "on", "adaptive"),
                    _current_vsync,
                    lambda value: graphics.set_vsync(str(value)),
                    formatter=lambda value: str(value).upper(),
                )
            if hasattr(graphics, "set_fps_limit") and _display_cfg() is not None:
                options.add_number(
                    window_section,
                    "FPS LIMIT",
                    0.0,
                    240.0,
                    lambda: float(getattr(graphics.display_config, "fps_limit", 0.0)),
                    lambda value: graphics.set_fps_limit(float(value)),
                    step=5.0,
                    integer=True,
                    formatter=lambda value: (
                        "UNLIMITED" if float(value) <= 0.0 else f"{int(round(float(value)))} FPS"
                    ),
                )
            if hasattr(graphics, "set_render_scale") and _display_cfg() is not None:
                options.add_number(
                    window_section,
                    "RENDER SCALE",
                    0.25,
                    2.0,
                    _current_render_scale,
                    lambda value: graphics.set_render_scale(float(value)),
                    step=0.05,
                    formatter=lambda value: f"{float(value):.2f}X",
                )
            if hasattr(graphics, "set_resolution"):
                resolutions: list[tuple[int, int]] = []
                try:
                    resolutions = [
                        (int(r[0]), int(r[1]))
                        for r in graphics.supported_resolutions()
                    ]
                except Exception:
                    resolutions = []
                try:
                    metrics = graphics.display_metrics
                    current = (int(metrics.window_size[0]), int(metrics.window_size[1]))
                except Exception:
                    current = None
                if current is not None and current not in resolutions:
                    resolutions.append(current)
                resolutions = sorted(set(resolutions))
                if resolutions:
                    def _current_resolution():
                        try:
                            size = graphics.display_metrics.window_size
                            return (int(size[0]), int(size[1]))
                        except Exception:
                            return resolutions[0]

                    options.add_choice(
                        window_section,
                        "RESOLUTION",
                        tuple(resolutions),
                        _current_resolution,
                        lambda value: graphics.set_resolution(int(value[0]), int(value[1])),
                        formatter=lambda value: f"{int(value[0])}X{int(value[1])}",
                    )
            if hasattr(graphics, "set_window_mode"):
                def _set_window_mode(mode: str) -> None:
                    from engine.graphics.device import WindowMode

                    if mode == "fullscreen":
                        wm = WindowMode(fullscreen=True, exclusive=True)
                    elif mode == "borderless":
                        wm = WindowMode(fullscreen=True, exclusive=False)
                    else:
                        wm = WindowMode()
                    graphics.set_window_mode(wm)

                options.add_choice(
                    window_section,
                    "WINDOW MODE",
                    ("windowed", "borderless", "fullscreen"),
                    _current_window_mode,
                    _set_window_mode,
                    formatter=lambda value: str(value).upper(),
                )

        # ------------------------------------------------------------------ RENDERING
        render_section = "RENDERING"
        add_toggle(render_section, "SSRT", getattr(settings, "ssrt", None), "enabled")
        add_toggle(render_section, "GI", getattr(settings, "gi", None), "enabled")
        add_toggle(render_section, "AO", getattr(settings, "ao", None), "enabled")
        add_toggle(render_section, "SSR", getattr(settings, "ssr", None), "enabled")
        add_toggle(render_section, "REFRACTION", getattr(settings, "refraction", None), "enabled")
        add_toggle(render_section, "VOLUMETRICS", getattr(settings, "volumetric", None), "enabled")
        add_toggle(render_section, "SHADOWS", getattr(settings, "shadow", None), "enabled")
        add_toggle(render_section, "FXAA", settings, "fxaa_enabled")
        add_toggle(render_section, "DISPLACEMENT", settings, "displacement_enabled")

        ssrt = getattr(settings, "ssrt", None)
        gi = getattr(settings, "gi", None)
        ao = getattr(settings, "ao", None)
        ssr = getattr(settings, "ssr", None)
        refraction = getattr(settings, "refraction", None)
        # ------------------------------------------------------------------ SSRT
        if ssrt is not None:
            ssrt_section = "SSRT"
            if hasattr(ssrt, "quality"):
                options.add_choice(
                    ssrt_section,
                    "QUALITY",
                    ("low", "medium", "high"),
                    lambda: str(getattr(ssrt, "quality", "high")),
                    lambda value: setattr(ssrt, "quality", str(value)),
                    formatter=lambda value: str(value).upper(),
                )
            _add_float_option = options.add_number

            def _float_option(section, label, minimum, maximum, target, attr, step, fmt=".2f", integer=False):
                if target is None or not hasattr(target, attr):
                    return
                _add_float_option(
                    section,
                    label,
                    minimum,
                    maximum,
                    lambda: float(getattr(target, attr, minimum)),
                    lambda value: setattr(
                        target,
                        attr,
                        int(round(value)) if integer else float(value),
                    ),
                    step=step,
                    integer=integer,
                    formatter=lambda value: (
                        str(int(round(float(value)))) if integer else format(float(value), fmt)
                    ),
                )

            _float_option(ssrt_section, "RESOLUTION SCALE", 0.25, 1.0, ssrt, "resolution_scale", 0.05, ".2f")
            _float_option(ssrt_section, "MAX STEPS", 8, 128, ssrt, "max_steps", 4.0, integer=True)
            _float_option(ssrt_section, "MAX DISTANCE", 1.0, 200.0, ssrt, "max_distance", 1.0, ".1f")
            _float_option(ssrt_section, "START BIAS", 0.0, 0.01, ssrt, "start_bias", 0.0005, ".4f")
            _float_option(ssrt_section, "HIT THICKNESS", 0.01, 2.0, ssrt, "hit_thickness", 0.05, ".2f")
            _float_option(ssrt_section, "REFINEMENT", 0, 16, ssrt, "refinement_steps", 1.0, integer=True)
            _float_option(ssrt_section, "MIP BIAS", 0.0, 4.0, ssrt, "hierarchy_mip_bias", 0.25, ".2f")
            _float_option(ssrt_section, "JITTER", 0.0, 1.0, ssrt, "jitter_strength", 0.05, ".2f")
            _float_option(ssrt_section, "ROUGHNESS BUDGET", 0.25, 4.0, ssrt, "roughness_budget_multiplier", 0.25, ".2f")
            if hasattr(ssrt, "noise_mode"):
                options.add_choice(
                    ssrt_section,
                    "NOISE",
                    ("static", "random"),
                    lambda: str(getattr(ssrt, "noise_mode", "static")),
                    lambda value: setattr(ssrt, "noise_mode", str(value)),
                    formatter=lambda value: str(value).upper(),
                )

            gi_section = "SSRT GI/AO"
            add_toggle(gi_section, "GI ENABLED", gi, "enabled")
            _float_option(gi_section, "GI INTENSITY", 0.0, 4.0, gi, "intensity", 0.1, ".2f")
            _float_option(gi_section, "GI DISTANCE", 0.0, 100.0, gi, "max_distance", 1.0, ".1f")
            _float_option(gi_section, "GI SAMPLES", 1, 32, gi, "sample_count", 1.0, integer=True)
            _float_option(gi_section, "GI HEMI BIAS", -1.0, 1.0, gi, "hemisphere_bias", 0.05, ".2f")
            _float_option(gi_section, "GI MULTIPLIER", 0.0, 4.0, gi, "indirect_multiplier", 0.1, ".2f")
            add_toggle(gi_section, "AO ENABLED", ao, "enabled")
            _float_option(gi_section, "AO RADIUS", 0.05, 2.0, ao, "radius", 0.05, ".2f")
            _float_option(gi_section, "AO STRENGTH", 0.0, 4.0, ao, "strength", 0.1, ".2f")
            _float_option(gi_section, "AO SAMPLES", 1, 16, ao, "sample_count", 1.0, integer=True)
            add_toggle(gi_section, "AO DIST WEIGHT", ao, "distance_weighting")

            ssr_section = "SSRT SSR/REFRACTION"
            add_toggle(ssr_section, "SSR ENABLED", ssr, "enabled")
            _float_option(ssr_section, "SSR ROUGHNESS", 0.0, 1.0, ssr, "roughness_threshold", 0.05, ".2f")
            _float_option(ssr_section, "SSR CONFIDENCE", 0.0, 1.0, ssr, "confidence_threshold", 0.05, ".2f")
            _float_option(ssr_section, "SSR EDGE FADE", 0.0, 1.0, ssr, "edge_fade", 0.05, ".2f")
            _float_option(ssr_section, "SSR DISTANCE", 0.0, 100.0, ssr, "max_distance", 1.0, ".1f")
            add_toggle(ssr_section, "REFRACTION ENABLED", refraction, "enabled")
            if refraction is not None and hasattr(refraction, "quality"):
                options.add_choice(
                    ssr_section,
                    "REFRACTION QUALITY",
                    ("low", "medium", "high"),
                    lambda: str(getattr(refraction, "quality", "medium")),
                    lambda value: setattr(refraction, "quality", str(value)),
                    formatter=lambda value: str(value).upper(),
                )
            _float_option(ssr_section, "REFRACTION DIST", 0.0, 100.0, refraction, "max_distance", 1.0, ".1f")
            add_toggle(ssr_section, "REFRACTION FALLBACK", refraction, "fallback_to_environment")
            _float_option(ssr_section, "IOR", 1.0, 3.0, refraction, "ior", 0.05, ".2f")
            _float_option(ssr_section, "THICKNESS", 0.0, 2.0, refraction, "thickness", 0.05, ".2f")
            _float_option(ssr_section, "REFRACTION ROUGH", 0.0, 1.0, refraction, "roughness", 0.05, ".2f")
            _float_option(ssr_section, "ABSORPTION DIST", 0.1, 10.0, refraction, "absorption_distance", 0.1, ".2f")

        # ------------------------------------------------------------------ SHADOWS
        shadow = getattr(settings, "shadow", None)
        if shadow is not None:
            shadow_section = "SHADOWS"
            cascade_count = max(1, min(4, int(getattr(shadow, "cascade_count", 1))))

            def _apply_shadow():
                applier = getattr(renderer, "apply_shadow_settings", None)
                if callable(applier):
                    try:
                        applier(shadow)
                    except Exception:
                        pass

            if hasattr(shadow, "cascade_filter_modes"):
                for index in range(cascade_count):
                    def _get_mode(i=index):
                        modes = shadow.effective_filter_modes()
                        return modes[i] if i < len(modes) else "hard"

                    def _set_mode(value, i=index):
                        modes = list(shadow.effective_filter_modes())
                        while len(modes) <= i:
                            modes.append("hard")
                        modes[i] = str(value)
                        shadow.cascade_filter_modes = tuple(
                            modes[: int(shadow.cascade_count)]
                        )

                    options.add_choice(
                        shadow_section,
                        f"CASCADE {index} FILTER",
                        ("hard", "pcf", "pcss") if index == 0 else ("hard", "pcf"),
                        _get_mode,
                        _set_mode,
                        formatter=lambda value: str(value).upper(),
                    )

            if hasattr(shadow, "cascade_resolutions"):
                resolution_choices = (1024, 2048, 4096, 8192)
                for index in range(cascade_count):
                    def _get_resolution(i=index):
                        values = shadow.effective_resolutions()
                        return int(values[i]) if i < len(values) else int(shadow.resolution)

                    def _set_resolution(value, i=index):
                        values = list(shadow.effective_resolutions())
                        if len(values) == 1:
                            shadow.resolution = int(value)
                            shadow.cascade_resolutions = (int(value),)
                        else:
                            while len(values) <= i:
                                values.append(int(shadow.resolution))
                            values[i] = int(value)
                            shadow.cascade_resolutions = tuple(values)
                        shadow.resolution = int(shadow.effective_resolutions()[0])
                        _apply_shadow()

                    options.add_choice(
                        shadow_section,
                        f"CASCADE {index} RES",
                        resolution_choices,
                        _get_resolution,
                        _set_resolution,
                        formatter=lambda value: f"{int(value)}",
                    )

            if hasattr(shadow, "spot_shadow_resolution"):
                def _set_spot_resolution(value):
                    shadow.spot_shadow_resolution = int(value)
                    _apply_shadow()

                options.add_choice(
                    shadow_section,
                    "SPOT RES",
                    (128, 256, 512, 1024),
                    lambda: int(getattr(shadow, "spot_shadow_resolution", 512)),
                    _set_spot_resolution,
                    formatter=lambda value: f"{int(value)}",
                )
            if hasattr(shadow, "point_shadow_resolution"):
                def _set_point_resolution(value):
                    shadow.point_shadow_resolution = int(value)
                    _apply_shadow()

                options.add_choice(
                    shadow_section,
                    "POINT RES",
                    (128, 256, 512, 1024),
                    lambda: int(getattr(shadow, "point_shadow_resolution", 256)),
                    _set_point_resolution,
                    formatter=lambda value: f"{int(value)}",
                )

            if hasattr(shadow, "pcf_kernel"):
                options.add_choice(
                    shadow_section,
                    "PCF KERNEL",
                    (1, 3, 5),
                    lambda: int(getattr(shadow, "pcf_kernel", 3)),
                    lambda value: setattr(shadow, "pcf_kernel", int(value)),
                    formatter=lambda value: f"{int(value)}X{int(value)}",
                )
            if hasattr(shadow, "bias"):
                options.add_number(
                    shadow_section,
                    "BIAS",
                    0.0005,
                    0.01,
                    lambda: float(getattr(shadow, "bias", 0.0015)),
                    lambda value: setattr(shadow, "bias", float(value)),
                    step=0.0005,
                    formatter=lambda value: f"{float(value):.4f}",
                )
            if hasattr(shadow, "normal_offset"):
                options.add_number(
                    shadow_section,
                    "NORMAL OFFSET",
                    0.0,
                    0.1,
                    lambda: float(getattr(shadow, "normal_offset", 0.015)),
                    lambda value: setattr(shadow, "normal_offset", float(value)),
                    step=0.005,
                    formatter=lambda value: f"{float(value):.3f}",
                )
            if hasattr(shadow, "cascade_blend"):
                options.add_number(
                    shadow_section,
                    "CASCADE BLEND",
                    0.0,
                    0.5,
                    lambda: float(getattr(shadow, "cascade_blend", 0.1)),
                    lambda value: setattr(shadow, "cascade_blend", float(value)),
                    step=0.05,
                    formatter=lambda value: f"{float(value):.2f}",
                )
            if hasattr(shadow, "pcss_samples"):
                options.add_number(
                    shadow_section,
                    "PCSS SAMPLES",
                    1,
                    16,
                    lambda: float(getattr(shadow, "pcss_samples", 16)),
                    lambda value: setattr(shadow, "pcss_samples", int(round(value))),
                    step=1.0,
                    integer=True,
                )
            if hasattr(shadow, "pcss_light_size"):
                options.add_number(
                    shadow_section,
                    "PCSS LIGHT SIZE",
                    0.1,
                    5.0,
                    lambda: float(getattr(shadow, "pcss_light_size", 1.5)),
                    lambda value: setattr(shadow, "pcss_light_size", float(value)),
                    step=0.1,
                    formatter=lambda value: f"{float(value):.2f}",
                )
            if hasattr(shadow, "local_shadow_updates_per_frame"):
                options.add_number(
                    shadow_section,
                    "LOCAL UPDATES",
                    0,
                    8,
                    lambda: float(
                        getattr(shadow, "local_shadow_updates_per_frame", 0)
                    ),
                    lambda value: setattr(
                        shadow, "local_shadow_updates_per_frame", int(round(value))
                    ),
                    step=1.0,
                    integer=True,
                    formatter=lambda value: (
                        "ALL" if int(round(float(value))) == 0 else str(int(round(float(value))))
                    ),
                )
            if hasattr(shadow, "max_shadowed_spot_lights"):
                options.add_number(
                    shadow_section,
                    "SPOT SHADOWS",
                    0,
                    4,
                    lambda: float(getattr(shadow, "max_shadowed_spot_lights", 0)),
                    lambda value: setattr(
                        shadow, "max_shadowed_spot_lights", int(round(value))
                    ),
                    step=1.0,
                    integer=True,
                )
            if hasattr(shadow, "max_shadowed_point_lights"):
                options.add_number(
                    shadow_section,
                    "POINT SHADOWS",
                    0,
                    1,
                    lambda: float(getattr(shadow, "max_shadowed_point_lights", 0)),
                    lambda value: setattr(
                        shadow, "max_shadowed_point_lights", int(round(value))
                    ),
                    step=1.0,
                    integer=True,
                )

        # ------------------------------------------------------------------ PRESENTATION
        presentation_section = "PRESENTATION"
        presentation = getattr(settings, "presentation", None)
        add_toggle(presentation_section, "UI OVERLAY", presentation, "ui_enabled")
        add_toggle(presentation_section, "TONE MAPPING", presentation, "tone_mapping_enabled")
        add_toggle(presentation_section, "GAMMA CORRECTION", presentation, "gamma_correction")
        if presentation is not None and hasattr(presentation, "exposure"):
            options.add_number(
                presentation_section,
                "EXPOSURE",
                0.1,
                4.0,
                lambda: float(getattr(presentation, "exposure", 1.0)),
                lambda value: setattr(presentation, "exposure", float(value)),
                step=0.05,
                formatter=lambda value: f"{float(value):.2f}",
            )
        if hasattr(settings, "environment_intensity"):
            options.add_number(
                presentation_section,
                "ENVIRONMENT",
                0.0,
                2.0,
                lambda: float(getattr(settings, "environment_intensity", 0.0)),
                lambda value: setattr(settings, "environment_intensity", float(value)),
                step=0.05,
                formatter=lambda value: f"{float(value):.2f}",
            )
        if presentation is not None and DebugView is not None and hasattr(presentation, "debug_view"):
            options.add_choice(
                presentation_section,
                "DEBUG VIEW",
                tuple(DebugView),
                lambda: getattr(presentation, "debug_view", DebugView.NONE),
                lambda value: setattr(presentation, "debug_view", value),
            )
            if TriangleDebugMode is not None and hasattr(presentation, "triangle_debug"):
                options.add_choice(
                    presentation_section,
                    "TRIANGLE VIEW",
                    tuple(TriangleDebugMode),
                    lambda: getattr(presentation, "triangle_debug", TriangleDebugMode.NONE),
                    lambda value: setattr(presentation, "triangle_debug", value),
                )
        self._graphics_options = options

    def render_imgui(self, renderer, context: Optional[dict[str, Any]] = None) -> bool:
        """Render the active debug menu through ImGui when available."""
        if self._imgui_backend is None or not self.enabled or self.active == MENU_OFF:
            return False
        try:
            return bool(
                self._imgui_backend.render(self, renderer, context or {})
            )
        except Exception:
            return False

    # ------------------------------------------------------------------ overlay
    def overlay_submission(self, context: Optional[dict[str, Any]] = None) -> Optional[DebugOverlaySnapshot]:
        """Build the overlay snapshot for the currently open menu."""
        if not self.enabled or self.active == MENU_OFF:
            return None
        context = context or {}
        try:
            width = int(
                context.get("framebuffer_width")
                or context.get("width")
                or self._last_size[0]
                or 1
            )
            height = int(
                context.get("framebuffer_height")
                or context.get("height")
                or self._last_size[1]
                or 1
            )
        except Exception:
            width, height = 1, 1
        panels = self._build_panels(context)
        self._last_panels = tuple(panels)
        self._last_size = (max(1, width), max(1, height))
        return DebugOverlaySnapshot(mode=self.active, panels=tuple(panels))

    def _build_panels(self, context: dict[str, Any]) -> list[DebugOverlayPanel]:
        if self.active == MENU_PERF:
            return self._build_perf_panels(context)
        if self.active == MENU_GRAPHICS:
            sections = []
            for section in self._graphics_options.sections():
                if not section.options:
                    continue
                sections.append((section.name, tuple(section.options), section.name))
            return self._build_option_panels(
                sections,
                title_prefix="GRAPHICS [F2]",
                color=_PANEL_COLOR_GRAPHICS,
                empty_message="NO GRAPHICS RENDERER BOUND",
            )
        if self.active == MENU_CUSTOM:
            sections = []
            for section in self.options.sections():
                if not section.options:
                    continue
                sections.append((section.name, tuple(section.options), section.name))
            if not sections:
                self._last_rows = []
                return [
                    DebugOverlayPanel(
                        title="CUSTOM OPTIONS [F3]",
                        lines=(
                            "NO CUSTOM OPTIONS REGISTERED",
                            "MODULES/GAMES CALL APP.REGISTER_DEBUG_OPTIONS()",
                            "",
                            "F1 PERF  F2 GRAPHICS  ESC CLOSE",
                        ),
                        color=_PANEL_COLOR_CUSTOM,
                    )
                ]
            return self._build_custom_panels(sections)
        return []

    def _build_perf_panels(self, context: dict[str, Any]) -> list[DebugOverlayPanel]:
        metrics = self.monitor.collect(
            graphics=self._graphics,
            renderer=self._renderer,
        )
        if self.perf_mode == _PERF_BASIC:
            lines = self._basic_perf_lines(metrics, context)
            title = "PERFORMANCE [F1] - BASIC"
        else:
            lines = self._extended_perf_lines(metrics, context)
            title = "PERFORMANCE [F1] - EXTENDED"
        lines = lines + (
            "",
            "F1 SWITCH MODE  ESC CLOSE",
        )
        self._last_rows = []
        return [
            DebugOverlayPanel(
                title=title,
                lines=tuple(lines),
                color=_PANEL_COLOR_PERF,
            )
        ]

    def _basic_perf_lines(
        self,
        metrics: PerformanceMetrics,
        context: dict[str, Any],
    ) -> tuple[str, ...]:
        cpu = "--" if metrics.cpu_percent is None else f"{metrics.cpu_percent:.1f}%"
        proc_cpu = (
            "--"
            if metrics.process_cpu_percent is None
            else f"{metrics.process_cpu_percent:.1f}%"
        )
        gpu = metrics.gpu_device or metrics.gpu_backend or "unknown"
        if len(gpu) > 34:
            gpu = gpu[:31] + "..."
        ram = (
            f"{format_bytes(metrics.system_ram_used_bytes)} / "
            f"{format_bytes(metrics.system_ram_total_bytes)}"
            if metrics.system_ram_total_bytes
            else format_bytes(metrics.process_ram_bytes)
        )
        return (
            f"FPS: {metrics.fps:.1f}",
            f"FRAME: {metrics.frame_time_ms:.2f} MS",
            f"CPU: {cpu}  (PROCESS {proc_cpu})",
            f"GPU: {gpu}",
            f"RAM: {ram}",
            f"VRAM (TRACKED): {format_bytes(metrics.vram_bytes)}",
            f"RES: {metrics.render_width}X{metrics.render_height}  "
            f"WINDOW {metrics.framebuffer_width}X{metrics.framebuffer_height}",
            f"DRAW CALLS: {metrics.draw_calls}  TRIANGLES: {metrics.triangles}",
        )

    def _extended_perf_lines(
        self,
        metrics: PerformanceMetrics,
        context: dict[str, Any],
    ) -> tuple[str, ...]:
        cpu = "--" if metrics.cpu_percent is None else f"{metrics.cpu_percent:.1f}%"
        proc_cpu = (
            "--"
            if metrics.process_cpu_percent is None
            else f"{metrics.process_cpu_percent:.1f}%"
        )
        gpu = metrics.gpu_device or metrics.gpu_backend or "unknown"
        version = metrics.gpu_version or "unknown"
        vram = format_bytes(metrics.vram_bytes)
        texture = format_bytes(metrics.texture_bytes)
        buffer = format_bytes(metrics.buffer_bytes)
        mesh = format_bytes(metrics.mesh_bytes)
        ram_total = format_bytes(metrics.system_ram_total_bytes)
        ram_used = format_bytes(metrics.system_ram_used_bytes)
        proc_ram = format_bytes(metrics.process_ram_bytes)
        shadow_mem = format_bytes(metrics.shadow_memory_bytes)
        lines = [
            f"FPS: {metrics.fps:.1f}  FRAME: {metrics.frame_time_ms:.2f} MS",
            f"AVG/MIN/MAX: {metrics.frame_avg_ms:.2f} / {metrics.frame_min_ms:.2f} / "
            f"{metrics.frame_max_ms:.2f} MS",
            f"1% LOW: {metrics.frame_low1_ms:.2f} MS  SAMPLES: {metrics.frame_count}",
            f"CPU: SYSTEM {cpu}  PROCESS {proc_cpu}",
            f"RAM: SYSTEM {ram_used} / {ram_total}  PROCESS {proc_ram}",
            f"VRAM TRACKED: {vram}  TEX {texture} ({metrics.texture_count})  "
            f"BUF {buffer}  MESH {mesh}",
            f"GPU: {metrics.gpu_backend} - {gpu}",
            f"GPU VERSION: {version}",
            f"GPU USAGE: "
            + (
                "--"
                if metrics.gpu_usage_percent is None
                else f"{metrics.gpu_usage_percent:.1f}%"
            ),
            f"RENDER: {metrics.render_width}X{metrics.render_height}  "
            f"FRAMEBUFFER {metrics.framebuffer_width}X{metrics.framebuffer_height}",
            f"DISPLAY: {metrics.display_width}X{metrics.display_height}  "
            f"SCALE {metrics.render_scale:.2f}",
            f"DRAW CALLS: {metrics.draw_calls}  PASSES: {metrics.frame_passes}",
            f"INSTANCES: {metrics.visible_instances} VISIBLE / "
            f"{metrics.submitted_instances} SUBMITTED  BATCHES {metrics.batches}",
            f"TRIANGLES: {metrics.triangles}  CULLED: {metrics.frustum_culled}",
            f"LIGHTS: {metrics.active_lights}  SHADERS: {metrics.active_shader_variants}",
            f"SHADOWS: {metrics.shadow_cascades} CASCADES  MEM {shadow_mem}  "
            f"DRAWS {metrics.shadow_draw_calls}",
            f"HIZ MIPS: {metrics.hiz_mip_count}  SSRT PASSES: {metrics.ssrt_pass_count}  "
            f"TESTS {metrics.ssrt_coarse_tests}/{metrics.ssrt_fine_tests}",
            f"SSRT HITS: {metrics.ssrt_confirmed_hits}  VOL PASSES: {metrics.volumetric_passes}",
            f"PARTICLES: {metrics.particle_active_particles} "
            f"({metrics.particle_active_emitters} EMITTERS)",
            f"DEBUG VIEW: {metrics.debug_view}",
            f"BACKEND: {metrics.gpu_backend}  MAX TEX {metrics.max_texture_size}  "
            f"COMPUTE {'ON' if metrics.compute else 'OFF'}",
        ]
        return tuple(lines)

    def _build_option_panels(
        self,
        sections: list[tuple[str, tuple[DebugOption, ...], Any]],
        *,
        title_prefix: str,
        color: tuple[float, float, float, float],
        empty_message: str,
    ) -> list[DebugOverlayPanel]:
        """Build categorized panels from an option list (graphics menu)."""
        if not sections:
            self._last_rows = []
            return [
                DebugOverlayPanel(
                    title=title_prefix,
                    lines=(empty_message, "", "F1 PERF  F3 CUSTOM  ESC CLOSE"),
                    color=color,
                )
            ]
        panels: list[DebugOverlayPanel] = []
        rows: list[tuple[int, int, int]] = []
        total_interactive = sum(
            1
            for _, options, _ in sections
            for option in options
            if option.is_interactive()
        )
        self._selection = self._clamped(self._selection, total_interactive)
        interactive_cursor = 0
        last_panel_index = len(sections) - 1
        for panel_index, (name, options, _) in enumerate(sections):
            lines: list[str] = []
            highlight = -1
            for line_index, option in enumerate(options):
                lines.append(option.row_text())
                if option.is_interactive():
                    if interactive_cursor == self._selection:
                        highlight = line_index
                    rows.append((panel_index, line_index, interactive_cursor))
                    interactive_cursor += 1
            if panel_index == last_panel_index:
                lines.extend(
                    (
                        "",
                        "UP/DOWN MOVE  LEFT/RIGHT CHANGE  ENTER ACTIVATE",
                        "F1 PERF  F3 CUSTOM  ESC CLOSE",
                    )
                )
            panels.append(
                DebugOverlayPanel(
                    title=f"{title_prefix} - {name}",
                    lines=tuple(lines),
                    color=color,
                    highlight=highlight,
                )
            )
        self._last_rows = rows
        return panels

    def _build_custom_panels(
        self,
        sections: list[tuple[str, tuple[DebugOption, ...], str]],
    ) -> list[DebugOverlayPanel]:
        panels: list[DebugOverlayPanel] = []
        rows: list[tuple[int, int, int]] = []
        total_interactive = sum(
            1
            for _, options, _ in sections
            for option in options
            if option.is_interactive()
        )
        self._selection = self._clamped(self._selection, total_interactive)
        selected = self._selection
        interactive_cursor = 0
        last_panel_index = len(sections) - 1
        for panel_index, (name, options, _) in enumerate(sections):
            lines: list[str] = []
            highlight = -1
            for line_index, option in enumerate(options):
                lines.append(option.row_text())
                if option.is_interactive():
                    if interactive_cursor == selected:
                        highlight = line_index
                    rows.append((panel_index, line_index, interactive_cursor))
                    interactive_cursor += 1
            if panel_index == last_panel_index:
                lines.extend(
                    (
                        "",
                        "UP/DOWN MOVE  LEFT/RIGHT CHANGE  ENTER ACTIVATE",
                        "F1 PERF  F2 GRAPHICS  ESC CLOSE",
                    )
                )
            panels.append(
                DebugOverlayPanel(
                    title=f"CUSTOM [F3] - {name}",
                    lines=tuple(lines),
                    color=_PANEL_COLOR_CUSTOM,
                    highlight=highlight,
                )
            )
        self._last_rows = rows
        return panels

    @staticmethod
    def _clamped(selection: int, count: int) -> int:
        if count <= 0:
            return 0
        return max(0, min(selection, count - 1))


__all__ = [
    "DebugMenuSystem",
    "DebugOverlayPanel",
    "DebugOverlaySnapshot",
    "MENU_OFF",
    "MENU_PERF",
    "MENU_GRAPHICS",
    "MENU_CUSTOM",
]
