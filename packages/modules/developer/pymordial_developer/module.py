from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from engine import Module, build_manifest

from .console import DeveloperConsole
from .diagnostics import DiagnosticRegistry


@dataclass(frozen=True, slots=True)
class DeveloperOverlayPanel:
    """One text panel in a developer overlay snapshot."""

    title: str
    lines: tuple[str, ...] = ()
    color: tuple[float, float, float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.lines, tuple):
            object.__setattr__(self, "lines", tuple(str(line) for line in self.lines))


@dataclass(frozen=True, slots=True)
class DeveloperOverlaySnapshot:
    """Explicit dev-only overlay submission snapshot.

    Produced only when developer tools are enabled and at least one dev
    panel/overlay is active. When dev tools are disabled (or every panel is
    off) ``DeveloperModule.overlay_submission()`` returns ``None`` so release
    builds submit zero overlay data.
    """

    mode: str = "off"
    panels: tuple[DeveloperOverlayPanel, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.panels, tuple):
            object.__setattr__(self, "panels", tuple(self.panels))

    @property
    def is_empty(self) -> bool:
        return not any(panel.title or panel.lines for panel in self.panels)

    @property
    def line_count(self) -> int:
        return sum(len(panel.lines) for panel in self.panels)

    @property
    def lines(self) -> tuple[str, ...]:
        result: list[str] = []
        for panel in self.panels:
            if panel.title:
                result.append(panel.title)
            result.extend(panel.lines)
        return tuple(result)


# Convenience aliases for callers that refer to the overlay contract directly.
OverlayPanel = DeveloperOverlayPanel
OverlaySnapshot = DeveloperOverlaySnapshot


def _fmt_color_space(value: object) -> str:
    return _fmt(value, "srgb").upper()


def _fmt(value: object, default: str = "n/a") -> str:
    if value is None:
        return default
    if isinstance(value, bool):
        return "ON" if value else "OFF"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


class DeveloperModule(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.developer",
        entry="pymordial_developer.module:DeveloperModule",
        description="Developer diagnostics, snapshots and command model",
    )

    _OVERLAY_MODES = ("off", "basic", "detailed")

    def __init__(self, app=None, dev_enabled: bool = False) -> None:
        self.registry = DiagnosticRegistry()
        self.console = DeveloperConsole(getattr(app, "config_registry", None))
        self.app = app
        self._dev_enabled = bool(dev_enabled)
        self._overlay_mode = "off"
        self._graphics_panel_open = False
        self._module_panel_open = False

    @property
    def dev_enabled(self) -> bool:
        return self._dev_enabled

    @property
    def overlay_mode(self) -> str:
        """Current F1 overlay mode: ``"off"``, ``"basic"``, or ``"detailed"``.

        Always ``"off"`` when developer tools are disabled.
        """
        return self._overlay_mode if self._dev_enabled else "off"

    @property
    def graphics_panel_open(self) -> bool:
        """Whether the F2 graphics/display panel is open.

        Always ``False`` when developer tools are disabled.
        """
        return self._graphics_panel_open if self._dev_enabled else False

    @property
    def module_panel_open(self) -> bool:
        """Whether the F3 module/game debug panel is open.

        Always ``False`` when developer tools are disabled.
        """
        return self._module_panel_open if self._dev_enabled else False

    def cycle_overlay(self) -> str:
        """Cycle the F1 overlay mode (off -> basic -> detailed -> off).

        A safe no-op when ``dev_enabled`` is ``False``.
        """
        if not self._dev_enabled:
            return "off"
        idx = self._OVERLAY_MODES.index(self._overlay_mode)
        self._overlay_mode = self._OVERLAY_MODES[(idx + 1) % len(self._OVERLAY_MODES)]
        return self._overlay_mode

    def toggle_graphics_panel(self) -> bool:
        """Toggle the F2 graphics/display panel.

        A safe no-op returning ``False`` when ``dev_enabled`` is ``False``.
        """
        if not self._dev_enabled:
            return False
        self._graphics_panel_open = not self._graphics_panel_open
        return self._graphics_panel_open

    def toggle_module_panel(self) -> bool:
        """Toggle the F3 module/game debug panel.

        A safe no-op returning ``False`` when ``dev_enabled`` is ``False``.
        """
        if not self._dev_enabled:
            return False
        self._module_panel_open = not self._module_panel_open
        return self._module_panel_open

    # ------------------------------------------------------------------ overlay snapshot
    def overlay_submission(
        self,
        context: Mapping[str, object] | None = None,
    ) -> DeveloperOverlaySnapshot | None:
        """Build the explicit dev-only overlay snapshot for this frame.

        Returns ``None`` in release mode (``dev_enabled=False``) and whenever
        F1/F2/F3 are all off, so no overlay data or GPU work is produced.
        ``context`` is a renderer-neutral mapping of live runtime status.
        """
        if not self._dev_enabled:
            return None
        if (
            self._overlay_mode == "off"
            and not self._graphics_panel_open
            and not self._module_panel_open
        ):
            return None

        ctx: dict[str, object] = dict(context or {})
        panels: list[DeveloperOverlayPanel] = []
        if self._overlay_mode != "off":
            panels.append(self._build_overlay_panel(ctx))
        if self._graphics_panel_open:
            panels.append(self._build_graphics_panel(ctx))
        if self._module_panel_open:
            panels.append(self._build_module_panel(ctx))
        if not panels:
            return None
        return DeveloperOverlaySnapshot(
            mode=self._overlay_mode,
            panels=tuple(panels),
        )

    def build_overlay_snapshot(
        self,
        context: Mapping[str, object] | None = None,
    ) -> DeveloperOverlaySnapshot | None:
        """Alias for :meth:`overlay_submission`."""
        return self.overlay_submission(context)

    def _build_overlay_panel(self, ctx: dict[str, object]) -> DeveloperOverlayPanel:
        detailed = self._overlay_mode == "detailed"
        title = "DEV OVERLAY [DETAILED]" if detailed else "DEV OVERLAY [BASIC]"
        fps = float(ctx.get("fps", 0.0) or 0.0)
        frame_ms = float(ctx.get("frame_time_ms", 0.0) or 0.0)
        width = int(ctx.get("framebuffer_width", ctx.get("width", 0)) or 0)
        height = int(ctx.get("framebuffer_height", ctx.get("height", 0)) or 0)
        lines = [
            f"FPS: {fps:.1f}",
            f"FRAME: {frame_ms:.2f} MS",
            f"RESOLUTION: {width}X{height}",
            f"DRAW CALLS: {_fmt(ctx.get('draw_calls', 0))}",
        ]
        if detailed:
            lines.extend(
                [
                    f"BACKEND: {_fmt(ctx.get('backend')).upper()}",
                    f"DISPLAY: {_fmt(ctx.get('display_width', width))}X{_fmt(ctx.get('display_height', height))}",
                    f"FRAMEBUFFER: {_fmt(ctx.get('framebuffer_width', width))}X{_fmt(ctx.get('framebuffer_height', height))}",
                    f"RENDER: {_fmt(ctx.get('render_width', width))}X{_fmt(ctx.get('render_height', height))}",
                    f"SCALE: {_fmt(ctx.get('render_scale', 1.0))}X",
                    f"VSYNC: {_fmt(ctx.get('vsync', False))}",
                    f"COLOR SPACE: {_fmt_color_space(ctx.get('color_space', 'srgb'))}",
                    f"DEBUG VIEW: {_fmt(ctx.get('debug_view', 'none'))}",
                    f"PRESENT MODE: {_fmt(ctx.get('presentation_mode', 'hdr_input'))}",
                    f"FEATURES: {_fmt(ctx.get('features_text', ctx.get('features', 'n/a')))}",
                    f"TRIANGLES: {_fmt(ctx.get('triangle_count', 0))}",
                    f"PASSES: {_fmt(ctx.get('render_graph_passes', 0))}",
                    f"SHADER ERRORS: {_fmt(ctx.get('shader_errors', 0))}",
                    f"FB ERRORS: {_fmt(ctx.get('framebuffer_errors', 0))}",
                ]
            )
        return DeveloperOverlayPanel(
            title=title,
            lines=tuple(lines),
            color=(0.35, 0.85, 1.0, 1.0),
        )

    def _build_graphics_panel(self, ctx: dict[str, object]) -> DeveloperOverlayPanel:
        lines = [
            f"DISPLAY: {_fmt(ctx.get('display_width'))}X{_fmt(ctx.get('display_height'))}",
            f"FRAMEBUFFER: {_fmt(ctx.get('framebuffer_width'))}X{_fmt(ctx.get('framebuffer_height'))}",
            f"RENDER: {_fmt(ctx.get('render_width'))}X{_fmt(ctx.get('render_height'))}",
            f"RENDER SCALE: {_fmt(ctx.get('render_scale', 1.0))}X",
            f"WINDOW MODE: {_fmt(ctx.get('window_mode', 'windowed'))}",
            f"VSYNC: {_fmt(ctx.get('vsync', False))}",
            f"COLOR SPACE: {_fmt_color_space(ctx.get('color_space', 'srgb'))}",
            f"REFRESH: {_fmt(ctx.get('refresh_hz', 0.0))} HZ",
            f"BACKEND: {_fmt(ctx.get('backend')).upper()}",
            f"DEBUG VIEW: {_fmt(ctx.get('debug_view', 'none'))}",
        ]
        if "vsync_mode" in ctx:
            lines.append(f"VSYNC MODE: {_fmt(ctx.get('vsync_mode')).upper()}")
        if "fps_limit" in ctx:
            cap = float(ctx.get("fps_limit") or 0.0)
            lines.append(f"FPS LIMIT: {cap:.0f}" if cap > 0.0 else "FPS LIMIT: UNLIMITED")
        if "dpi_scale" in ctx:
            lines.append(f"DPI SCALE: {_fmt(ctx.get('dpi_scale', 1.0))}X")
        if "display_index" in ctx:
            lines.append(f"DISPLAY INDEX: {_fmt(ctx.get('display_index', 0))}")
        return DeveloperOverlayPanel(
            title="GRAPHICS [F2]",
            lines=tuple(lines),
            color=(0.55, 0.95, 0.45, 1.0),
        )

    def _build_module_panel(self, ctx: dict[str, object]) -> DeveloperOverlayPanel:
        lines: list[str] = []
        game = ctx.get("game")
        if isinstance(game, Mapping):
            for key, value in game.items():
                lines.append(f"{str(key).upper()}: {_fmt(value)}")
        elif game is not None:
            lines.append(f"GAME: {_fmt(game)}")
        else:
            lines.append("GAME: n/a")

        modules = ctx.get("modules")
        if isinstance(modules, str):
            module_names = [modules] if modules else []
        elif isinstance(modules, (list, tuple, set)):
            module_names = [str(name) for name in modules]
        else:
            module_names = self._attached_module_ids()
        if module_names:
            lines.append(f"MODULES ({len(module_names)}):")
            lines.extend(f"  {name}" for name in module_names)
        else:
            lines.append("MODULES (0): none")
        return DeveloperOverlayPanel(
            title="MODULE DEBUG [F3]",
            lines=tuple(lines),
            color=(0.95, 0.80, 0.35, 1.0),
        )

    def _attached_module_ids(self) -> list[str]:
        app = self.app
        if app is None:
            return []
        host = getattr(app, "modules", None)
        registry = getattr(host, "registry", None)
        ids = getattr(registry, "ids", None)
        if callable(ids):
            try:
                return [str(module_id) for module_id in ids()]
            except Exception:
                return []
        return []

    def on_attach(self, app) -> None:
        self.app = app
        self.console.config_registry = app.config_registry

    def snapshot(self):
        if self.app is None:
            raise RuntimeError("DeveloperModule is not attached")
        return self.registry.collect_from_app(self.app)

    def register(self, name: str, source) -> None:
        self.registry.register(name, source)

    def unregister(self, name: str) -> bool:
        return self.registry.unregister(name)

    def on_detach(self, app) -> None:
        self.registry._sources.clear()
        self.console.history.clear()


