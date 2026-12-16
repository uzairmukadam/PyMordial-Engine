"""W3-5 Debug overlay system.

Provides an optional renderer diagnostics overlay displaying:

- FPS
- Frame time in milliseconds
- Render resolution
- Graphics backend
- Active debug view
- Active rendering features
- Draw calls
- Triangle count
- RenderGraph pass execution
- Shader errors
- Framebuffer errors

When disabled, avoids unnecessary text layout, per-frame string construction,
and debug-specific GPU submissions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time


@dataclass(slots=True)
class DebugOverlaySettings:
    enabled: bool = False
    show_fps: bool = True
    show_frame_time: bool = True
    show_resolution: bool = True
    show_backend: bool = True
    show_debug_view: bool = True
    show_features: bool = True
    show_draw_calls: bool = True
    show_triangle_count: bool = True


@dataclass(slots=True)
class DebugOverlayData:
    """Snapshot of diagnostic data for the overlay."""

    fps: float = 0.0
    frame_time_ms: float = 0.0
    width: int = 0
    height: int = 0
    backend: str = ""
    debug_view: str = "none"
    features: list[str] = field(default_factory=list)
    draw_calls: int = 0
    triangle_count: int = 0
    render_graph_passes: int = 0
    shader_errors: int = 0
    framebuffer_errors: int = 0


class DebugOverlay:
    """Manages the debug overlay.

    The overlay is CPU-side text data; actual rendering is delegated to the
    UI/text system. When disabled, no per-frame work occurs.
    """

    def __init__(self) -> None:
        self.settings = DebugOverlaySettings()
        self._data = DebugOverlayData()
        self._last_time = time.perf_counter()
        self._frame_count = 0
        self._accumulated_time = 0.0

    def begin_frame(self) -> None:
        """Call at the start of each frame to track timing."""
        if not self.settings.enabled:
            return
        now = time.perf_counter()
        dt = now - self._last_time
        self._last_time = now
        self._accumulated_time += dt
        self._frame_count += 1
        if self._accumulated_time >= 0.25:
            self._data.fps = self._frame_count / self._accumulated_time
            self._data.frame_time_ms = (self._accumulated_time / self._frame_count) * 1000.0
            self._frame_count = 0
            self._accumulated_time = 0.0

    def update_data(
        self,
        width: int,
        height: int,
        backend: str,
        debug_view: str,
        features: list[str],
        draw_calls: int,
        triangle_count: int,
        render_graph_passes: int = 0,
        shader_errors: int = 0,
        framebuffer_errors: int = 0,
    ) -> None:
        """Update overlay data from renderer diagnostics."""
        if not self.settings.enabled:
            return
        self._data.width = width
        self._data.height = height
        self._data.backend = backend
        self._data.debug_view = debug_view
        self._data.features = list(features)
        self._data.draw_calls = draw_calls
        self._data.triangle_count = triangle_count
        self._data.render_graph_passes = render_graph_passes
        self._data.shader_errors = shader_errors
        self._data.framebuffer_errors = framebuffer_errors

    def get_lines(self) -> list[str]:
        """Return the overlay text lines, or an empty list when disabled."""
        if not self.settings.enabled:
            return []
        lines = []
        if self.settings.show_fps:
            lines.append(f"FPS: {self._data.fps:.1f}")
        if self.settings.show_frame_time:
            lines.append(f"Frame: {self._data.frame_time_ms:.2f} ms")
        if self.settings.show_resolution:
            lines.append(f"Resolution: {self._data.width}x{self._data.height}")
        if self.settings.show_backend:
            lines.append(f"Backend: {self._data.backend}")
        if self.settings.show_debug_view:
            lines.append(f"Debug View: {self._data.debug_view}")
        if self.settings.show_features and self._data.features:
            lines.append("Features: " + ", ".join(self._data.features))
        if self.settings.show_draw_calls:
            lines.append(f"Draw Calls: {self._data.draw_calls}")
        if self.settings.show_triangle_count:
            lines.append(f"Triangles: {self._data.triangle_count}")
        if self._data.render_graph_passes:
            lines.append(f"Graph Passes: {self._data.render_graph_passes}")
        if self._data.shader_errors:
            lines.append(f"Shader Errors: {self._data.shader_errors}")
        if self._data.framebuffer_errors:
            lines.append(f"FB Errors: {self._data.framebuffer_errors}")
        return lines

    def shutdown(self) -> None:
        self.settings.enabled = False


__all__ = [
    "DebugOverlaySettings",
    "DebugOverlayData",
    "DebugOverlay",
]
