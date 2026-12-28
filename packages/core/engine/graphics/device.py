"""GraphicsDevice contract.

The GraphicsDevice is the internal surface between the high-level Graphics API
and the backend. It expresses graphics concepts, not renamed OpenGL calls.
Backend objects remain private to the backend module.
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional, Protocol, Sequence

from engine.graphics.handles import (
    BufferHandle,
    MeshHandle,
    NULL_HANDLE,
    RenderTargetHandle,
    SamplerHandle,
    ShaderHandle,
    TextureHandle,
)
from engine.graphics.types import (
    BlendMode,
    BufferType,
    BufferUsage,
    CullMode,
    DepthCompare,
    GraphicsCapabilities,
    PrimitiveTopology,
    ShaderStage,
    TextureFormat,
    TextureUsage,
    VertexLayout,
)


class GraphicsDeviceError(Exception):
    """Raised for GraphicsDevice/backend failures."""


# --------------------------------------------------------------------------- #
# Display contracts
# --------------------------------------------------------------------------- #


STANDARD_RESOLUTIONS: tuple[tuple[int, int], ...] = (
    (640, 480),     # 4:3 VGA
    (800, 600),     # 4:3 SVGA
    (1024, 768),    # 4:3 XGA
    (1280, 720),    # 16:9 HD
    (1280, 800),    # 16:10 WXGA
    (1280, 1024),   # 5:4 SXGA
    (1366, 768),    # 16:9 Laptop HD
    (1440, 900),    # 16:10 WXGA+
    (1600, 900),    # 16:9 HD+
    (1680, 1050),   # 16:10 WSXGA+
    (1920, 1080),   # 16:9 FHD
    (1920, 1200),   # 16:10 WUXGA
    (2560, 1080),   # 21:9 UW-FHD
    (2560, 1440),   # 16:9 QHD
    (2560, 1600),   # 16:10 WQXGA
    (3440, 1440),   # 21:9 UW-QHD
    (3840, 1600),   # 21:9 UW-QHD+
    (3840, 2160),   # 16:9 4K UHD
    (5120, 1440),   # 32:9 DQHD
    (5120, 2160),   # 21:9 5K2K
    (5120, 2880),   # 16:9 5K
    (7680, 4320),   # 16:9 8K UHD
)

_VALID_VSYNC_MODES = ("off", "on", "adaptive")
_VALID_UPSCALE_FILTERS = ("linear", "nearest")


def resolve_vsync_mode(vsync: bool, vsync_mode: str = "") -> str:
    """Resolve effective vsync mode ('off', 'on', or 'adaptive')."""
    mode = str(vsync_mode or "").strip().lower()
    if mode in _VALID_VSYNC_MODES:
        return mode
    return "on" if bool(vsync) else "off"


@dataclass(frozen=True)
class WindowMode:
    """How the window should be managed by the window backend.

    Supported modes:
      - Windowed: ``fullscreen=False, borderless=False``
      - Borderless window: ``fullscreen=False, borderless=True``
      - Borderless fullscreen: ``fullscreen=True, exclusive=False``
      - Exclusive fullscreen: ``fullscreen=True, exclusive=True``
    """

    borderless: bool = False
    fullscreen: bool = False
    always_on_top: bool = False
    resizable: bool = True
    exclusive: bool = False

    @property
    def kind(self) -> str:
        """Canonical mode name: 'windowed', 'borderless', or 'fullscreen'."""
        if self.fullscreen and self.exclusive:
            return "fullscreen"
        if self.borderless or self.fullscreen:
            return "borderless"
        return "windowed"


@dataclass(frozen=True)
class ScalingMode:
    """How the render buffer relates to the drawable/window size.

    ``kind``:
      - ``"none"``: render at the full drawable size.
      - ``"fractional"``: render at ``drawable * scale``.
      - ``"resolution"``: render at ``reference_resolution * scale`` — an
        independent internal ("main") resolution that is then presented to the
        window, decoupled from the window/display resolution.
    """

    kind: str = "none"  # "none", "fractional", "resolution"
    scale: float = 1.0
    upscale_filter: str = "linear"  # "linear" or "nearest"
    preserve_aspect: bool = False
    reference_resolution: Optional[tuple[int, int]] = None

    def __post_init__(self) -> None:
        uf = str(self.upscale_filter or "linear").strip().lower()
        if uf not in _VALID_UPSCALE_FILTERS:
            uf = "linear"
        object.__setattr__(self, "upscale_filter", uf)
        if self.reference_resolution is not None:
            rw, rh = self.reference_resolution
            if int(rw) <= 0 or int(rh) <= 0:
                object.__setattr__(self, "reference_resolution", None)
            else:
                object.__setattr__(
                    self,
                    "reference_resolution",
                    (int(rw), int(rh)),
                )


def resolve_effective_scale(scaling: Optional[ScalingMode]) -> float:
    """Return the effective render scale factor from a ``ScalingMode``.

    Returns 1.0 when scaling is None or ``kind == 'none'``. Clamps fractional
    scales to ``[0.25, 4.0]`` to avoid degenerate or runaway GPU targets.
    """
    if scaling is None or str(scaling.kind or "none").lower() == "none":
        return 1.0
    try:
        value = float(scaling.scale)
    except (TypeError, ValueError):
        return 1.0
    if value <= 0.0:
        return 1.0
    return max(0.25, min(4.0, value))


@dataclass(frozen=True)
class ColorSpace:
    """Color space of the drawable/render targets."""

    name: str = "srgb"  # "srgb" or "linear"


@dataclass(frozen=True)
class DisplayMode:
    """A single hardware-supported display mode."""

    width: int
    height: int
    refresh_hz: float = 0.0

    @property
    def aspect_ratio(self) -> float:
        return float(self.width) / max(float(self.height), 1.0)


@dataclass(frozen=True)
class DisplayCapabilities:
    """Queried capabilities of the active display/monitor."""

    desktop_size: tuple[int, int] = (1280, 720)
    desktop_refresh_hz: float = 60.0
    display_index: int = 0
    display_count: int = 1
    display_name: str = ""
    supported_modes: tuple[DisplayMode, ...] = ()
    resolutions: tuple[tuple[int, int], ...] = ()
    refresh_rates: tuple[float, ...] = ()
    dpi_scale: float = 1.0
    supports_vsync: bool = True
    supports_adaptive_vsync: bool = False
    supports_borderless: bool = True
    supports_fullscreen: bool = True
    supports_dpi_scaling: bool = False

    def refresh_rates_for_resolution(
        self,
        width: int,
        height: int,
    ) -> tuple[float, ...]:
        """Return sorted unique refresh rates supported at ``(width, height)``."""
        rates = sorted({
            round(float(m.refresh_hz), 2)
            for m in self.supported_modes
            if m.width == int(width) and m.height == int(height) and m.refresh_hz > 0.0
        })
        if rates:
            return tuple(rates)
        return self.refresh_rates

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> "DisplayCapabilities":
        """Build a ``DisplayCapabilities`` from a presenter capabilities dict."""
        if not isinstance(data, dict):
            return cls()
        raw_modes = data.get("supported_modes") or ()
        modes: list[DisplayMode] = []
        for entry in raw_modes:
            if isinstance(entry, DisplayMode):
                modes.append(entry)
            elif isinstance(entry, dict):
                w = int(entry.get("width", 0) or 0)
                h = int(entry.get("height", 0) or 0)
                hz = float(entry.get("refresh_hz", 0.0) or 0.0)
                if w > 0 and h > 0:
                    modes.append(DisplayMode(width=w, height=h, refresh_hz=hz))
            elif isinstance(entry, (tuple, list)) and len(entry) >= 2:
                w = int(entry[0])
                h = int(entry[1])
                hz = float(entry[2]) if len(entry) >= 3 else 0.0
                if w > 0 and h > 0:
                    modes.append(DisplayMode(width=w, height=h, refresh_hz=hz))

        desktop = data.get("desktop_size", (1280, 720))
        desktop_size = (int(desktop[0]), int(desktop[1]))
        raw_res = data.get("resolutions")
        if raw_res:
            resolutions = tuple(sorted({(int(r[0]), int(r[1])) for r in raw_res if r[0] > 0 and r[1] > 0}))
        else:
            resolutions = tuple(sorted({(m.width, m.height) for m in modes}))
        raw_rates = data.get("refresh_rates")
        if raw_rates:
            refresh_rates = tuple(sorted({round(float(r), 2) for r in raw_rates if float(r) > 0.0}))
        else:
            refresh_rates = tuple(sorted({round(float(m.refresh_hz), 2) for m in modes if m.refresh_hz > 0.0}))
        return cls(
            desktop_size=desktop_size,
            desktop_refresh_hz=float(data.get("desktop_refresh_hz", 60.0) or 0.0),
            display_index=int(data.get("display_index", 0) or 0),
            display_count=max(1, int(data.get("display_count", 1) or 1)),
            display_name=str(data.get("display_name", "") or ""),
            supported_modes=tuple(modes),
            resolutions=resolutions,
            refresh_rates=refresh_rates,
            dpi_scale=max(0.25, float(data.get("dpi_scale", 1.0) or 1.0)),
            supports_vsync=bool(data.get("supports_vsync", True)),
            supports_adaptive_vsync=bool(data.get("supports_adaptive_vsync", False)),
            supports_borderless=bool(data.get("supports_borderless", True)),
            supports_fullscreen=bool(data.get("supports_fullscreen", True)),
            supports_dpi_scaling=bool(data.get("supports_dpi_scaling", False)),
        )


@dataclass(frozen=True)
class DisplayConfig:
    """Requested display/window configuration.

    Presented to the window backend via ``WindowPresenter.apply_display_config``.
    """

    window_width: int = 1280
    window_height: int = 720
    window_mode: WindowMode = None  # type: ignore[assignment]
    scaling: ScalingMode = None  # type: ignore[assignment]
    color_space: ColorSpace = None  # type: ignore[assignment]
    vsync: bool = True
    max_refresh_hz: float = 0.0
    refresh_hz: float = 0.0
    fps_limit: float = 0.0
    vsync_mode: str = ""
    display_index: int = 0
    min_window_size: tuple[int, int] = (320, 240)

    def __post_init__(self) -> None:
        if self.window_mode is None:
            object.__setattr__(self, "window_mode", WindowMode())
        if self.scaling is None:
            object.__setattr__(self, "scaling", ScalingMode())
        if self.color_space is None:
            object.__setattr__(self, "color_space", ColorSpace())
        if self.fps_limit < 0.0:
            object.__setattr__(self, "fps_limit", 0.0)
        if self.max_refresh_hz < 0.0:
            object.__setattr__(self, "max_refresh_hz", 0.0)
        if self.refresh_hz < 0.0:
            object.__setattr__(self, "refresh_hz", 0.0)
        if self.display_index < 0:
            object.__setattr__(self, "display_index", 0)
        if self.vsync_mode:
            mode = str(self.vsync_mode).strip().lower()
            if mode not in _VALID_VSYNC_MODES:
                mode = "on" if self.vsync else "off"
            object.__setattr__(self, "vsync_mode", mode)
            object.__setattr__(self, "vsync", mode != "off")

    @property
    def effective_vsync_mode(self) -> str:
        """Resolved vsync mode: 'off', 'on', or 'adaptive'."""
        return resolve_vsync_mode(self.vsync, self.vsync_mode)

    @property
    def effective_scale(self) -> float:
        """Resolved render scale factor respecting ``scaling.kind``."""
        return resolve_effective_scale(self.scaling)

    def with_updates(self, **kwargs) -> "DisplayConfig":
        """Return a copy of this config with selected fields replaced."""
        fields = {
            "window_width": self.window_width,
            "window_height": self.window_height,
            "window_mode": self.window_mode,
            "scaling": self.scaling,
            "color_space": self.color_space,
            "vsync": self.vsync,
            "max_refresh_hz": self.max_refresh_hz,
            "refresh_hz": self.refresh_hz,
            "fps_limit": self.fps_limit,
            "vsync_mode": self.vsync_mode,
            "display_index": self.display_index,
            "min_window_size": self.min_window_size,
        }
        fields.update(kwargs)
        return DisplayConfig(**fields)


@dataclass(frozen=True)
class DisplayMetrics:
    """Resolved display/window metrics reported back by the window backend."""

    window_size: tuple[int, int] = (1280, 720)
    drawable_size: tuple[int, int] = (1280, 720)
    render_size: tuple[int, int] = (1280, 720)
    dpi_scale: float = 1.0
    active_refresh_hz: float = 0.0
    active_color_space: ColorSpace = None  # type: ignore[assignment]
    generation: int = 0
    active_vsync: str = "on"
    active_window_mode: str = "windowed"
    active_fps_limit: float = 0.0
    display_index: int = 0

    def __post_init__(self) -> None:
        if self.active_color_space is None:
            object.__setattr__(self, "active_color_space", ColorSpace())


def compute_render_size(
    drawable_width: int,
    drawable_height: int,
    render_scale: float,
    align: int = 1,
) -> tuple[int, int]:
    """Compute the render-buffer size from drawable size and a scale factor.

    Non-positive dimensions are clamped to 1. ``align`` rounds each dimension
    down to a multiple of ``align`` (default 1 = no alignment). Safe for
    0.75x / 1.5x fractional scaling.
    """
    if align < 1:
        align = 1
    scale = max(float(render_scale), 1e-6)
    w = max(1, int(drawable_width * scale))
    h = max(1, int(drawable_height * scale))
    if align > 1:
        w = (w // align) * align
        h = (h // align) * align
        w = max(1, w)
        h = max(1, h)
    return (w, h)


def resolve_render_size(
    drawable_width: int,
    drawable_height: int,
    scaling: Optional[ScalingMode],
    align: int = 1,
) -> tuple[int, int]:
    """Resolve the internal render-buffer size for a scaling configuration.

    Handles ``"none"``, ``"fractional"`` (relative to the drawable) and
    ``"resolution"`` (relative to a fixed reference/main resolution) modes.
    """
    if scaling is None:
        return compute_render_size(drawable_width, drawable_height, 1.0, align)
    kind = str(scaling.kind or "none").strip().lower()
    scale = resolve_effective_scale(scaling)
    if kind == "resolution" and scaling.reference_resolution is not None:
        base_w, base_h = scaling.reference_resolution
        return compute_render_size(int(base_w), int(base_h), scale, align)
    return compute_render_size(drawable_width, drawable_height, scale, align)


def compute_letterbox_viewport(
    drawable_width: int,
    drawable_height: int,
    render_width: int,
    render_height: int,
) -> tuple[int, int, int, int]:
    """Compute a centered aspect-preserving viewport ``(x, y, w, h)``.

    Returns OpenGL bottom-left viewport coordinates that fit ``render_width x
    render_height`` inside ``drawable_width x drawable_height`` without
    stretching (letterboxing or pillarboxing as needed).
    """
    dw = max(1, int(drawable_width))
    dh = max(1, int(drawable_height))
    rw = max(1, int(render_width))
    rh = max(1, int(render_height))
    drawable_aspect = dw / dh
    render_aspect = rw / rh
    if abs(drawable_aspect - render_aspect) < 1e-3:
        return (0, 0, dw, dh)
    if drawable_aspect > render_aspect:
        # Pillarbox: fit height, center horizontally.
        vh = dh
        vw = max(1, min(dw, int(round(vh * render_aspect))))
        vx = (dw - vw) // 2
        return (vx, 0, vw, vh)
    # Letterbox: fit width, center vertically.
    vw = dw
    vh = max(1, min(dh, int(round(vw / render_aspect))))
    vy = (dh - vh) // 2
    return (0, vy, vw, vh)


class FramePacer:
    """High-precision frame rate limiter using hybrid sleep + spin-wait.

    Uses ``time.sleep`` for the bulk of the remaining interval and a short
    busy-wait tail (default 1.5 ms) so OS scheduler wake-up jitter (especially
    on Windows) does not overshoot high refresh targets like 120 / 144 / 240 Hz.
    """

    __slots__ = ("_target_fps", "_target_dt", "_spin_threshold", "_next_deadline")

    def __init__(self, target_fps: float = 0.0, spin_threshold_s: float = 0.0015) -> None:
        self._target_fps = 0.0
        self._target_dt = 0.0
        self._spin_threshold = max(0.0, float(spin_threshold_s))
        self._next_deadline: Optional[float] = None
        self.target_fps = target_fps

    @property
    def target_fps(self) -> float:
        return self._target_fps

    @target_fps.setter
    def target_fps(self, value: float) -> None:
        fps = max(0.0, float(value or 0.0))
        self._target_fps = fps
        self._target_dt = (1.0 / fps) if fps > 0.0 else 0.0
        if self._target_dt <= 0.0:
            self._next_deadline = None

    def reset(self) -> None:
        """Reset frame pacing deadline (e.g. after resize, focus loss, or load)."""
        self._next_deadline = None

    def wait(self, *, clock=None, sleeper=None) -> float:
        """Pace the current frame to ``target_fps`` and return seconds waited."""
        if self._target_dt <= 0.0:
            self._next_deadline = None
            return 0.0
        now_fn = clock or time.perf_counter
        sleep_fn = sleeper or time.sleep
        now = now_fn()
        if self._next_deadline is None:
            self._next_deadline = now + self._target_dt
            deadline = self._next_deadline
        else:
            deadline = self._next_deadline
            # If we fell behind by more than one full frame, re-anchor so we
            # don't burst-render catch-up frames.
            if now >= deadline + self._target_dt:
                self._next_deadline = now + self._target_dt
                return 0.0
            if now >= deadline:
                self._next_deadline = deadline + self._target_dt
                return 0.0
            self._next_deadline = deadline + self._target_dt

        start_wait = now
        remaining = deadline - now
        while remaining > self._spin_threshold:
            sleep_fn(remaining - self._spin_threshold)
            now = now_fn()
            remaining = deadline - now
        while now_fn() < deadline:
            pass
        return max(0.0, now_fn() - start_wait)


class GraphicsDevice:
    """Graphics device contract.

    A concrete backend implements these methods. Higher layers hold a
    GraphicsDevice and never touch backend objects directly.
    """

    # ------------------------------------------------------------------ lifecycle
    def capabilities(self) -> GraphicsCapabilities:
        """Return read-only backend capabilities."""
        raise NotImplementedError

    def gpu_info(self) -> dict[str, str]:
        """Return backend GPU identification info where available.

        Keys are descriptive strings such as ``vendor``, ``device`` and
        ``version``. Backends that cannot query this return an empty dict.
        """
        return {}

    def memory_stats(self) -> dict[str, int]:
        """Return tracked GPU resource memory statistics where available.

        Keys: ``total_bytes``, ``texture_bytes``, ``buffer_bytes``,
        ``mesh_bytes``, ``texture_count``, ``buffer_count``, ``mesh_count``.
        Backends without tracking return zeroes.
        """
        return {
            "total_bytes": 0,
            "texture_bytes": 0,
            "buffer_bytes": 0,
            "mesh_bytes": 0,
            "texture_count": 0,
            "buffer_count": 0,
            "mesh_count": 0,
        }

    def begin_frame(self) -> None:
        """Begin a frame (backend may prepare frame state)."""
        raise NotImplementedError

    def end_frame(self) -> None:
        """End a frame / present to screen."""
        raise NotImplementedError

    def resize(self, width: int, height: int) -> None:
        """Resize the default framebuffer/viewport."""
        raise NotImplementedError

    def clear(
        self,
        color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        depth: float = 1.0,
    ) -> None:
        """Clear the current render target."""
        raise NotImplementedError

    def shutdown(self) -> None:
        """Release all device/backend resources."""
        raise NotImplementedError

    # ------------------------------------------------------------------ buffers
    def create_buffer(
        self,
        buffer_type: BufferType,
        usage: BufferUsage,
        byte_size: int,
        data: Optional[bytes] = None,
    ) -> BufferHandle:
        """Create a GPU buffer."""
        raise NotImplementedError

    def update_buffer(self, handle: BufferHandle, data: bytes, offset: int = 0) -> None:
        """Update buffer contents."""
        raise NotImplementedError

    def destroy_buffer(self, handle: BufferHandle) -> None:
        """Destroy a GPU buffer."""
        raise NotImplementedError

    # ------------------------------------------------------------------ textures
    def create_texture(
        self,
        format: TextureFormat,
        width: int,
        height: int,
        usage: TextureUsage = TextureUsage.SAMPLED,
        mip_levels: int = 1,
        data: Optional[bytes] = None,
    ) -> TextureHandle:
        """Create a GPU texture."""
        raise NotImplementedError

    def update_texture(
        self,
        handle: TextureHandle,
        data: bytes,
        width: int,
        height: int,
        mip_level: int = 0,
    ) -> None:
        """Update texture contents."""
        raise NotImplementedError

    def destroy_texture(self, handle: TextureHandle) -> None:
        """Destroy a GPU texture."""
        raise NotImplementedError

    # ------------------------------------------------------------------ samplers
    def create_sampler(self) -> SamplerHandle:
        raise NotImplementedError

    def destroy_sampler(self, handle: "SamplerHandle") -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------ shaders
    def create_shader(
        self,
        stage: ShaderStage,
        source: str,
        name: str = "",
    ) -> ShaderHandle:
        """Compile a shader stage from source."""
        raise NotImplementedError

    def create_program(
        self,
        stages: dict[ShaderStage, ShaderHandle],
        name: str = "",
    ) -> ShaderHandle:
        """Link shader stages into a program."""
        raise NotImplementedError

    def destroy_shader(self, handle: ShaderHandle) -> None:
        """Destroy a shader or program."""
        raise NotImplementedError

    # ------------------------------------------------------------------ render targets
    def create_render_target(
        self,
        width: int,
        height: int,
        color_format: TextureFormat,
        depth_format: Optional[TextureFormat] = None,
    ) -> RenderTargetHandle:
        raise NotImplementedError

    def create_depth_target(
        self,
        width: int,
        height: int,
        depth_format: TextureFormat = TextureFormat.DEPTH32_FLOAT,
    ) -> RenderTargetHandle:
        """Create a depth-only render target (no colour attachment)."""
        raise NotImplementedError

    def resize_render_target(
        self,
        handle: RenderTargetHandle,
        width: int,
        height: int,
    ) -> None:
        raise NotImplementedError

    def destroy_render_target(self, handle: RenderTargetHandle) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------ meshes
    def create_mesh(
        self,
        vertex_layout: VertexLayout,
        vertex_count: int,
        index_count: int = 0,
        topology: PrimitiveTopology = PrimitiveTopology.TRIANGLES,
    ) -> MeshHandle:
        raise NotImplementedError

    def update_mesh_vertices(self, handle: MeshHandle, data: bytes, offset: int = 0) -> None:
        raise NotImplementedError

    def update_mesh_indices(self, handle: MeshHandle, data: bytes, offset: int = 0) -> None:
        raise NotImplementedError

    def destroy_mesh(self, handle: MeshHandle) -> None:
        raise NotImplementedError

    def mesh_vertex_count(self, handle: MeshHandle) -> int:
        """Return the vertex count of a mesh, or 0 if unknown/invalid."""
        raise NotImplementedError

    def mesh_index_count(self, handle: MeshHandle) -> int:
        """Return the index count of a mesh, or 0 if unknown/invalid."""
        raise NotImplementedError

    # ------------------------------------------------------------------ draw
    def begin_pass(
        self,
        render_target: Optional[RenderTargetHandle] = None,
        clear: bool = True,
        extra_targets: Optional[Sequence[RenderTargetHandle]] = None,
    ) -> None:
        """Begin rendering to ``render_target`` (or the screen when None).

        ``extra_targets`` optionally attaches additional colour targets for
        multiple render targets (MRT): the shader writes location 0 to
        ``render_target`` and locations 1..N to the extra targets in order.
        Backends that cannot support MRT may raise.
        """
        raise NotImplementedError

    def end_pass(self) -> None:
        raise NotImplementedError

    def draw(
        self,
        mesh: MeshHandle,
        program: ShaderHandle,
        vertex_count: int,
        instance_count: int = 1,
        first_vertex: int = 0,
        base_instance: int = 0,
    ) -> None:
        raise NotImplementedError

    def draw_indexed(
        self,
        mesh: MeshHandle,
        program: ShaderHandle,
        index_count: int,
        instance_count: int = 1,
        first_index: int = 0,
        base_vertex: int = 0,
        base_instance: int = 0,
    ) -> None:
        raise NotImplementedError

    def draw_instanced(
        self,
        mesh: MeshHandle,
        program: ShaderHandle,
        instance_buffer: BufferHandle,
        instance_count: int,
        vertex_count: int,
        index_count: int = 0,
    ) -> None:
        """Draw with per-instance vertex data from instance_buffer."""
        raise NotImplementedError

    def dispatch(
        self,
        program: ShaderHandle,
        group_x: int,
        group_y: int = 1,
        group_z: int = 1,
    ) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------ state
    def set_cull_state(self, enabled: bool) -> None:
        """Enable or disable face culling for subsequent draws."""
        raise NotImplementedError

    def set_wireframe(self, enabled: bool) -> None:
        """Enable or disable polygon wireframe rasterization."""
        raise NotImplementedError

    def clear_depth(self, value: float = 1.0) -> None:
        """Clear only the depth buffer of the currently bound target."""
        raise NotImplementedError

    def begin_overlay_pass(
        self,
        width: int,
        height: int,
        scissor: tuple[int, int, int, int] | None = None,
    ) -> None:
        """Begin a 2D overlay pass over the current target without clearing.

        Backends save the current viewport, scissor, blend, depth, cull,
        program and framebuffer state, bind the default target, enable alpha
        blending with depth/cull disabled, and set the viewport/scissor bounds
        (top-left pixel coordinates). ``end_overlay_pass`` restores the saved
        state.
        """
        raise NotImplementedError

    def end_overlay_pass(self) -> None:
        """Restore state saved by ``begin_overlay_pass``."""
        raise NotImplementedError

    def bind_texture(self, texture: TextureHandle, unit: int = 0) -> None:
        """Bind a texture to a texture unit for the current program."""
        raise NotImplementedError

    def set_uniform(self, program: ShaderHandle, name: str, value) -> None:
        """Set a named uniform on the current program."""
        raise NotImplementedError

    # ------------------------------------------------------------------ output
    def readback(
        self,
        render_target: Optional[RenderTargetHandle] = None,
        width: int = 0,
        height: int = 0,
    ) -> bytes:
        """Read current/default render target color pixels as RGBA8 bytes."""
        raise NotImplementedError


class WindowPresenter(Protocol):
    """Minimal presentation contract for the active window backend.

    The window backend that creates and owns the visible window is
    responsible for presenting (buffer swapping) the completed frame.
    Graphics providers must not assume which library owns the window.

    ``resize_window`` and ``apply_display_config`` are optional extensions:
    implementations that do not support runtime display changes may omit them.
    """

    def present(self) -> None:
        """Present the completed frame to the visible window.

        Raises:
            GraphicsDeviceError: if presentation fails.
        """
        ...

    def resize_window(self, width: int, height: int) -> None:
        """Request the window backend resize the window/drawable.

        Optional. Implementations that do not support resizing may omit this.
        """
        ...

    def apply_display_config(self, config: DisplayConfig) -> DisplayMetrics:
        """Apply a display configuration and return the resolved metrics.

        Optional. Implementations that do not support runtime display changes
        may omit this.
        """
        ...

    def query_capabilities(self) -> dict:
        """Return backend-specific presentation capabilities (e.g. refresh rates).

        Optional. Implementations may omit this.
        """
        ...


__all__ = [
    "GraphicsDevice",
    "GraphicsDeviceError",
    "WindowPresenter",
    "WindowMode",
    "ScalingMode",
    "ColorSpace",
    "DisplayMode",
    "DisplayCapabilities",
    "DisplayConfig",
    "DisplayMetrics",
    "FramePacer",
    "STANDARD_RESOLUTIONS",
    "compute_render_size",
    "resolve_render_size",
    "compute_letterbox_viewport",
    "resolve_effective_scale",
    "resolve_vsync_mode",
]
