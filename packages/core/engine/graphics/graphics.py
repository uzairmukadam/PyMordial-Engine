"""High-level Graphics API.

Graphics owns GPU resource lifetime and provides the frame rendering surface.
It wraps a GraphicsDevice supplied explicitly or by outer composition and exposes
backend-neutral handles.

Resources (CPU) must not import Graphics. Graphics imports CPU resource
datatypes (CpuMesh, CpuTexture) only for GPU conversion.
"""

from __future__ import annotations

from typing import Optional

from engine.graphics.device import (
    ColorSpace,
    DisplayCapabilities,
    DisplayConfig,
    DisplayMetrics,
    FramePacer,
    GraphicsDevice,
    ScalingMode,
    WindowMode,
    WindowPresenter,
    resolve_render_size,
    resolve_vsync_mode,
)
from engine.graphics.handles import (
    MeshHandle,
    NULL_HANDLE,
    RenderTargetHandle,
    ShaderHandle,
    TextureHandle,
)
from engine.graphics.types import (
    GraphicsCapabilities,
    PrimitiveTopology,
    ShaderStage,
    TextureFormat,
    TextureUsage,
    VertexAttribute,
    VertexFormat,
    VertexLayout,
)
from engine.resources.identity import ResourceKey
from engine.resources.manager import ResourceManager
from engine.resources.mesh import CpuMesh
from engine.resources.texture import CpuTexture
from engine.resources.vfs import VFS
from engine.tasks.system import TaskSystem
from engine.runtime.composition import create_default_device


_DEFAULT_CPU_MESH_LAYOUT: Optional[VertexLayout] = None


class Graphics:
    """High-level graphics service.

    Owns a GraphicsDevice and GPU resource tables. Provides conversion from
    CPU resources (CpuMesh, CpuTexture) to GPU handles.
    """

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        headless: bool = False,
        device: Optional[GraphicsDevice] = None,
        presenter: Optional[WindowPresenter] = None,
    ) -> None:
        if device is not None and not isinstance(device, GraphicsDevice):
            raise TypeError("Graphics device must implement GraphicsDevice")
        if device is None:
            device = create_default_device(
                "graphics",
                width=width,
                height=height,
                headless=headless,
                presenter=presenter,
            )
        self._device: GraphicsDevice = device
        self._width = width
        self._height = height
        self._headless = headless
        self._presenter = presenter
        self._started = False
        self._display_config = DisplayConfig(window_width=width, window_height=height)
        self._frame_pacer = FramePacer(target_fps=0.0)
        init_dpi = 1.0
        init_refresh = 0.0
        init_display_idx = 0
        if presenter is not None and hasattr(presenter, "query_capabilities"):
            try:
                caps = presenter.query_capabilities()
                if isinstance(caps, dict):
                    init_dpi = max(0.25, float(caps.get("dpi_scale", 1.0) or 1.0))
                    init_refresh = float(caps.get("desktop_refresh_hz", 0.0) or 0.0)
                    init_display_idx = int(caps.get("display_index", 0) or 0)
            except Exception:
                pass
        self._display_metrics = DisplayMetrics(
            window_size=(width, height),
            drawable_size=(width, height),
            render_size=(width, height),
            dpi_scale=init_dpi,
            active_refresh_hz=init_refresh,
            active_vsync=self._display_config.effective_vsync_mode,
            active_window_mode=self._display_config.window_mode.kind,
            active_fps_limit=self._display_config.fps_limit,
            display_index=init_display_idx,
        )
        self.resources = ResourceManager(vfs=VFS(), tasks=TaskSystem())
        self.vfs = self.resources.vfs
        # Optional Core debug menu attached by Application when enabled.
        self.debug_menu = None
        self._mesh_bounds: dict[object, tuple] = {}
        self._mesh_cpu: dict[object, object] = {}

    # ------------------------------------------------------------------ lifecycle
    @property
    def device(self) -> GraphicsDevice:
        return self._device

    @property
    def capabilities(self) -> GraphicsCapabilities:
        return self._device.capabilities()

    @property
    def width(self) -> int:
        return self._width

    @property
    def height(self) -> int:
        return self._height

    @property
    def headless(self) -> bool:
        return self._headless

    @property
    def display_config(self) -> DisplayConfig:
        return self._display_config

    @property
    def display_metrics(self) -> DisplayMetrics:
        return self._display_metrics

    @property
    def presenter(self) -> Optional[WindowPresenter]:
        return self._presenter

    # Logical/display window dimensions (window pixels).
    @property
    def display_width(self) -> int:
        return int(self._display_metrics.window_size[0])

    @property
    def display_height(self) -> int:
        return int(self._display_metrics.window_size[1])

    # Actual drawable/framebuffer dimensions (physical pixels).
    @property
    def framebuffer_width(self) -> int:
        return int(self._display_metrics.drawable_size[0])

    @property
    def framebuffer_height(self) -> int:
        return int(self._display_metrics.drawable_size[1])

    # Offscreen render-buffer dimensions (after render scale).
    @property
    def render_width(self) -> int:
        return int(self._display_metrics.render_size[0])

    @property
    def render_height(self) -> int:
        return int(self._display_metrics.render_size[1])

    @property
    def frame_pacer(self) -> FramePacer:
        return self._frame_pacer

    def _effective_pace_fps(self, config: DisplayConfig) -> float:
        """Compute effective FPS cap from DisplayConfig."""
        if config.fps_limit > 0.0:
            return float(config.fps_limit)
        if config.effective_vsync_mode == "off" and config.max_refresh_hz > 0.0:
            return float(config.max_refresh_hz)
        return 0.0

    def query_display_capabilities(self) -> dict:
        """Return raw display capability dictionary from the active presenter."""
        presenter = self._presenter
        if presenter is not None and hasattr(presenter, "query_capabilities"):
            try:
                data = presenter.query_capabilities()
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {
            "desktop_size": (self._width, self._height),
            "desktop_refresh_hz": self._display_metrics.active_refresh_hz,
            "display_index": self._display_metrics.display_index,
            "display_count": 1,
            "display_name": "",
            "supported_modes": [],
            "resolutions": [(self._width, self._height)],
            "refresh_rates": (
                [self._display_metrics.active_refresh_hz]
                if self._display_metrics.active_refresh_hz > 0.0
                else []
            ),
            "dpi_scale": self._display_metrics.dpi_scale,
            "supports_vsync": False,
            "supports_adaptive_vsync": False,
            "supports_borderless": False,
            "supports_fullscreen": False,
            "supports_dpi_scaling": False,
        }

    def display_capabilities(self) -> DisplayCapabilities:
        """Return structured display capabilities for the active monitor."""
        return DisplayCapabilities.from_dict(self.query_display_capabilities())

    def supported_resolutions(self) -> tuple[tuple[int, int], ...]:
        """Return sorted unique resolutions supported by the active display."""
        return self.display_capabilities().resolutions

    def supported_refresh_rates(
        self,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> tuple[float, ...]:
        """Return sorted unique refresh rates (optionally filtered by resolution)."""
        caps = self.display_capabilities()
        if width is not None and height is not None:
            return caps.refresh_rates_for_resolution(width, height)
        return caps.refresh_rates

    def apply_display_config(self, config: DisplayConfig) -> DisplayMetrics:
        """Apply a display configuration and return resolved metrics.

        Ordering:
          1. If the presenter implements ``apply_display_config``, call it and
             use the returned ``DisplayMetrics``.
          2. Else if the presenter implements ``resize_window``, call it and
             build fallback metrics.
          3. Compute ``render_size`` via ``compute_render_size`` using
             ``resolve_effective_scale``.
          4. Update ``_width``/``_height`` to ``drawable_size`` and sync the
             frame pacer.
          5. Call ``self._device.resize(drawable_w, drawable_h)`` AFTER the
             window/presenter step.

        ``generation`` is incremented monotonically on every call.
        """
        presenter = self._presenter
        metrics: Optional[DisplayMetrics] = None

        if presenter is not None and hasattr(presenter, "apply_display_config"):
            metrics = presenter.apply_display_config(config)
        elif presenter is not None and hasattr(presenter, "resize_window"):
            presenter.resize_window(config.window_width, config.window_height)
            metrics = DisplayMetrics(
                window_size=(config.window_width, config.window_height),
                drawable_size=(config.window_width, config.window_height),
            )

        if metrics is None:
            metrics = DisplayMetrics(
                window_size=(config.window_width, config.window_height),
                drawable_size=(config.window_width, config.window_height),
            )

        # Compute render size from drawable size + configured scaling.
        render_w, render_h = resolve_render_size(
            metrics.drawable_size[0],
            metrics.drawable_size[1],
            config.scaling,
        )
        next_generation = self._display_metrics.generation + 1
        active_vsync = (
            getattr(metrics, "active_vsync", None)
            or config.effective_vsync_mode
        )
        active_mode = (
            getattr(metrics, "active_window_mode", None)
            or config.window_mode.kind
        )
        metrics = DisplayMetrics(
            window_size=metrics.window_size,
            drawable_size=metrics.drawable_size,
            render_size=(render_w, render_h),
            dpi_scale=metrics.dpi_scale,
            active_refresh_hz=metrics.active_refresh_hz,
            active_color_space=config.color_space or ColorSpace(),
            generation=max(next_generation, int(metrics.generation)),
            active_vsync=str(active_vsync),
            active_window_mode=str(active_mode),
            active_fps_limit=float(config.fps_limit),
            display_index=int(getattr(metrics, "display_index", config.display_index)),
        )

        self._display_config = config
        self._display_metrics = metrics
        self._width = metrics.drawable_size[0]
        self._height = metrics.drawable_size[1]
        self._frame_pacer.target_fps = self._effective_pace_fps(config)
        self._frame_pacer.reset()

        # Device resize happens AFTER the window/presenter step.
        self._device.resize(self._width, self._height)
        return metrics

    def sync_drawable_size(
        self,
        width: int,
        height: int,
        *,
        window_size: Optional[tuple[int, int]] = None,
        dpi_scale: Optional[float] = None,
        refresh_hz: Optional[float] = None,
        display_index: Optional[int] = None,
    ) -> DisplayMetrics:
        """Synchronize metrics and GPU viewport after a passive OS window resize.

        Unlike ``apply_display_config``, this does NOT call back into the
        window presenter (avoiding ``set_mode`` recursion/flicker during live
        window dragging or maximize/restore events). Non-positive sizes
        (e.g. minimized windows) are ignored and existing metrics are returned.
        """
        drawable_w = int(width)
        drawable_h = int(height)
        if drawable_w <= 0 or drawable_h <= 0:
            return self._display_metrics

        config = self._display_config
        render_w, render_h = resolve_render_size(drawable_w, drawable_h, config.scaling)
        win_size = (
            (max(1, int(window_size[0])), max(1, int(window_size[1])))
            if window_size is not None
            else (drawable_w, drawable_h)
        )
        next_dpi = (
            max(0.25, float(dpi_scale))
            if dpi_scale is not None
            else self._display_metrics.dpi_scale
        )
        next_hz = (
            float(refresh_hz)
            if refresh_hz is not None
            else self._display_metrics.active_refresh_hz
        )
        next_disp = (
            max(0, int(display_index))
            if display_index is not None
            else self._display_metrics.display_index
        )

        self._display_config = config.with_updates(
            window_width=win_size[0],
            window_height=win_size[1],
            display_index=next_disp,
        )
        self._display_metrics = DisplayMetrics(
            window_size=win_size,
            drawable_size=(drawable_w, drawable_h),
            render_size=(render_w, render_h),
            dpi_scale=next_dpi,
            active_refresh_hz=next_hz,
            active_color_space=config.color_space or ColorSpace(),
            generation=self._display_metrics.generation + 1,
            active_vsync=self._display_metrics.active_vsync,
            active_window_mode=self._display_metrics.active_window_mode,
            active_fps_limit=self._display_metrics.active_fps_limit,
            display_index=next_disp,
        )
        self._width = drawable_w
        self._height = drawable_h
        if self._presenter is not None and hasattr(self._presenter, "sync_window_size"):
            try:
                self._presenter.sync_window_size(win_size[0], win_size[1])
            except Exception:
                pass
        self._frame_pacer.reset()
        self._device.resize(drawable_w, drawable_h)
        return self._display_metrics

    # ------------------------------------------------------------------ display convenience setters
    def set_resolution(self, width: int, height: int) -> DisplayMetrics:
        """Change window/display resolution while preserving all other settings."""
        return self.apply_display_config(
            self._display_config.with_updates(
                window_width=max(1, int(width)),
                window_height=max(1, int(height)),
            )
        )

    def set_render_scale(
        self,
        scale: float,
        *,
        kind: Optional[str] = None,
        upscale_filter: Optional[str] = None,
        preserve_aspect: Optional[bool] = None,
    ) -> DisplayMetrics:
        """Change internal render resolution scale while preserving window size."""
        cur = self._display_config.scaling or ScalingMode()
        s = max(0.25, min(4.0, float(scale)))
        if kind is not None:
            next_kind = kind
        elif str(cur.kind).lower() == "resolution":
            next_kind = "resolution"
        else:
            next_kind = "none" if abs(s - 1.0) < 1e-4 else "fractional"
        next_scaling = ScalingMode(
            kind=next_kind,
            scale=s,
            upscale_filter=cur.upscale_filter if upscale_filter is None else upscale_filter,
            preserve_aspect=cur.preserve_aspect if preserve_aspect is None else bool(preserve_aspect),
            reference_resolution=cur.reference_resolution,
        )
        return self.apply_display_config(
            self._display_config.with_updates(scaling=next_scaling)
        )

    def set_main_resolution(
        self,
        width: int,
        height: int,
        scale: Optional[float] = None,
    ) -> DisplayMetrics:
        """Set an independent internal 'main' resolution rendered at ``scale``.

        The window/display resolution stays unchanged; rendering happens at
        ``(width, height) * scale`` and is presented up/downscaled to the window.
        """
        cur = self._display_config.scaling or ScalingMode()
        next_scaling = ScalingMode(
            kind="resolution",
            scale=cur.scale if scale is None else float(scale),
            upscale_filter=cur.upscale_filter,
            preserve_aspect=cur.preserve_aspect,
            reference_resolution=(max(1, int(width)), max(1, int(height))),
        )
        return self.apply_display_config(
            self._display_config.with_updates(scaling=next_scaling)
        )

    def set_output_refresh_rate(self, refresh_hz: float) -> DisplayMetrics:
        """Request an output display refresh rate (0 = display default)."""
        return self.apply_display_config(
            self._display_config.with_updates(refresh_hz=max(0.0, float(refresh_hz)))
        )

    def set_window_mode(self, mode: WindowMode) -> DisplayMetrics:
        """Change window mode (windowed/borderless/fullscreen) preserving settings."""
        return self.apply_display_config(
            self._display_config.with_updates(window_mode=mode)
        )

    def set_vsync(self, vsync: bool | str) -> DisplayMetrics:
        """Set vsync by bool or mode string ('off', 'on', 'adaptive')."""
        if isinstance(vsync, str):
            mode = resolve_vsync_mode(True, vsync)
            return self.apply_display_config(
                self._display_config.with_updates(
                    vsync=(mode != "off"),
                    vsync_mode=mode,
                )
            )
        enabled = bool(vsync)
        return self.apply_display_config(
            self._display_config.with_updates(
                vsync=enabled,
                vsync_mode="on" if enabled else "off",
            )
        )

    def set_fps_limit(self, fps_limit: float) -> DisplayMetrics:
        """Set software frame rate cap (0 = unlimited)."""
        return self.apply_display_config(
            self._display_config.with_updates(fps_limit=max(0.0, float(fps_limit)))
        )

    def set_refresh_rate(self, refresh_hz: float) -> DisplayMetrics:
        """Set preferred monitor refresh rate (0 = display default)."""
        return self.apply_display_config(
            self._display_config.with_updates(max_refresh_hz=max(0.0, float(refresh_hz)))
        )

    def set_display_index(self, display_index: int) -> DisplayMetrics:
        """Move the window to another monitor index."""
        return self.apply_display_config(
            self._display_config.with_updates(display_index=max(0, int(display_index)))
        )

    def start(self) -> None:
        if self._started:
            return
        self._started = True

    def resize(self, width: int, height: int) -> None:
        """Backward-compatible resize.

        Updates the logical size, display metrics and notifies the device.
        Does not touch the window backend; use ``apply_display_config`` for
        full display changes. Preserves the current scaling/color-space/vsync
        configuration.
        """
        width = max(1, int(width))
        height = max(1, int(height))
        self._width = width
        self._height = height
        config = self._display_config
        render_w, render_h = resolve_render_size(width, height, config.scaling)
        self._display_config = config.with_updates(
            window_width=width,
            window_height=height,
        )
        self._display_metrics = DisplayMetrics(
            window_size=(width, height),
            drawable_size=(width, height),
            render_size=(render_w, render_h),
            dpi_scale=self._display_metrics.dpi_scale,
            active_refresh_hz=self._display_metrics.active_refresh_hz,
            active_color_space=config.color_space or ColorSpace(),
            generation=self._display_metrics.generation + 1,
            active_vsync=self._display_metrics.active_vsync,
            active_window_mode=self._display_metrics.active_window_mode,
            active_fps_limit=self._display_metrics.active_fps_limit,
            display_index=self._display_metrics.display_index,
        )
        self._device.resize(width, height)

    def shutdown(self) -> None:
        if not self._started:
            return
        self._device.shutdown()
        self._started = False

    # ------------------------------------------------------------------ CPU -> GPU
    def create_mesh_from_cpu(self, cpu_mesh: CpuMesh, topology: PrimitiveTopology = PrimitiveTopology.TRIANGLES) -> MeshHandle:
        """Upload a Core CpuMesh to the GPU and return a MeshHandle."""
        layout = self._cpu_mesh_layout(cpu_mesh)
        handle = self._device.create_mesh(
            vertex_layout=layout,
            vertex_count=cpu_mesh.vertex_count,
            index_count=cpu_mesh.index_count,
            topology=topology,
        )
        self._device.update_mesh_vertices(handle, cpu_mesh.vertex_bytes)
        if cpu_mesh.is_indexed:
            self._device.update_mesh_indices(handle, cpu_mesh.index_bytes)
        if cpu_mesh.bounds is not None:
            self._mesh_bounds[handle] = (
                tuple(cpu_mesh.bounds.aabb_min),
                tuple(cpu_mesh.bounds.aabb_max),
            )
        self._mesh_cpu[handle] = cpu_mesh
        return handle

    def mesh_bounds(self, handle: MeshHandle):
        """Return cached local AABB ``(min_xyz, max_xyz)`` for a mesh, or None."""
        return self._mesh_bounds.get(handle)

    def cpu_mesh(self, handle: MeshHandle):
        """Return the cached CPU mesh data for a GPU mesh, or None."""
        return self._mesh_cpu.get(handle)

    def destroy_mesh(self, handle: MeshHandle) -> None:
        self._mesh_bounds.pop(handle, None)
        self._mesh_cpu.pop(handle, None)
        self._device.destroy_mesh(handle)

    def create_texture_from_cpu(self, cpu_texture: CpuTexture, usage: TextureUsage = TextureUsage.SAMPLED) -> TextureHandle:
        """Upload a Core CpuTexture to the GPU and return a TextureHandle."""
        base = cpu_texture.base
        fmt = TextureFormat.RGBA8_UNORM
        handle = self._device.create_texture(
            format=fmt,
            width=cpu_texture.width,
            height=cpu_texture.height,
            usage=usage,
            mip_levels=cpu_texture.mip_count,
            data=base.data.tobytes(),
        )
        return handle

    def destroy_texture(self, handle: TextureHandle) -> None:
        self._device.destroy_texture(handle)

    def create_render_target(
        self,
        width: int,
        height: int,
        color_format: TextureFormat = TextureFormat.RGBA8_UNORM,
        depth_format: Optional[TextureFormat] = None,
    ) -> RenderTargetHandle:
        return self._device.create_render_target(width, height, color_format, depth_format)

    def create_depth_target(
        self,
        width: int,
        height: int,
        depth_format: TextureFormat = TextureFormat.DEPTH32_FLOAT,
    ) -> RenderTargetHandle:
        return self._device.create_depth_target(width, height, depth_format)

    def destroy_render_target(self, handle: RenderTargetHandle) -> None:
        self._device.destroy_render_target(handle)

    def create_compute_shader(self, source: str, name: str = "") -> ShaderHandle:
        """Compile a compute shader from source."""
        return self._device.create_shader(stage=ShaderStage.COMPUTE, source=source, name=name)

    def dispatch(self, program: ShaderHandle, group_x: int, group_y: int = 1, group_z: int = 1) -> None:
        """Dispatch a compute shader."""
        self._device.dispatch(program, group_x, group_y, group_z)

    # ------------------------------------------------------------------ frame
    def begin_frame(self) -> None:
        self._device.begin_frame()

    def end_frame(self) -> None:
        self._device.end_frame()
        if not self._headless:
            self._frame_pacer.wait()

    def clear(
        self,
        color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        depth: float = 1.0,
    ) -> None:
        self._device.clear(color, depth)

    def readback(
        self,
        render_target: Optional[RenderTargetHandle] = None,
        width: int = 0,
        height: int = 0,
    ) -> bytes:
        return self._device.readback(render_target, width, height)

    # ------------------------------------------------------------------ CPU mesh layout
    @staticmethod
    def _cpu_mesh_layout(cpu_mesh: CpuMesh) -> VertexLayout:
        # Skinned meshes carry bone indices/weights as float4 attributes.
        names = getattr(cpu_mesh.vertices.dtype, "names", None) or ()
        if "boneIndices" in names and "boneWeights" in names:
            fields = cpu_mesh.vertices.dtype.fields
            attrs = []
            mapping = {
                "position": ("position", VertexFormat.FLOAT3),
                "normal": ("normal", VertexFormat.FLOAT3),
                "uv": ("uv0", VertexFormat.FLOAT2),
                "boneIndices": ("boneIndices", VertexFormat.FLOAT4),
                "boneWeights": ("boneWeights", VertexFormat.FLOAT4),
            }
            for field_name, (attr_name, fmt) in mapping.items():
                if field_name in fields:
                    attrs.append(
                        VertexAttribute(
                            name=attr_name,
                            format=fmt,
                            slot=len(attrs),
                            offset=int(fields[field_name][1]),
                        )
                    )
            return VertexLayout(
                attributes=tuple(attrs), stride=int(cpu_mesh.vertices.dtype.itemsize)
            )
        # Default Core CPU mesh layout: position float3, normal float3, uv float2
        global _DEFAULT_CPU_MESH_LAYOUT
        if _DEFAULT_CPU_MESH_LAYOUT is None:
            attrs = [
                ("position", VertexFormat.FLOAT3, 0),
                ("normal", VertexFormat.FLOAT3, 12),
                ("uv0", VertexFormat.FLOAT2, 24),
            ]
            _DEFAULT_CPU_MESH_LAYOUT = VertexLayout(
                attributes=tuple(
                    VertexAttribute(name=name, format=fmt, slot=i, offset=off)
                    for i, (name, fmt, off) in enumerate(attrs)
                ),
                stride=32,
            )
        return _DEFAULT_CPU_MESH_LAYOUT


__all__ = ["Graphics"]
