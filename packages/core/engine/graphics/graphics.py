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
    DisplayConfig,
    DisplayMetrics,
    GraphicsDevice,
    ScalingMode,
    WindowMode,
    WindowPresenter,
    compute_render_size,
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
        self._display_metrics = DisplayMetrics(
            window_size=(width, height),
            drawable_size=(width, height),
            render_size=(width, height),
        )
        self.resources = ResourceManager(vfs=VFS(), tasks=TaskSystem())
        self.vfs = self.resources.vfs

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

    def apply_display_config(self, config: DisplayConfig) -> DisplayMetrics:
        """Apply a display configuration and return resolved metrics.

        Ordering:
          1. If the presenter implements ``apply_display_config``, call it and
             use the returned ``DisplayMetrics``.
          2. Else if the presenter implements ``resize_window``, call it and
             build fallback metrics.
          3. Compute ``render_size`` via ``compute_render_size``.
          4. Update ``_width``/``_height`` to ``drawable_size``.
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

        # Compute render size from drawable size + configured scale.
        scale = config.scaling.scale if config.scaling else 1.0
        render_w, render_h = compute_render_size(
            metrics.drawable_size[0],
            metrics.drawable_size[1],
            scale,
        )
        next_generation = self._display_metrics.generation + 1
        metrics = DisplayMetrics(
            window_size=metrics.window_size,
            drawable_size=metrics.drawable_size,
            render_size=(render_w, render_h),
            dpi_scale=metrics.dpi_scale,
            active_refresh_hz=metrics.active_refresh_hz,
            active_color_space=config.color_space or ColorSpace(),
            generation=max(next_generation, int(metrics.generation)),
        )

        self._display_config = config
        self._display_metrics = metrics
        self._width = metrics.drawable_size[0]
        self._height = metrics.drawable_size[1]

        # Device resize happens AFTER the window/presenter step.
        self._device.resize(self._width, self._height)
        return metrics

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
        scale = config.scaling.scale if config.scaling else 1.0
        render_w, render_h = compute_render_size(width, height, scale)
        self._display_config = DisplayConfig(
            window_width=width,
            window_height=height,
            window_mode=config.window_mode,
            scaling=config.scaling,
            color_space=config.color_space,
            vsync=config.vsync,
            max_refresh_hz=config.max_refresh_hz,
        )
        self._display_metrics = DisplayMetrics(
            window_size=(width, height),
            drawable_size=(width, height),
            render_size=(render_w, render_h),
            dpi_scale=self._display_metrics.dpi_scale,
            active_refresh_hz=self._display_metrics.active_refresh_hz,
            active_color_space=config.color_space or ColorSpace(),
            generation=self._display_metrics.generation + 1,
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
        return handle

    def destroy_mesh(self, handle: MeshHandle) -> None:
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
        # Default Core CPU mesh layout: position float3, normal float3, uv float2
        attrs = [
            ("position", VertexFormat.FLOAT3, 0),
            ("normal", VertexFormat.FLOAT3, 12),
            ("uv0", VertexFormat.FLOAT2, 24),
        ]
        return VertexLayout(
            attributes=tuple(
                VertexAttribute(name=name, format=fmt, slot=i, offset=off)
                for i, (name, fmt, off) in enumerate(attrs)
            ),
            stride=32,
        )


__all__ = ["Graphics"]
