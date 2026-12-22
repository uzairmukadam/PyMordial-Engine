"""GraphicsDevice contract.

The GraphicsDevice is the internal surface between the high-level Graphics API
and the backend. It expresses graphics concepts, not renamed OpenGL calls.
Backend objects remain private to the backend module.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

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


@dataclass(frozen=True)
class WindowMode:
    """How the window should be managed by the window backend."""

    borderless: bool = False
    fullscreen: bool = False
    always_on_top: bool = False


@dataclass(frozen=True)
class ScalingMode:
    """How the render buffer relates to the drawable/window size."""

    kind: str = "none"  # "none", "fractional"
    scale: float = 1.0


@dataclass(frozen=True)
class ColorSpace:
    """Color space of the drawable/render targets."""

    name: str = "srgb"  # "srgb" or "linear"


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

    def __post_init__(self) -> None:
        if self.window_mode is None:
            object.__setattr__(self, "window_mode", WindowMode())
        if self.scaling is None:
            object.__setattr__(self, "scaling", ScalingMode())
        if self.color_space is None:
            object.__setattr__(self, "color_space", ColorSpace())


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


class GraphicsDevice:
    """Graphics device contract.

    A concrete backend implements these methods. Higher layers hold a
    GraphicsDevice and never touch backend objects directly.
    """

    # ------------------------------------------------------------------ lifecycle
    def capabilities(self) -> GraphicsCapabilities:
        """Return read-only backend capabilities."""
        raise NotImplementedError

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
    ) -> None:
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
    "DisplayConfig",
    "DisplayMetrics",
    "compute_render_size",
]
