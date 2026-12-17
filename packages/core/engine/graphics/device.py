"""GraphicsDevice contract.

The GraphicsDevice is the internal surface between the high-level Graphics API
and the backend. It expresses graphics concepts, not renamed OpenGL calls.
Backend objects remain private to the backend module.
"""

from __future__ import annotations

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
    """

    def present(self) -> None:
        """Present the completed frame to the visible window.

        Raises:
            GraphicsDeviceError: if presentation fails.
        """
        ...


__all__ = [
    "GraphicsDevice",
    "GraphicsDeviceError",
    "WindowPresenter",
]
