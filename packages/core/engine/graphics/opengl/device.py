"""OpenGL/ModernGL backend for GraphicsDevice.

ModernGL/OpenGL objects remain private to this module. Higher layers hold a
GraphicsDevice and opaque handles only.
"""

from __future__ import annotations

from typing import Optional, Sequence

import moderngl
import numpy as np

from engine.graphics.device import (
    GraphicsDevice,
    GraphicsDeviceError,
    WindowPresenter,
)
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
    BlendFactor,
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
    VertexFormat,
    VertexLayout,
)

# --------------------------------------------------------------------------- #
# Debugging
# --------------------------------------------------------------------------- #

import os

_GRAPHICS_DEBUG = os.environ.get("PYMORDIAL_GRAPHICS_DEBUG") == "1"
_GRAPHICS_DEBUG_COUNT = 0
_GRAPHICS_DEBUG_LIMIT = 30

# Baseline OpenGL version for windowed contexts (compute + SSBO + MRT).
# Bump only if a required feature genuinely needs a newer version.
MIN_OPENGL_VERSION = 430


def _opengl_version_label(version_code: int) -> str:
    return f"{version_code // 100}.{(version_code % 100) // 10}"


def _graphics_debug(message: str) -> None:
    global _GRAPHICS_DEBUG_COUNT

    if not _GRAPHICS_DEBUG:
        return

    if _GRAPHICS_DEBUG_COUNT >= _GRAPHICS_DEBUG_LIMIT:
        return

    print(f"[GRAPHICS DEBUG] {message}", flush=True)
    _GRAPHICS_DEBUG_COUNT += 1

# --------------------------------------------------------------------------- #
# Backend-neutral -> ModernGL translations
# --------------------------------------------------------------------------- #

_BUFFER_TYPE_TO_GL = {
    BufferType.VERTEX: "vertex_buffer",
    BufferType.INDEX: "index_buffer",
    BufferType.UNIFORM: "uniform_buffer",
    BufferType.STORAGE: "storage_buffer",
}

_BUFFER_USAGE_TO_GL = {
    BufferUsage.STATIC: "static",
    BufferUsage.DYNAMIC: "dynamic",
    BufferUsage.STREAM: "stream",
}

_TEXTURE_FORMAT_TO_MGL = {
    TextureFormat.R8_UNORM: (1, "f1"),
    TextureFormat.RG8_UNORM: (2, "f1"),
    TextureFormat.RGB8_UNORM: (3, "f1"),
    TextureFormat.RGBA8_UNORM: (4, "f1"),
    TextureFormat.R32_FLOAT: (1, "f4"),
    TextureFormat.RG32_FLOAT: (2, "f4"),
    TextureFormat.RGB32_FLOAT: (3, "f4"),
    TextureFormat.RGBA32_FLOAT: (4, "f4"),
    TextureFormat.DEPTH24_PLUS: (1, "f2"),
    TextureFormat.DEPTH32_FLOAT: (1, "f4"),
}

_SHADER_STAGE_TO_MGL = {
    ShaderStage.VERTEX: "vertex_shader",
    ShaderStage.FRAGMENT: "fragment_shader",
    ShaderStage.COMPUTE: "compute_shader",
    ShaderStage.TESSELLATION_CONTROL: "tess_control_shader",
    ShaderStage.TESSELLATION_EVALUATION: "tess_evaluation_shader",
}

_CULL_MODE_TO_MGL = {
    CullMode.NONE: None,
    CullMode.FRONT: "front",
    CullMode.BACK: "back",
}

_DEPTH_COMPARE_TO_MGL = {
    DepthCompare.NEVER: "<=",
    DepthCompare.LESS: "<",
    DepthCompare.EQUAL: "==",
    DepthCompare.LESS_EQUAL: "<=",
    DepthCompare.GREATER: ">",
    DepthCompare.NOT_EQUAL: "!=",
    DepthCompare.GREATER_EQUAL: ">=",
    DepthCompare.ALWAYS: ">=",
}

_PRIMITIVE_TOPOLOGY_TO_MGL = {
    PrimitiveTopology.TRIANGLES: moderngl.TRIANGLES,
    PrimitiveTopology.LINES: moderngl.LINES,
    PrimitiveTopology.POINTS: moderngl.POINTS,
    PrimitiveTopology.PATCHES: getattr(moderngl, "PATCHES", moderngl.POINTS),
}

_VERTEX_FORMAT_SIZE = {
    VertexFormat.FLOAT: 1,
    VertexFormat.FLOAT2: 2,
    VertexFormat.FLOAT3: 3,
    VertexFormat.FLOAT4: 4,
    VertexFormat.UINT: 1,
    VertexFormat.UINT2: 2,
    VertexFormat.UINT3: 3,
    VertexFormat.UINT4: 4,
}


def _texture_components(fmt: TextureFormat) -> int:
    return _TEXTURE_FORMAT_TO_MGL[fmt][0]


# --------------------------------------------------------------------------- #
# Backend resource tables
# --------------------------------------------------------------------------- #


class _ResourceTable:
    """Maps opaque handles to backend objects with generation safety."""

    __slots__ = ("_objects", "_generations", "_free")

    def __init__(self) -> None:
        self._objects: list[Optional[object]] = []
        self._generations: list[int] = []
        self._free: list[int] = []

    def allocate(self, obj: object) -> int:
        if self._free:
            index = self._free.pop()
            self._objects[index] = obj
            return index
        index = len(self._objects)
        self._objects.append(obj)
        self._generations.append(0)
        return index

    def get(self, index: int, generation: int) -> Optional[object]:
        if index < 0 or index >= len(self._objects):
            return None
        if self._objects[index] is None:
            return None
        if self._generations[index] != generation:
            return None
        return self._objects[index]

    def destroy_at(self, index: int) -> None:
        if index < 0 or index >= len(self._objects):
            return
        obj = self._objects[index]
        if obj is not None:
            try:
                obj.release()
            except Exception:
                pass
            self._objects[index] = None
        self._generations[index] += 1
        self._free.append(index)

    def clear(self) -> None:
        for i in range(len(self._objects)):
            obj = self._objects[i]
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass

        self._objects.clear()
        self._generations.clear()
        self._free.clear()


class OpenGLBackend(GraphicsDevice):
    """ModernGL/OpenGL implementation of GraphicsDevice."""

    __slots__ = (
        "_ctx",
        "_width",
        "_height",
        "_headless",
        "_presenter",
        "_buffers",
        "_textures",
        "_samplers",
        "_shaders",
        "_render_targets",
        "_meshes",
        "_capabilities",
        "_current_program",
        "_current_framebuffer",
        "_depth_enabled",
        "_depth_write",
        "_depth_compare",
        "_cull_mode",
        "_blend_enabled",
        "_blend_mode",
        "_blend_src",
        "_blend_dst",
        "_cull_enabled",
        "_scissor_active",
        "_overlay_state_stack",
        "_pass_stack",
        "_pass_state_pool",
        "_uniform_members_cache",
        "_subset_vao_cache",
        "_mrt_fbos",
    )

    def __init__(
        self,
        width: int = 1280,
        height: int = 720,
        headless: bool = False,
        presenter: Optional[WindowPresenter] = None,
    ) -> None:
        try:
            if headless:
                # Headless/offscreen contexts may be capped by the driver's
                # offscreen profile (e.g. GL 3.3 in software); accept it and
                # report the actual version via gpu_info().
                self._ctx = moderngl.create_context(standalone=True)
            else:
                # OpenGL 4.3 is the Core baseline (compute, SSBO, MRT).
                self._ctx = moderngl.create_context(require=MIN_OPENGL_VERSION)
        except Exception as exc:
            raise GraphicsDeviceError(
                f"Failed to create OpenGL {_opengl_version_label(MIN_OPENGL_VERSION)} context: {exc}"
            ) from exc

        version_code = int(getattr(self._ctx, "version_code", 0) or 0)
        if not headless and version_code < MIN_OPENGL_VERSION:
            try:
                self._ctx.release()
            except Exception:
                pass
            raise GraphicsDeviceError(
                f"OpenGL {_opengl_version_label(MIN_OPENGL_VERSION)} or newer is required "
                f"(got {_opengl_version_label(version_code)})"
            )

        self._width = width
        self._height = height
        self._headless = headless
        self._presenter = presenter

        self._buffers = _ResourceTable()
        self._textures = _ResourceTable()
        self._samplers = _ResourceTable()
        self._shaders = _ResourceTable()
        self._render_targets = _ResourceTable()
        self._meshes = _ResourceTable()

        self._capabilities = GraphicsCapabilities(
            backend="OpenGL",
            compute=True,
            instancing=True,
            indirect_draw=False,
            max_texture_size=int(self._ctx.info.get("GL_MAX_TEXTURE_SIZE", 4096)),
            headless=headless,
            tessellation=version_code >= 400,
            compute_shader=True,
            storage_texture=True,
            mipmapped_texture=True,
            memory_barrier=True,
            texture_3d=True,
        )

        # State cache. ModernGL exposes viewport/scissor/cull_face for reading
        # but blend_func/depth_func/enable bits are write-only, so the backend
        # tracks those itself and saves/restores this cache for overlay passes.
        self._current_program: Optional[int] = None
        self._current_framebuffer: Optional[int] = None
        self._depth_enabled = False
        self._depth_write = True
        self._depth_compare = DepthCompare.LESS
        self._cull_enabled = False
        self._cull_mode = CullMode.BACK
        self._blend_enabled = False
        self._blend_mode = BlendMode.ADD
        self._blend_src = BlendFactor.SRC_ALPHA
        self._blend_dst = BlendFactor.ONE_MINUS_SRC_ALPHA
        self._scissor_active = False
        self._overlay_state_stack: list[dict] = []
        # Saved render state (viewport, depth, blend, scissor) for
        # begin_pass()/end_pass() so each offscreen pass can size the viewport
        # to its target without leaking state into the next pass or overlay.
        self._pass_stack: list[dict] = []
        self._pass_state_pool: list[dict] = []
        self._uniform_members_cache: dict[int, object] = {}
        # VAOs built for programs that bind only a subset of the interleaved
        # vertex attributes (e.g. the position-only shadow shader). Keyed by
        # (program, mesh) so each is built once per mesh lifetime.
        self._subset_vao_cache: dict[tuple, object] = {}
        # Cached framebuffers for multiple-render-target passes, keyed by the
        # render target handles they reference. Released on destroy/resize.
        self._mrt_fbos: dict[tuple, object] = {}

        self._apply_default_state()

    # ------------------------------------------------------------------ lifecycle
    def capabilities(self) -> GraphicsCapabilities:
        return self._capabilities

    def gpu_info(self) -> dict[str, str]:
        """Report the active OpenGL renderer/vendor (GPU identification)."""
        info = getattr(self._ctx, "info", None) or {}
        result: dict[str, str] = {}
        if "GL_VENDOR" in info:
            result["vendor"] = str(info["GL_VENDOR"])
        if "GL_RENDERER" in info:
            result["device"] = str(info["GL_RENDERER"])
        if "GL_VERSION" in info:
            result["version"] = str(info["GL_VERSION"])
        return result

    def begin_frame(self) -> None:
        self._ctx.enable(moderngl.DEPTH_TEST)
        self._ctx.enable(moderngl.CULL_FACE)
        self._depth_enabled = True
        self._cull_enabled = True

    def memory_stats(self) -> dict[str, int]:
        """Return tracked GPU allocation sizes from the backend resource tables."""
        dtype_bytes = {
            "f1": 1, "f2": 2, "f4": 4,
            "u1": 1, "u2": 2, "u4": 4,
            "i1": 1, "i2": 2, "i4": 4,
        }
        texture_bytes = 0
        texture_count = 0
        for obj in list(self._textures._objects):
            if obj is None:
                continue
            texture_count += 1
            try:
                components = int(getattr(obj, "components", 0) or 0)
                width = int(getattr(obj, "width", 0) or 0)
                height = int(getattr(obj, "height", 0) or 0)
                depth = getattr(obj, "depth", False)
                depth = int(depth) if isinstance(depth, int) else 1
                if isinstance(getattr(obj, "depth", False), bool):
                    depth = 1
                bpp = dtype_bytes.get(str(getattr(obj, "dtype", "f1")), 1)
                texture_bytes += components * width * height * depth * bpp
            except Exception:
                continue
        buffer_bytes = 0
        buffer_count = 0
        for obj in list(self._buffers._objects):
            if obj is None:
                continue
            buffer_count += 1
            try:
                buffer_bytes += int(getattr(obj, "size", 0) or 0)
            except Exception:
                continue
        mesh_bytes = 0
        mesh_count = 0
        for entry in list(self._meshes._objects):
            if entry is None:
                continue
            mesh_count += 1
            try:
                vbo = entry[0]
                ibo = entry[1] if len(entry) > 1 else None
                mesh_bytes += int(getattr(vbo, "size", 0) or 0)
                if ibo is not None:
                    mesh_bytes += int(getattr(ibo, "size", 0) or 0)
            except Exception:
                continue
        return {
            "total_bytes": texture_bytes + buffer_bytes + mesh_bytes,
            "texture_bytes": texture_bytes,
            "buffer_bytes": buffer_bytes,
            "mesh_bytes": mesh_bytes,
            "texture_count": texture_count,
            "buffer_count": buffer_count,
            "mesh_count": mesh_count,
        }

    def end_frame(self) -> None:
        if self._headless:
            return
        if self._presenter is None:
            raise GraphicsDeviceError(
                "No window presenter configured for OpenGLBackend.end_frame(). "
                "The active window backend must provide a WindowPresenter to "
                "perform buffer swapping. OpenGLBackend does not own the window."
            )
        self._presenter.present()

    def resize(self, width: int, height: int) -> None:
        if width <= 0 or height <= 0:
            return
        self._width = width
        self._height = height
        self._ctx.viewport = (0, 0, width, height)
        self._current_framebuffer = None  # force rebind

    def clear(
        self,
        color: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
        depth: float = 1.0,
    ) -> None:
        self._ctx.clear(color[0], color[1], color[2], color[3], depth=depth)

    def set_depth_state(self, enabled: bool, write: bool = True) -> None:
        """Enable/disable depth testing and depth writes.

        Used by fullscreen quad passes (SSRT/composition) so they cannot punch
        depth holes into their targets or leak occluded geometry through
        cleared regions. The prior depth state is restored by end_pass().
        """
        if enabled:
            self._ctx.enable(moderngl.DEPTH_TEST)
        else:
            self._ctx.disable(moderngl.DEPTH_TEST)
        self._depth_enabled = enabled
        self._ctx.depth_mask = write
        self._depth_write = write

    def set_cull_state(self, enabled: bool) -> None:
        """Enable or disable face culling (debug visualization support)."""
        if enabled:
            self._ctx.enable(moderngl.CULL_FACE)
        else:
            self._ctx.disable(moderngl.CULL_FACE)
        self._cull_enabled = bool(enabled)

    def set_wireframe(self, enabled: bool) -> None:
        """Toggle polygon wireframe rasterization (debug visualization)."""
        try:
            self._ctx.wireframe = bool(enabled)
        except Exception:
            pass

    def clear_depth(self, value: float = 1.0) -> None:
        """Clear only the depth buffer of the currently bound target."""
        try:
            self._ctx.color_mask = (False, False, False, False)
        except Exception:
            pass
        try:
            self._ctx.clear(0.0, 0.0, 0.0, 0.0, depth=float(value))
        except Exception:
            pass
        finally:
            try:
                self._ctx.color_mask = (True, True, True, True)
            except Exception:
                pass

    def shutdown(self) -> None:
        self._release_mrt_framebuffers()
        self._buffers.clear()
        self._textures.clear()
        self._samplers.clear()
        self._shaders.clear()
        self._render_targets.clear()
        self._meshes.clear()
        self._subset_vao_cache.clear()
        try:
            self._ctx.release()
        except Exception:
            pass
        self._ctx = None

    # ------------------------------------------------------------------ buffers
    def create_buffer(
        self,
        buffer_type: BufferType,
        usage: BufferUsage,
        byte_size: int,
        data: Optional[bytes] = None,
    ) -> BufferHandle:
        if self._ctx is None:
            raise GraphicsDeviceError("Device is shut down")
        gl_type = _BUFFER_TYPE_TO_GL[buffer_type]
        usage_gl = _BUFFER_USAGE_TO_GL[usage]
        buf = self._ctx.buffer(reserve=byte_size, dynamic=(usage_gl != "static"))
        if data is not None:
            buf.write(data)
        index = self._buffers.allocate(buf)
        return BufferHandle(index=index, generation=self._buffers._generations[index])

    def update_buffer(self, handle: BufferHandle, data: bytes, offset: int = 0) -> None:
        buf = self._buffers.get(handle.index, handle.generation)
        if buf is None:
            raise GraphicsDeviceError(f"Invalid or stale buffer handle: {handle}")
        buf.write(data, offset=offset)

    def destroy_buffer(self, handle: BufferHandle) -> None:
        self._buffers.destroy_at(handle.index)

    # ------------------------------------------------------------------ textures
    def create_texture(
        self,
        format: TextureFormat,
        width: int,
        height: int,
        depth: int = 1,
        usage: TextureUsage = TextureUsage.SAMPLED,
        mip_levels: int = 1,
        data: Optional[bytes] = None,
    ) -> TextureHandle:
        if self._ctx is None:
            raise GraphicsDeviceError("Device is shut down")
        components, dtype = _TEXTURE_FORMAT_TO_MGL[format]
        if depth > 1:
            tex = self._ctx.texture3d(
                (width, height, depth),
                components=components,
                dtype=dtype,
                data=data,
            )
        else:
            tex = self._ctx.texture(
                (width, height),
                components=components,
                dtype=dtype,
                data=data,
            )
        if mip_levels > 1:
            tex.build_mipmaps()
        index = self._textures.allocate(tex)
        return TextureHandle(index=index, generation=self._textures._generations[index])

    def update_texture(
        self,
        handle: TextureHandle,
        data: bytes,
        width: int,
        height: int,
        mip_level: int = 0,
    ) -> None:
        tex = self._textures.get(handle.index, handle.generation)
        if tex is None:
            raise GraphicsDeviceError(f"Invalid or stale texture handle: {handle}")
        tex.write(data, viewport=(0, 0, width, height), level=mip_level)

    def destroy_texture(self, handle: TextureHandle) -> None:
        self._textures.destroy_at(handle.index)

    # ------------------------------------------------------------------ samplers
    def create_sampler(self) -> SamplerHandle:
        if self._ctx is None:
            raise GraphicsDeviceError("Device is shut down")
        sampler = self._ctx.sampler()
        index = self._samplers.allocate(sampler)
        return SamplerHandle(index=index, generation=self._samplers._generations[index])

    def destroy_sampler(self, handle: SamplerHandle) -> None:
        self._samplers.destroy_at(handle.index)

    # ------------------------------------------------------------------ shaders
    def create_shader(
        self,
        stage: ShaderStage,
        source: str,
        name: str = "",
    ) -> ShaderHandle:
        if self._ctx is None:
            raise GraphicsDeviceError("Device is shut down")
        # Compute shaders are standalone objects in ModernGL; vertex/fragment
        # sources are stored and compiled at program link time.
        if stage is ShaderStage.COMPUTE:
            try:
                shader = self._ctx.compute_shader(source)
            except Exception as exc:
                raise GraphicsDeviceError(f"Compute shader compile failed ({name}): {exc}") from exc
            index = self._shaders.allocate(shader)
            return ShaderHandle(index=index, generation=self._shaders._generations[index])
        index = self._shaders.allocate(source)
        return ShaderHandle(index=index, generation=self._shaders._generations[index])

    def create_program(
        self,
        stages: dict[ShaderStage, ShaderHandle],
        name: str = "",
    ) -> ShaderHandle:
        if self._ctx is None:
            raise GraphicsDeviceError("Device is shut down")
        kwargs = {}
        for stage, handle in stages.items():
            source = self._shaders.get(handle.index, handle.generation)
            if source is None:
                raise GraphicsDeviceError(f"Invalid or stale shader handle for stage {stage.value}: {handle}")
            kwargs[_SHADER_STAGE_TO_MGL[stage]] = source
        try:
            program = self._ctx.program(**kwargs)
        except Exception as exc:
            raise GraphicsDeviceError(f"Program link failed ({name}): {exc}") from exc
        # Store the linked program under a new handle index.
        index = self._shaders.allocate(program)
        return ShaderHandle(index=index, generation=self._shaders._generations[index])

    def destroy_shader(self, handle: ShaderHandle) -> None:
        self._shaders.destroy_at(handle.index)
        self._uniform_members_cache.clear()

    # ------------------------------------------------------------------ render targets
    def create_render_target(
        self,
        width: int,
        height: int,
        color_format: TextureFormat,
        depth_format: Optional[TextureFormat] = None,
    ) -> RenderTargetHandle:
        if self._ctx is None:
            raise GraphicsDeviceError("Device is shut down")
        comp, dtype = _TEXTURE_FORMAT_TO_MGL[color_format]
        color = self._ctx.texture((width, height), components=comp, dtype=dtype)
        try:
            color.repeat_x = False
            color.repeat_y = False
        except Exception:
            pass
        depth = None
        if depth_format is not None:
            dcomp, ddtype = _TEXTURE_FORMAT_TO_MGL[depth_format]
            depth = self._ctx.depth_texture((width, height))
        fbo = self._ctx.framebuffer(color_attachments=[color], depth_attachment=depth)
        index = self._render_targets.allocate((fbo, color, depth))
        color_index = self._textures.allocate(color)
        color_handle = TextureHandle(
            index=color_index,
            generation=self._textures._generations[color_index],
        )
        depth_handle = None
        if depth is not None:
            depth_index = self._textures.allocate(depth)
            depth_handle = TextureHandle(
                index=depth_index,
                generation=self._textures._generations[depth_index],
            )
        return RenderTargetHandle(
            index=index,
            generation=self._render_targets._generations[index],
            color_texture=color_handle,
            depth_texture=depth_handle,
        )

    def create_depth_target(
        self,
        width: int,
        height: int,
        depth_format: TextureFormat = TextureFormat.DEPTH32_FLOAT,
    ) -> RenderTargetHandle:
        if self._ctx is None:
            raise GraphicsDeviceError("Device is shut down")
        if depth_format not in (TextureFormat.DEPTH32_FLOAT, TextureFormat.DEPTH24_PLUS):
            raise GraphicsDeviceError(
                f"Unsupported depth target format: {depth_format}"
            )
        depth = self._ctx.depth_texture((width, height))
        fbo = self._ctx.framebuffer(depth_attachment=depth)
        index = self._render_targets.allocate((fbo, None, depth))
        depth_index = self._textures.allocate(depth)
        depth_handle = TextureHandle(
            index=depth_index,
            generation=self._textures._generations[depth_index],
        )
        return RenderTargetHandle(
            index=index,
            generation=self._render_targets._generations[index],
            color_texture=None,
            depth_texture=depth_handle,
        )

    def resize_render_target(
        self,
        handle: RenderTargetHandle,
        width: int,
        height: int,
    ) -> None:
        self._release_mrt_framebuffers()
        entry = self._render_targets.get(handle.index, handle.generation)
        if entry is None:
            raise GraphicsDeviceError(f"Invalid or stale render target handle: {handle}")
        fbo, color, depth = entry
        comp, dtype = _TEXTURE_FORMAT_TO_MGL[TextureFormat.RGBA8_UNORM]
        # Recreate color attachment
        if handle.color_texture is not None:
            self._textures.destroy_at(handle.color_texture.index)
        color = self._ctx.texture((width, height), components=comp, dtype=dtype)
        try:
            color.repeat_x = False
            color.repeat_y = False
        except Exception:
            pass
        color_index = self._textures.allocate(color)
        handle._color_texture = TextureHandle(
            index=color_index,
            generation=self._textures._generations[color_index],
        )
        if depth is not None:
            if handle.depth_texture is not None:
                self._textures.destroy_at(handle.depth_texture.index)
            depth = self._ctx.depth_texture((width, height))
            depth_index = self._textures.allocate(depth)
            handle._depth_texture = TextureHandle(
                index=depth_index,
                generation=self._textures._generations[depth_index],
            )
        fbo.release()
        fbo = self._ctx.framebuffer(color_attachments=[color], depth_attachment=depth)
        self._render_targets._objects[handle.index] = (fbo, color, depth)

    def destroy_render_target(self, handle: RenderTargetHandle) -> None:
        self._release_mrt_framebuffers()
        if handle.color_texture is not None:
            self._textures.destroy_at(handle.color_texture.index)
        if handle.depth_texture is not None:
            self._textures.destroy_at(handle.depth_texture.index)
        entry = self._render_targets.get(handle.index, handle.generation)
        if entry is not None:
            fbo, color, depth = entry
            fbo.release()
            self._render_targets._objects[handle.index] = None
            self._render_targets._generations[handle.index] += 1
            self._render_targets._free.append(handle.index)

    # ------------------------------------------------------------------ meshes
    def create_mesh(
        self,
        vertex_layout: VertexLayout,
        vertex_count: int,
        index_count: int = 0,
        topology: PrimitiveTopology = PrimitiveTopology.TRIANGLES,
    ) -> MeshHandle:
        if self._ctx is None:
            raise GraphicsDeviceError("Device is shut down")
        vbo = self._ctx.buffer(reserve=vertex_count * vertex_layout.stride, dynamic=True)
        ibo = None
        if index_count > 0:
            ibo = self._ctx.buffer(reserve=index_count * 4, dynamic=True)
        index = self._meshes.allocate((vbo, ibo, vertex_count, index_count, topology, vertex_layout))
        return MeshHandle(index=index, generation=self._meshes._generations[index])

    def _vao_for(self, program, mesh_entry, mesh_key=None):
        """Create (or fetch a cached) ModernGL VAO for a program/mesh pair.

        Only attributes active in the program are bound; ModernGL requires
        every bound attribute to be an active program attribute.

        When the program consumes only a subset of the interleaved vertex
        attributes (e.g. the position-only shadow shader), ModernGL deduces a
        tightly-packed stride from the bound attributes alone, which is wrong
        for an interleaved buffer. In that case a tightly-packed buffer
        containing only the bound attributes is built and cached per mesh so
        each vertex is read at the correct offset.
        """
        vbo, ibo, vertex_count, index_count, topology, layout = mesh_entry
        key = (id(program), mesh_key if mesh_key is not None else id(vbo))
        cached = self._subset_vao_cache.get(key)
        if cached is not None:
            return cached

        active = set(program._attribute_locations) if hasattr(program, "_attribute_locations") else set()
        attribute_names = [attr.name for attr in layout.attributes if attr.name in active]

        _graphics_debug(
                        f"VAO: "
                        f"active={sorted(active)} "
                        f"bound={attribute_names} "
                        f"layout={[a.name for a in layout.attributes]} "
                        f"vertices={vertex_count} "
                        f"indices={index_count}"
                    )

        mode = _PRIMITIVE_TOPOLOGY_TO_MGL.get(topology, moderngl.TRIANGLES)
        if not attribute_names:
            vao = self._ctx.vertex_array(program, [], index_buffer=ibo, mode=mode)
        elif len(attribute_names) == len(layout.attributes):
            # All layout attributes are bound: the deduced stride matches the
            # interleaved layout exactly.
            vao = self._ctx.simple_vertex_array(
                program,
                vbo,
                *attribute_names,
                index_buffer=ibo,
                mode=mode,
            )
        else:
            # Subset binding with a tightly-packed cached buffer.
            vao = self._build_subset_vao(program, mesh_entry, attribute_names)
        self._subset_vao_cache[key] = vao
        return vao

    def _build_subset_vao(self, program, mesh_entry, attribute_names):
        """Build a VAO binding only ``attribute_names`` from an interleaved
        vertex buffer.

        ModernGL deduces a tightly-packed stride from the bound attributes,
        which is wrong for an interleaved layout. The bound attributes are
        copied into a tightly-packed buffer so each vertex is read at its real
        offset with the mesh stride preserved.
        """
        vbo, ibo, vertex_count, index_count, topology, layout = mesh_entry
        stride = int(layout.stride or 0)
        if stride <= 0:
            stride = sum(
                _VERTEX_FORMAT_SIZE[attr.format] * 4 for attr in layout.attributes
            )
        bound_attrs = [attr for attr in layout.attributes if attr.name in set(attribute_names)]
        elem = sum(_VERTEX_FORMAT_SIZE[a.format] * 4 for a in bound_attrs)
        raw = vbo.read()
        packed = bytearray(vertex_count * elem)
        dst = 0
        for vi in range(vertex_count):
            src = vi * stride
            for attr in bound_attrs:
                n = _VERTEX_FORMAT_SIZE[attr.format] * 4
                packed[dst:dst + n] = raw[src + attr.offset:src + attr.offset + n]
                dst += n
        new_vbo = self._ctx.buffer(bytes(packed))
        mode = _PRIMITIVE_TOPOLOGY_TO_MGL.get(topology, moderngl.TRIANGLES)
        return self._ctx.simple_vertex_array(
            program,
            new_vbo,
            *attribute_names,
            index_buffer=ibo,
            mode=mode,
        )

    def update_mesh_vertices(self, handle: MeshHandle, data: bytes, offset: int = 0) -> None:
        entry = self._meshes.get(handle.index, handle.generation)
        if entry is None:
            raise GraphicsDeviceError(f"Invalid or stale mesh handle: {handle}")
        entry[0].write(data, offset=offset)

    def update_mesh_indices(self, handle: MeshHandle, data: bytes, offset: int = 0) -> None:
        entry = self._meshes.get(handle.index, handle.generation)
        if entry is None:
            raise GraphicsDeviceError(f"Invalid or stale mesh handle: {handle}")
        if entry[1] is None:
            raise GraphicsDeviceError("Mesh has no index buffer")
        entry[1].write(data, offset=offset)

    def destroy_mesh(self, handle: MeshHandle) -> None:
        self._meshes.destroy_at(handle.index)

    def mesh_vertex_count(self, handle: MeshHandle) -> int:
        entry = self._meshes.get(handle.index, handle.generation)
        if entry is None:
            return 0
        return entry[2]

    def mesh_index_count(self, handle: MeshHandle) -> int:
        entry = self._meshes.get(handle.index, handle.generation)
        if entry is None:
            return 0
        return entry[3]

    # ------------------------------------------------------------------ state cache
    def _use_program(self, program) -> None:
        # ModernGL binds programs per-VAO; the Context has no bindable
        # ``program`` state (assigning to it shadows Context.program()).
        if self._current_program is not program:
            self._current_program = program

    def _mrt_framebuffer(self, main_handle, extra_handles):
        """Create or reuse a framebuffer with multiple colour attachments."""
        key = (
            (main_handle.index, main_handle.generation),
            tuple((h.index, h.generation) for h in extra_handles),
        )
        cached = self._mrt_fbos.get(key)
        if cached is not None:
            return cached
        colors = []
        main_depth = None
        for index, handle in enumerate((main_handle, *extra_handles)):
            entry = self._render_targets.get(handle.index, handle.generation)
            if entry is None:
                raise GraphicsDeviceError(
                    f"Invalid or stale render target handle: {handle}"
                )
            colors.append(entry[1])
            if index == 0:
                main_depth = entry[2]
        fbo = self._ctx.framebuffer(
            color_attachments=colors, depth_attachment=main_depth
        )
        self._mrt_fbos[key] = fbo
        return fbo

    def _release_mrt_framebuffers(self) -> None:
        for fbo in self._mrt_fbos.values():
            try:
                fbo.release()
            except Exception:
                pass
        self._mrt_fbos.clear()

    def _use_framebuffer(self, fbo) -> None:
        previous = self._current_framebuffer

        if previous is not fbo:
            _graphics_debug(
                f"FBO BIND: "
                f"previous={getattr(previous, 'glo', None)} "
                f"next={getattr(fbo, 'glo', None)} "
                f"size={getattr(fbo, 'size', None)}"
            )

            self._current_framebuffer = fbo

            if fbo is not None:
                fbo.use()

    def _apply_default_state(self) -> None:
        self._ctx.viewport = (0, 0, max(1, int(self._width)), max(1, int(self._height)))
        self._ctx.scissor = None
        self._scissor_active = False
        self._ctx.enable(moderngl.DEPTH_TEST)
        self._ctx.enable(moderngl.CULL_FACE)
        self._ctx.disable(moderngl.BLEND)
        self._ctx.depth_func = "<"
        self._ctx.cull_face = "back"
        self._ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        self._depth_enabled = True
        self._depth_write = True
        self._depth_compare = DepthCompare.LESS
        self._cull_enabled = True
        self._cull_mode = CullMode.BACK
        self._blend_enabled = False
        self._blend_src = BlendFactor.SRC_ALPHA
        self._blend_dst = BlendFactor.ONE_MINUS_SRC_ALPHA

    # ------------------------------------------------------------------ overlay state
    @staticmethod
    def _blend_factor_to_mgl(factor: BlendFactor) -> int:
        return {
            BlendFactor.ZERO: moderngl.ZERO,
            BlendFactor.ONE: moderngl.ONE,
            BlendFactor.SRC_ALPHA: moderngl.SRC_ALPHA,
            BlendFactor.ONE_MINUS_SRC_ALPHA: moderngl.ONE_MINUS_SRC_ALPHA,
            BlendFactor.DST_ALPHA: moderngl.DST_ALPHA,
            BlendFactor.ONE_MINUS_DST_ALPHA: moderngl.ONE_MINUS_DST_ALPHA,
        }[factor]

    @staticmethod
    def _depth_compare_to_mgl(compare: DepthCompare) -> str:
        return _DEPTH_COMPARE_TO_MGL[compare]

    @staticmethod
    def _cull_mode_to_mgl(mode: CullMode) -> str:
        if mode is CullMode.FRONT:
            return "front"
        if mode is CullMode.BACK:
            return "back"
        return "front_and_back"

    def begin_overlay_pass(
        self,
        width: int,
        height: int,
        scissor: tuple[int, int, int, int] | None = None,
    ) -> None:
        """Begin a 2D overlay pass, explicitly saving render state.

        Saves viewport, scissor, blend, depth, cull, depth-mask, program and
        framebuffer state, binds the default target without clearing, and
        configures alpha blending with depth/cull disabled.
        """
        if self._ctx is None:
            raise GraphicsDeviceError("Device is shut down")
        try:
            saved_scissor = self._ctx.scissor if self._scissor_active else None
        except Exception:
            saved_scissor = None
        try:
            saved_depth_mask = bool(self._ctx.depth_mask)
        except Exception:
            saved_depth_mask = True
        saved = {
            "viewport": tuple(self._ctx.viewport),
            "scissor_enabled": bool(self._scissor_active),
            "scissor": saved_scissor,
            "blend_enabled": self._blend_enabled,
            "blend_src": self._blend_src,
            "blend_dst": self._blend_dst,
            "depth_enabled": self._depth_enabled,
            "depth_write": self._depth_write,
            "depth_compare": self._depth_compare,
            "depth_mask": saved_depth_mask,
            "cull_enabled": self._cull_enabled,
            "cull_mode": self._cull_mode,
            "framebuffer": self._current_framebuffer,
            "program": self._current_program,
        }
        self._overlay_state_stack.append(saved)

        vw = max(1, int(width))
        vh = max(1, int(height))
        # Always bind the default screen framebuffer explicitly so an out-of-sync
        # cache can never route the overlay into an offscreen target.
        if self._ctx.screen is not None:
            self._ctx.screen.use()
        self._current_framebuffer = self._ctx.screen
        self._ctx.viewport = (0, 0, vw, vh)
        try:
            self._ctx.color_mask = (True, True, True, True)
        except Exception:
            pass
        if scissor is None:
            sx, sy, sw, sh = 0, 0, vw, vh
        else:
            sx, sy, sw, sh = (int(v) for v in scissor)
            # Convert top-left pixel rect to OpenGL bottom-left scissor.
            sy = vh - (sy + sh)
            sx = max(0, sx)
            sy = max(0, sy)
            sw = max(1, min(sw, vw))
            sh = max(1, min(sh, vh))
        self._ctx.scissor = (sx, sy, sw, sh)
        self._scissor_active = True

        self._ctx.disable(moderngl.DEPTH_TEST)
        self._depth_enabled = False
        try:
            self._ctx.depth_mask = False
        except Exception:
            pass
        self._ctx.disable(moderngl.CULL_FACE)
        self._cull_enabled = False
        self._ctx.enable(moderngl.BLEND)
        self._ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)
        try:
            self._ctx.blend_equation = moderngl.FUNC_ADD
        except Exception:
            pass
        self._blend_enabled = True
        self._blend_src = BlendFactor.SRC_ALPHA
        self._blend_dst = BlendFactor.ONE_MINUS_SRC_ALPHA
        self._blend_mode = BlendMode.ADD
        self._depth_write = False

    def end_overlay_pass(self) -> None:
        """Restore state saved by ``begin_overlay_pass``."""
        if self._ctx is None:
            raise GraphicsDeviceError("Device is shut down")
        if not self._overlay_state_stack:
            return
        saved = self._overlay_state_stack.pop()
        self._ctx.viewport = saved["viewport"]
        if saved["scissor_enabled"] and saved["scissor"] is not None:
            self._ctx.scissor = saved["scissor"]
            self._scissor_active = True
        else:
            self._ctx.scissor = None
            self._scissor_active = False
        try:
            self._ctx.depth_mask = saved["depth_mask"]
        except Exception:
            pass
        if saved["blend_enabled"]:
            self._ctx.enable(moderngl.BLEND)
        else:
            self._ctx.disable(moderngl.BLEND)
        self._ctx.blend_func = (
            self._blend_factor_to_mgl(saved["blend_src"]),
            self._blend_factor_to_mgl(saved["blend_dst"]),
        )
        self._blend_enabled = saved["blend_enabled"]
        self._blend_src = saved["blend_src"]
        self._blend_dst = saved["blend_dst"]
        if saved["depth_enabled"]:
            self._ctx.enable(moderngl.DEPTH_TEST)
        else:
            self._ctx.disable(moderngl.DEPTH_TEST)
        self._ctx.depth_func = self._depth_compare_to_mgl(saved["depth_compare"])
        self._depth_enabled = saved["depth_enabled"]
        self._depth_write = saved["depth_write"]
        self._depth_compare = saved["depth_compare"]
        if saved["cull_enabled"]:
            self._ctx.enable(moderngl.CULL_FACE)
        else:
            self._ctx.disable(moderngl.CULL_FACE)
        self._ctx.cull_face = self._cull_mode_to_mgl(saved["cull_mode"])
        self._cull_enabled = saved["cull_enabled"]
        self._cull_mode = saved["cull_mode"]
        self._use_framebuffer(saved["framebuffer"])
        saved_program = saved["program"]
        self._current_program = saved_program

    # ------------------------------------------------------------------ draw
    def begin_pass(
        self,
        render_target: Optional[RenderTargetHandle] = None,
        clear: bool = True,
        extra_targets: Optional[Sequence[RenderTargetHandle]] = None,
    ) -> None:
        fbo = None
        target_w = self._width
        target_h = self._height
        if render_target is not None:
            entry = self._render_targets.get(render_target.index, render_target.generation)
            if entry is None:
                raise GraphicsDeviceError(f"Invalid or stale render target handle: {render_target}")
            fbo = entry[0]
            # Match the viewport to the bound target so fullscreen quads cover
            # the whole target instead of a stretched sub-rectangle of it.
            color = entry[1]
            depth_resource = entry[2]
            if color is not None:
                target_w = int(color.size[0])
                target_h = int(color.size[1])
            elif depth_resource is not None:
                target_w = int(depth_resource.size[0])
                target_h = int(depth_resource.size[1])
            if extra_targets:
                fbo = self._mrt_framebuffer(render_target, extra_targets)
        # Save state so end_pass() can restore it (viewport, depth, blend,
        # scissor) without leaking into the next pass or an overlay pass.
        state = self._pass_state_pool.pop() if self._pass_state_pool else {}
        state["viewport"] = tuple(self._ctx.viewport)
        state["depth_enabled"] = self._depth_enabled
        state["depth_write"] = self._depth_write
        state["blend_enabled"] = self._blend_enabled
        state["blend_src"] = self._blend_src
        state["blend_dst"] = self._blend_dst
        state["scissor_active"] = self._scissor_active
        state["scissor"] = self._ctx.scissor if self._scissor_active else None
        self._pass_stack.append(state)
        self._use_framebuffer(fbo if fbo is not None else self._ctx.screen)
        self._ctx.viewport = (0, 0, target_w, target_h)
        # Non-overlay passes draw to the entire target: drop any leftover
        # scissor (overlay passes manage their own scissor).
        if self._scissor_active:
            self._ctx.scissor = None
            self._scissor_active = False
        if clear:
            self.clear()

    def end_pass(self) -> None:
        saved = self._pass_stack.pop() if self._pass_stack else None
        self._use_framebuffer(self._ctx.screen)
        if saved is None:
            return
        self._ctx.viewport = saved["viewport"]
        if saved["depth_enabled"]:
            self._ctx.enable(moderngl.DEPTH_TEST)
        else:
            self._ctx.disable(moderngl.DEPTH_TEST)
        self._depth_enabled = saved["depth_enabled"]
        self._ctx.depth_mask = saved["depth_write"]
        self._depth_write = saved["depth_write"]
        if saved["blend_enabled"]:
            self._ctx.enable(moderngl.BLEND)
            self._ctx.blend_func = (
                self._blend_factor_to_mgl(saved["blend_src"]),
                self._blend_factor_to_mgl(saved["blend_dst"]),
            )
        else:
            self._ctx.disable(moderngl.BLEND)
        self._blend_enabled = saved["blend_enabled"]
        if saved["scissor_active"] and saved["scissor"] is not None:
            self._ctx.scissor = saved["scissor"]
            self._scissor_active = True
        else:
            self._ctx.scissor = None
            self._scissor_active = False
        self._pass_state_pool.append(saved)

    def draw(
        self,
        mesh: MeshHandle,
        program: ShaderHandle,
        vertex_count: int,
        instance_count: int = 1,
        first_vertex: int = 0,
        base_instance: int = 0,
    ) -> None:
        entry = self._meshes.get(mesh.index, mesh.generation)
        if entry is None:
            raise GraphicsDeviceError(f"Invalid or stale mesh handle: {mesh}")
        prog = self._shaders.get(program.index, program.generation)
        if prog is None:
            raise GraphicsDeviceError(f"Invalid or stale shader handle: {program}")
        self._use_program(prog)
        vao = self._vao_for(prog, entry, (mesh.index, mesh.generation))
        vao.render(instances=instance_count, first=first_vertex, vertices=vertex_count)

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
        entry = self._meshes.get(mesh.index, mesh.generation)
        if entry is None:
            raise GraphicsDeviceError(f"Invalid or stale mesh handle: {mesh}")
        prog = self._shaders.get(program.index, program.generation)
        if prog is None:
            raise GraphicsDeviceError(f"Invalid or stale shader handle: {program}")
        self._use_program(prog)
        vao = self._vao_for(prog, entry, (mesh.index, mesh.generation))

        _graphics_debug(
                        f"DRAW: "
                        f"indices={index_count} "
                        f"instances={instance_count} "
                        f"fbo={getattr(self._current_framebuffer, 'glo', None)} "
                        f"viewport={self._ctx.viewport}"
                    )

        vao.render(
            instances=instance_count,
            first=first_index,
            vertices=index_count,
        )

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
        entry = self._meshes.get(mesh.index, mesh.generation)
        if entry is None:
            raise GraphicsDeviceError(f"Invalid or stale mesh handle: {mesh}")
        prog = self._shaders.get(program.index, program.generation)
        if prog is None:
            raise GraphicsDeviceError(f"Invalid or stale shader handle: {program}")
        ibuf = self._buffers.get(instance_buffer.index, instance_buffer.generation)
        if ibuf is None:
            raise GraphicsDeviceError(f"Invalid or stale instance buffer handle: {instance_buffer}")
        self._use_program(prog)
        vbo, ibo, _, _, _, layout = entry
        cache_key = (
            "inst",
            mesh.index,
            mesh.generation,
            program.index,
            program.generation,
            instance_buffer.index,
            instance_buffer.generation,
        )
        vao = self._subset_vao_cache.get(cache_key)
        if vao is None:
            active = set(prog._members) if hasattr(prog, "_members") else set()
            is_3d = "normal" in active
            fmt_map = {
                "position": "3f" if is_3d else "2f",
                "normal": "3f",
                "uv0": "2f",
                "color": "4f",
                "instance_row0": "4f",
                "instance_row1": "4f",
                "instance_row2": "4f",
                "instance_row3": "4f",
                "instance_rect": "4f",
                "instance_uv": "4f",
                "instance_color": "4f",
            }
            # 2D renderer programs do not declare a normal attribute, so keep
            # position/uv0 ordering there while full 3D vertex layouts include
            # normal (Core CPU mesh layout: position3 normal3 uv2).
            if is_3d:
                vbo_attrs = [a for a in ["position", "normal", "uv0", "color"] if a in active]
            else:
                vbo_attrs = [a for a in ["position", "uv0", "color"] if a in active]
            inst_attrs = [
                a
                for a in [
                    "instance_row0",
                    "instance_row1",
                    "instance_row2",
                    "instance_row3",
                    "instance_rect",
                    "instance_uv",
                    "instance_color",
                ]
                if a in active
            ]
            buffers = []
            if vbo_attrs:
                buffers.append((vbo, " ".join(fmt_map[a] for a in vbo_attrs), *vbo_attrs))
            if inst_attrs:
                buffers.append((ibuf, " ".join(fmt_map[a] for a in inst_attrs), *inst_attrs))
            vao = self._ctx.vertex_array(
                prog,
                buffers,
                index_buffer=ibo,
            )
            self._subset_vao_cache[cache_key] = vao
        vao.render(instances=instance_count)

    def set_viewport(self, x: int, y: int, width: int, height: int) -> None:
        """Set the active GL viewport in bottom-left pixel coordinates."""
        if self._ctx is None:
            return
        self._ctx.viewport = (
            max(0, int(x)),
            max(0, int(y)),
            max(1, int(width)),
            max(1, int(height)),
        )

    def set_texture_filter(self, handle: TextureHandle, linear: bool = True) -> None:
        """Set min/mag sampling filter and clamp wrapping on a texture."""
        tex = self._textures.get(handle.index, handle.generation)
        if tex is None:
            return
        flt = moderngl.LINEAR if linear else moderngl.NEAREST
        try:
            tex.filter = (flt, flt)
        except Exception:
            pass
        try:
            tex.repeat_x = False
            tex.repeat_y = False
        except Exception:
            pass

    def bind_texture(self, texture: TextureHandle, unit: int = 0) -> None:
        tex = self._textures.get(texture.index, texture.generation)
        if tex is None:
            raise GraphicsDeviceError(f"Invalid or stale texture handle: {texture}")
        tex.use(location=unit)

    def set_uniform(self, program: ShaderHandle, name: str, value) -> None:
        prog = self._shaders.get(program.index, program.generation)
        if prog is None:
            raise GraphicsDeviceError(f"Invalid or stale shader handle: {program}")
        if isinstance(value, np.ndarray) and value.ndim == 2:
            value = np.ascontiguousarray(value.T, dtype=np.float32).reshape(-1)
        cache = self._uniform_members_cache
        key = id(prog)
        members = cache.get(key)
        if members is None:
            raw = getattr(prog, "_members", None)
            members = frozenset(raw) if raw is not None else False
            cache[key] = members
        if members is not False and name not in members:
            return
        prog[name] = value

    def dispatch(
        self,
        program: ShaderHandle,
        group_x: int,
        group_y: int = 1,
        group_z: int = 1,
    ) -> None:
        prog = self._shaders.get(program.index, program.generation)
        if prog is None:
            raise GraphicsDeviceError(f"Invalid or stale shader handle: {program}")
        self._use_program(prog)
        prog.run(group_x=group_x, group_y=group_y, group_z=group_z)

    # ------------------------------------------------------------------ output
    def readback(
        self,
        render_target: Optional[RenderTargetHandle] = None,
        width: int = 0,
        height: int = 0,
    ) -> bytes:
        if render_target is not None:
            entry = self._render_targets.get(render_target.index, render_target.generation)
            if entry is None:
                raise GraphicsDeviceError(f"Invalid or stale render target handle: {render_target}")
            fbo, color, depth = entry
            if color is None:
                if depth is None:
                    raise GraphicsDeviceError(
                        "Render target has no colour or depth attachment"
                    )
                w = width or int(depth.size[0])
                h = height or int(depth.size[1])
                raw = depth.read()
                values = np.frombuffer(raw, dtype=np.float32)
                if values.size != w * h:
                    raise GraphicsDeviceError(
                        "Depth readback size does not match target dimensions"
                    )
                depth_data = values.reshape(h, w)
                # Depth-only targets clear to 1.0; expose empty texels as 0
                # to match the previous shadow colour-readback semantics.
                depth_data = np.where(depth_data >= 0.999999, 0.0, depth_data)
                rgba8 = np.clip(depth_data * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                return np.repeat(rgba8[:, :, None], 4, axis=2).tobytes()
            w = width or color.size[0]
            h = height or color.size[1]
            previous = self._current_framebuffer
            self._use_framebuffer(fbo)
            try:
                self._ctx.finish()
            except Exception:
                pass
            data = fbo.read(
                viewport=(0, 0, w, h),
                components=4,
                dtype="f1",
            )
            self._use_framebuffer(previous)
            return data
        # Default framebuffer readback (headless: read screen directly)
        w = width or self._width
        h = height or self._height
        if self._ctx.screen is None:
            # No screen available; render to a temporary texture and read it.
            tex = self._ctx.texture((w, h), 4, b"\x00" * (w * h * 4))
            fbo = self._ctx.framebuffer(color_attachments=[tex])
            self._use_framebuffer(fbo)
            data = tex.read()
            tex.release()
            fbo.release()
            self._use_framebuffer(self._ctx.screen)
            return data
        return self._ctx.screen.read(viewport=(0, 0, w, h), components=4, dtype="f1")


__all__ = ["OpenGLBackend"]



