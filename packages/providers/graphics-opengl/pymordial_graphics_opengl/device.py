"""OpenGL/ModernGL backend for GraphicsDevice.

ModernGL/OpenGL objects remain private to this module. Higher layers hold a
GraphicsDevice and opaque handles only.
"""

from __future__ import annotations

from typing import Optional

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
        "_subset_vao_cache",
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
                self._ctx = moderngl.create_context(standalone=True)
            else:
                try:
                    self._ctx = moderngl.create_context(require=450)
                except Exception:
                    self._ctx = moderngl.create_context()
        except Exception as exc:
            raise GraphicsDeviceError(f"Failed to create OpenGL context: {exc}") from exc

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
            tessellation=int(getattr(self._ctx, "version_code", 0)) >= 400,
            compute_shader=True,
            storage_texture=True,
            mipmapped_texture=True,
            memory_barrier=True,
            texture_3d=True,
        )

        # State cache
        self._current_program: Optional[int] = None
        self._current_framebuffer: Optional[int] = None
        self._depth_enabled = False
        self._depth_write = True
        self._depth_compare = DepthCompare.LESS
        self._cull_mode = CullMode.BACK
        self._blend_enabled = False
        self._blend_mode = BlendMode.ADD
        self._blend_src = BlendFactor.ONE
        self._blend_dst = BlendFactor.ONE_MINUS_SRC_ALPHA
        # VAOs built for programs that bind only a subset of the interleaved
        # vertex attributes (e.g. the position-only shadow shader). Keyed by
        # (program, mesh) so each is built once per mesh lifetime.
        self._subset_vao_cache: dict[tuple, object] = {}

        self._apply_default_state()

    # ------------------------------------------------------------------ lifecycle
    def capabilities(self) -> GraphicsCapabilities:
        return self._capabilities

    def begin_frame(self) -> None:
        self._ctx.enable(moderngl.DEPTH_TEST)
        self._ctx.enable(moderngl.CULL_FACE)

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

    def shutdown(self) -> None:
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

    def resize_render_target(
        self,
        handle: RenderTargetHandle,
        width: int,
        height: int,
    ) -> None:
        entry = self._render_targets.get(handle.index, handle.generation)
        if entry is None:
            raise GraphicsDeviceError(f"Invalid or stale render target handle: {handle}")
        fbo, color, depth = entry
        comp, dtype = _TEXTURE_FORMAT_TO_MGL[TextureFormat.RGBA8_UNORM]
        # Recreate color attachment
        if handle.color_texture is not None:
            self._textures.destroy_at(handle.color_texture.index)
        color = self._ctx.texture((width, height), components=comp, dtype=dtype)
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

    def _vao_for(self, program, mesh_entry):
        """Create a ModernGL VAO binding a program to a mesh layout.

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
            return self._ctx.vertex_array(program, [], index_buffer=ibo, mode=mode)
        if len(attribute_names) == len(layout.attributes):
            # All layout attributes are bound: the deduced stride matches the
            # interleaved layout exactly.
            return self._ctx.simple_vertex_array(
                program,
                vbo,
                *attribute_names,
                index_buffer=ibo,
                mode=mode,
            )
        # Subset binding: build a tightly-packed buffer of just the bound
        # attributes and cache the resulting VAO per mesh/program.
        key = (id(program), id(vbo))
        cached = self._subset_vao_cache.get(key)
        if cached is not None:
            return cached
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
        if self._current_program is not program:
            self._current_program = program
            self._ctx.program = program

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
        self._ctx.enable(moderngl.DEPTH_TEST)
        self._ctx.enable(moderngl.CULL_FACE)
        self._ctx.depth_func = "<"
        self._ctx.cull_face = "back"
        self._ctx.blend_func = (moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA)

    # ------------------------------------------------------------------ draw
    def begin_pass(
        self,
        render_target: Optional[RenderTargetHandle] = None,
        clear: bool = True,
    ) -> None:
        fbo = None
        if render_target is not None:
            entry = self._render_targets.get(render_target.index, render_target.generation)
            if entry is None:
                raise GraphicsDeviceError(f"Invalid or stale render target handle: {render_target}")
            fbo = entry[0]
        self._use_framebuffer(fbo if fbo is not None else self._ctx.screen)
        if clear:
            self.clear()

    def end_pass(self) -> None:
        self._use_framebuffer(self._ctx.screen)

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
        vao = self._vao_for(prog, entry)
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
        vao = self._vao_for(prog, entry)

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
        active = set(prog._members) if hasattr(prog, "_members") else set()

        fmt_map = {
            "position": "2f",
            "uv0": "2f",
            "color": "4f",
            "instance_rect": "4f",
            "instance_uv": "4f",
            "instance_color": "4f",
        }
        vbo_attrs = [a for a in ["position", "uv0", "color"] if a in active]
        inst_attrs = [a for a in ["instance_rect", "instance_uv", "instance_color"] if a in active]
        vbo_fmt = " ".join(fmt_map[a] for a in vbo_attrs)
        inst_fmt = " ".join(fmt_map[a] for a in inst_attrs)

        vao = self._ctx.vertex_array(
            prog,
            [
                (vbo, vbo_fmt, *vbo_attrs),
                (ibuf, inst_fmt, *inst_attrs),
            ],
            index_buffer=ibo,
        )
        vao.render(instances=instance_count)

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
        members=getattr(prog,"_members",None)
        if members is not None and name not in members:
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
            fbo, color, _depth = entry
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


