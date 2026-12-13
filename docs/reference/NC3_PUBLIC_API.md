# NC-3 Public API Reference

PyMordial Graphics Core public surface. All types are importable from
`engine` (top-level) or `engine.graphics`.

## Version

`ENGINE_API_VERSION = "1.0.0-nc3"`

## Graphics service

### `Graphics`

High-level graphics service. Owns a `GraphicsDevice` and GPU resource tables.

```python
Graphics(width=1280, height=720, headless=False)
```

Properties:
- `device` -> `GraphicsDevice`
- `capabilities` -> `GraphicsCapabilities`
- `width`, `height`, `headless`

Methods:
- `start()` / `shutdown()`
- `resize(width, height)`
- `begin_frame()` / `end_frame()`
- `clear(color=(0,0,0,1), depth=1.0)`
- `readback(render_target=None, width=0, height=0) -> bytes`
- `create_mesh_from_cpu(cpu_mesh, topology=TRIANGLES) -> MeshHandle`
- `destroy_mesh(handle)`
- `create_texture_from_cpu(cpu_texture, usage=SAMPLED) -> TextureHandle`
- `destroy_texture(handle)`
- `create_render_target(width, height, color_format=RGBA8_UNORM, depth_format=None) -> RenderTargetHandle`
- `destroy_render_target(handle)`
- `create_compute_shader(source, name="") -> ShaderHandle`
- `dispatch(program, group_x, group_y=1, group_z=1)`

## GraphicsDevice contract

Internal surface between high-level Graphics and the backend. Implemented by
`OpenGLBackend` (private ModernGL objects).

Methods:
- `capabilities() -> GraphicsCapabilities`
- `begin_frame()` / `end_frame()`
- `resize(width, height)`
- `clear(color, depth)`
- `shutdown()`
- `create_buffer(buffer_type, usage, byte_size, data=None) -> BufferHandle`
- `update_buffer(handle, data, offset=0)`
- `destroy_buffer(handle)`
- `create_texture(format, width, height, usage=SAMPLED, mip_levels=1, data=None) -> TextureHandle`
- `update_texture(handle, data, width, height, mip_level=0)`
- `destroy_texture(handle)`
- `create_sampler() -> SamplerHandle`
- `destroy_sampler(handle)`
- `create_shader(stage, source, name="") -> ShaderHandle`
- `create_program(stages, name="") -> ShaderHandle`
- `destroy_shader(handle)`
- `create_render_target(width, height, color_format, depth_format=None) -> RenderTargetHandle`
- `resize_render_target(handle, width, height)`
- `destroy_render_target(handle)`
- `create_mesh(vertex_layout, vertex_count, index_count=0, topology=TRIANGLES) -> MeshHandle`
- `update_mesh_vertices(handle, data, offset=0)`
- `update_mesh_indices(handle, data, offset=0)`
- `destroy_mesh(handle)`
- `mesh_vertex_count(handle) -> int`
- `mesh_index_count(handle) -> int`
- `begin_pass(render_target=None, clear=True)`
- `end_pass()`
- `draw(mesh, program, vertex_count, instance_count=1, first_vertex=0, base_instance=0)`
- `draw_indexed(mesh, program, index_count, instance_count=1, ...)`
- `draw_instanced(mesh, program, instance_buffer, instance_count, vertex_count, index_count=0)`
- `dispatch(program, group_x, group_y=1, group_z=1)`
- `bind_texture(texture, unit=0)`
- `set_uniform(program, name, value)`

`GraphicsDeviceError` is raised for backend failures.

## Handles

Opaque, immutable, cheap to copy, generation-safe:

- `BufferHandle(index, generation)`
- `TextureHandle(index, generation)`
- `SamplerHandle(index, generation)`
- `ShaderHandle(index, generation)`
- `RenderTargetHandle(index, generation)`
- `MeshHandle(index, generation)`
- `NULL_HANDLE` (invalid sentinel)

Properties: `kind`, `index`, `generation`, `is_null`.

## Types (backend-neutral)

Enums: `BufferUsage`, `BufferType`, `TextureFormat`, `TextureUsage`,
`ShaderStage`, `PrimitiveTopology`, `CullMode`, `DepthCompare`, `BlendMode`,
`BlendFactor`, `VertexFormat`.

Dataclasses: `VertexAttribute(name, format, slot, offset)`,
`VertexLayout(attributes, stride)`, `GraphicsCapabilities(backend, compute,
instancing, indirect_draw, max_texture_size, headless)`.

## Materials

```python
Material(program=NULL_HANDLE, topology=TRIANGLES, cull_mode=BACK,
         depth_compare=LESS, depth_write=True, blend_mode=ADD,
         blend_src="src_alpha", blend_dst="one_minus_src_alpha",
         parameters={}, textures={})
```

- `with_parameter(name, value)` / `with_texture(name, handle)`
- `default_unlit_material()` / `default_lit_material()`

`RenderState(program, topology, cull_mode, depth_compare, depth_write,
blend_mode, blend_src, blend_dst)`.

## Cameras

`PerspectiveCamera(fov_y=60, near=0.1, far=1000, aspect=16/9, position,
target, up)`:
- `projection_matrix()`, `view_matrix()`, `view_projection_matrix()`

`OrthographicCamera(left, right, bottom, top, near, far, position, target,
up)`:
- `projection_matrix()`, `view_matrix()`, `view_projection_matrix()`

## Lights

`DirectionalLight(direction, color, intensity)`,
`PointLight(position, color, intensity, radius)`,
`SpotLight(position, direction, color, intensity, radius, inner_angle,
outer_angle)`.

## Default renderers

`ForwardRenderer3D(device)`:
- `submit(mesh, program, *, material, transform, bounds, queue, layer)`
- `submit_instances(mesh, program, *, material, transforms, bounds, queue, layer)`
- `set_view_projection(camera)`
- `render() -> dict` (submitted, culled, visible, draw_calls, instances)

`ForwardRenderer2D(device)`:
- `submit_sprite(texture=NULL_HANDLE, *, rect, uv_rect, color, rotation, layer)`
- `set_camera(camera)`
- `render() -> dict` (submitted, draw_calls, sprites)

## Render targets

`RenderTarget(width, height, color_format=RGBA8_UNORM, depth_format=None)`.

`RenderTargetManager(device)`:
- `create(width, height, color_format, depth_format) -> RenderTargetHandle`
- `resize(handle, width, height)`
- `destroy(handle)`
- `get(handle) -> Optional[RenderTarget]`

## Culling

`FrustumCuller()`:
- `extract_planes(view_projection)`
- `cull_aabbs(aabbs, count) -> bool mask`
- `stats_visible`, `stats_culled`

## RenderGraph

`RenderPass(name, enabled=True, inputs=(), outputs=(), after=(), before=(),
execute=None)`:
- `prepare(frame)`, `run(frame)`

`RenderGraph()`:
- `add_pass(pass)`, `remove_pass(name)`, `get_pass(name)`
- `set_pass_enabled(name, enabled)`
- `declare_external_input(*names)`
- `validate() -> RenderGraphReport`
- `compile() -> list[RenderPass]`
- `execute(frame)`
- `destroy()`

`RenderGraphReport(is_valid, errors, warnings)`:
- `raise_for_errors()`

`RenderGraphError`.

## RenderFeature extension API

`RenderFeature(name="RenderFeature", after=(), before=(), requires=())`:
- `create_passes(frame_context) -> Iterable[RenderPass]`
- `initialize(frame_context)`
- `destroy()`

`RenderFeatureRegistry()`:
- `register(feature)`, `unregister(feature) -> bool`
- `features -> tuple`
- `apply_to(graph, frame_context, capabilities=None) -> RenderGraphReport`
- `destroy_all()`

## Shaders

`ShaderSource(identity, stage, source, entry="main", defines=())`:
- `with_defines(**defines) -> ShaderSource`

`ShaderCompiler(device, vfs)`:
- `compile_stage(shader) -> ShaderHandle`
- `create_program(stages, name="") -> ShaderHandle`
- `compile_from_memory(stage, source, identity=None, entry="main") -> ShaderHandle`

`ShaderIncludeError(message)`.

## Resource integration

`GpuResourceCache()`:
- `mesh_handle(key) -> Optional[MeshHandle]`
- `texture_handle(key) -> Optional[TextureHandle]`
- `set_mesh(key, handle)`, `set_texture(key, handle)`
- `clear()`

`bind_gpu_finalization(resource_manager, graphics) -> GpuResourceCache`.

## What is NOT in the public API

No raw ModernGL objects, GL enums, OpenGL object IDs, VAOs, or backend object
exposure. No SSRT, GI, AO, SSR, refraction, volumetric fog, sky, water,
vegetation, particles, camera optics, motion blur, dynamic resolution,
temporal upscale, path tracing, animation/skinning, Vulkan, profiler UI,
ImGui, gameplay UI, Physics, Input, World/Mapping, Audio. No TAA/SMAA/FXAA/
bloom/auto-exposure.
