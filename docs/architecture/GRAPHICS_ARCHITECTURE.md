# Graphics Core Architecture

Graphics provides a backend-neutral Core over one renderer. It is the
stage to introduce GPU objects, but it deliberately keeps the kernel shallow
and avoids a feature zoo.

## Responsibility split

```
Project
   ↓
Modules
   ↓
Core (Graphics)
```

- **Core Graphics** owns GPU resource lifetime and the frame rendering surface.
  It knows nothing about projects, physics, audio, or input.
- **Modules** build renderers, materials, and effects on top of the public
  Graphics API via `RenderFeature`.
- **Projects** call Core Graphics directly and use Modules.

Core MUST NOT import optional Modules. Core MUST NEVER import Projects.

## Directory structure

```
packages/core/engine/
    graphics/
        __init__.py          # Public surface
        graphics.py          # Graphics: high-level service, CPU->GPU conversion
        device.py            # GraphicsDevice contract (internal surface)
        handles.py           # Opaque resource handles (Buffer, Texture, Shader, ...)
        types.py             # Backend-neutral enums/types
        materials.py         # Material + render state
        cameras.py           # PerspectiveCamera, OrthographicCamera
        lights.py            # DirectionalLight, PointLight, SpotLight
        renderer3d.py        # Default batched forward 3D renderer
        renderer2d.py        # Default batched 2D sprite renderer
        render_targets.py    # RenderTarget + RenderTargetManager
        culling.py           # FrustumCuller (vectorized AABB vs planes)
        render_graph.py      # RenderGraph + RenderPass (validated execution order)
        features.py          # RenderFeature + RenderFeatureRegistry (extension API)
        shaders.py           # ShaderSource + ShaderCompiler (includes, namespaces)
        loaders.py           # CPU->GPU loader finalizers
        resource_integration.py  # GpuResourceCache + bind_gpu_finalization
        shaders/             # Minimal Core shaders only
packages/providers/
    graphics-opengl/pymordial_graphics_opengl/
        device.py            # OpenGL/ModernGL provider (private objects)
tests/
    graphics/
    integration/
    benchmarks/
docs/
    architecture/GRAPHICS_ARCHITECTURE.md
    guides/GRAPHICS.md
    guides/CUSTOM_SHADERS.md
    guides/RENDER_FEATURES.md
    reference/GRAPHICS_API.md
```

## Layer boundaries

```
Graphics (high-level API)
    ->
GraphicsDevice contract (internal surface)
    ->
OpenGLBackend (ModernGL/OpenGL objects, private)
    ->
ModernGL / OpenGL
```

Only the backend may know that ModernGL/OpenGL exists. No normal Core Graphics
file exposes raw ModernGL objects, GL enums, or OpenGL object IDs in its public
contract.

## Cold vs hot path

**COLD** (clarity over micro-optimization):

- initialization
- Module discovery/registration
- dependency validation
- configuration loading
- shader compilation / include expansion
- shutdown

**HOT** (shallow, predictable, low-allocation):

- frame loop
- fixed update
- Module update dispatch
- main-thread task finalization
- event flushing
- draw dispatch

Module order is resolved once at startup and cached; no per-frame discovery.

## Handle contract

Graphics resources are referenced through opaque handles:

- `BufferHandle`, `TextureHandle`, `SamplerHandle`, `ShaderHandle`,
  `RenderTargetHandle`, `MeshHandle`

Handles are immutable, cheap to copy, resource-type-safe, and carry a
generation so stale handles are rejected safely. No backend object is exposed.

Backend-owned resource tables map handle identities to actual objects.

## GraphicsDevice contract

The internal surface between high-level Graphics and the backend expresses
graphics concepts, not renamed OpenGL calls:

- **Buffer**: create/update/destroy
- **Texture**: create/update/destroy
- **Sampler**: create/destroy
- **Shader**: create_stage/create_program/destroy
- **Target**: create_render_target/resize/destroy
- **Draw**: begin_pass/end_pass/draw/draw_indexed/draw_instanced/dispatch
- **Output**: present/readback
- **State**: bind_texture/set_uniform

## OpenGL backend

ModernGL/OpenGL objects remain private to `providers.graphics.opengl.device`.
Higher layers hold a `GraphicsDevice` and opaque handles only.

Robust backend shutdown releases all GPU resources before context release.

## Capabilities

`GraphicsCapabilities` is immutable/read-only to consumers:

- backend name
- compute support
- instancing
- indirect draw
- maximum texture size
- headless/offscreen support

## CPU -> GPU integration

Core `CpuMesh` and `CpuTexture` resources are converted to GPU handles on the main thread
via `Graphics.create_mesh_from_cpu` / `Graphics.create_texture_from_cpu`.

`Resources` must not import Graphics. `Application` owns both and wires
main-thread GPU upload finalizers through `bind_gpu_finalization`, which
registers loaders on the `ResourceManager` and caches GPU handles in a
`GpuResourceCache`.

Required integration path:

```
ResourceManager.request(CpuMesh)
    -> worker VFS read/decode
    -> CPU resource ready
    -> main-thread finalizer
    -> Graphics.create_mesh_from_cpu
    -> MeshHandle
```

## Shader system

Shader source may come from:

- Resource/VFS file
- Module resource
- Project resource
- in-memory/generated source

Identity is a `ResourceKey` so equal filenames in different scopes never
collide. All compilation goes through `GraphicsDevice`/`OpenGLBackend`.

GLSL is used for the OpenGL backend. No new shader language is invented.

### Includes

- Relative includes resolve relative to the current shader resource.
- Explicit cross-scope includes resolve through `ResourceKey`.
- Traversal escaping mount boundaries, recursive include cycles, missing
  includes, and excessive recursion are rejected.
- Expanded source/dependency results are cached.

### Ownership direction

- Core shader may depend on Core includes only.
- Module shader may depend on Core and its own Module resources.
- Project shader may depend on Core, selected Modules, and Project resources.
- Core never depends on Module/Project shader resources.

## Materials

Core `Material` owns shader/program selection, scalar/vector parameters,
texture bindings, sampler bindings, and render state. It contains no feature
booleans like `is_water` or `use_ssrt`. Advanced Modules create their own
conventions using this mechanism.

Default materials: Unlit and Basic Lit.

## Cameras

`PerspectiveCamera` and `OrthographicCamera` describe views: transform/view,
projection, viewport, near/far, aspect, matrices. No camera behavior (fly,
follow, orbit) — Modules implement that later.

## Lights

Generic descriptions for `DirectionalLight`, `PointLight`, `SpotLight`. They
describe lighting intent, not renderer implementation. The public API does not
promise clustered/deferred/forward+.

## Default 3D renderer

A small batched forward renderer. Render items are grouped by queue, culled,
then grouped by (mesh, program) for instanced draws. Supports frustum culling
of bounded renderables.

## Default 2D renderer

Batched 2D renderer: orthographic camera, textured/colored quads, layering,
alpha blending, mandatory sprite batching. Compatible sprites (same texture +
layer) are batched into a single instanced quad draw.

## Render targets / offscreen / readback

Render targets with color and optional depth attachments. Offscreen rendering
via `begin_pass(render_target=...)`. Readback via `readback(render_target=...)`.

## Compute

Compute shaders via `create_compute_shader` / `dispatch`. Storage buffers
supported for compute read/write.

## RenderGraph

A small validated render graph. A pass declares inputs/outputs and ordering
constraints (`after`/`before`). The graph validates missing inputs, duplicate
outputs, unknown ordering references, and cycles before execution, then
produces a deterministic execution order.

## RenderFeature extension API

`RenderFeature` contributes passes to a `RenderGraph` using only public
Graphics APIs. It owns its shaders/resources and releases them on `destroy`.
`RenderFeatureRegistry` collects features, applies ordering constraints, and
validates against the graph.

A toy custom render feature can be added without editing renderer internals.

## What Graphics deliberately does not implement

SSRT, GI, AO, screen-space reflections, refraction, transmission stack,
volumetric fog, Earth atmosphere, sky system, water, vegetation, production
particle system, camera optics, lens flare, motion blur, dynamic resolution,
temporal upscale, SSDM, legacy decal system, path tracing, advanced offline
renderer, animation/skinning, Vulkan, profiler UI, debug menu, ImGui,
gameplay UI, Physics, Input, World/Mapping, Audio.

No TAA, SMAA, FXAA, bloom, or auto-exposure restored merely because the
backup had implementations.
