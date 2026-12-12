# Data Foundation (NC-2)

NC-2 extends the NC-1 Core Kernel with CPU-side resource management and a
generic entity/component system. It establishes the data contracts that NC-3
Graphics will consume.

## Responsibility split

```
Resources:  CPU resource lifetime (identity, VFS, loaders, cache, async load)
ECS:        generic entity/component/transform data
Graphics:   GPU objects (future NC-3)
Physics:    body/collider state (future NC-4)
```

- **Resources owns CPU resource lifetime.** Future Graphics owns GPU objects.
- **ECS owns entity/component/transform data.** Future Graphics/Physics/World
  associate their own components with ECS entities.
- ECS deliberately owns no PBR materials, draw batches, rigid bodies, colliders,
  audio emitters, or map/sector identity.

## Resource architecture

### Resource identity vs residency

A `ResourceKey(type, path)` is an immutable, hashable identity independent of
whether the resource is loaded. Residency (the loaded CPU object) is tracked
separately by the `ResourceManager`.

### Virtual paths and VFS

- Virtual paths are normalized: backslashes → forward slashes, `.`/`//`
  collapsed, leading/trailing slashes stripped, `..` escapes rejected.
- Case is preserved (case-sensitive identity).
- The `VFS` mounts physical directories at virtual prefixes. All physical
  resolution flows through explicit mounts; no implicit CWD searches.
- Pack (.pak) reading is supported via `PakReader` (uncompressed and
  zstandard-compressed entries, malformed-header safe).

### Loader contract

A `Loader` decodes raw bytes into CPU-side resource data. The manager owns
identity, state, caching, task submission, and finalization; loaders only
understand formats. Loaders may optionally define a main-thread `finalize` and
a `cleanup`.

### Resource lifecycle

```
UNLOADED -> REQUESTED -> LOADING -> CPU_READY -> FINALIZING -> READY
                              \-> FAILED
                              \-> CANCELLED
```

- `request(key)` submits async work via NC-1 `TaskSystem` and returns a
  `ResourceHandle`.
- Repeated requests for the same key deduplicate (same handle).
- Resident lookup does not reread/redecode.
- Worker stage: VFS read + CPU decode. Main-thread finalizer: loader `finalize`
  + cache install + handle marked READY.
- Failures are retained on the handle; one failed resource does not stop the
  task system.
- Cancellation is cooperative via `TaskSystem`.
- `release(key)` drops one reference; `unload(key)` removes residency regardless
  of count. Stale handles cannot access a new generation.

### Runtime-generated resources

`register_value(key, value)` inserts an already-available CPU resource as READY
without touching the VFS or a loader. Used for procedural meshes, generated
textures, and simulation results.

### CPU formats

- `CpuMesh`: vertex/index data, vertex format, bounds (AABB + bounding sphere).
  No GPU buffers, VAOs, shaders, materials, or draw calls.
- `CpuTexture`: width/height/format + mip levels. No GPU texture/sampler.

Built-in loaders exist for the `mesh` and `texture` binary formats (small,
versioned, fixture-oriented formats).

## ECS architecture

### Entity handle

`Entity(index, generation)` is immutable and hashable. Freed indices are
recycled with an incremented generation, so stale handles cannot address a
resurrected entity.

### Allocator

Sparse/dense allocation with controlled growth (doubles when full). O(1)
expected allocate/free/validate; dense active iteration.

### Component storage

Generic object components stored in sparse-set-like `ComponentStorage` per type.
O(1)-expected add/get/remove; efficient iteration. No base class required.

### Transform

First optimized component. Contiguous float32 arrays for position, rotation
(quaternion [x,y,z,w]), scale, and column-major 4x4 matrices. Provides both
friendly per-entity access (`get_transform`) and high-throughput batch views
(`positions_view`, `rotations_view`, `scales_view`, `matrices_view`).

### Queries

`query(*component_types)` yields entities having all components, iterating the
smallest component set first. No query language or DSL.

## Thread model

**MAIN THREAD ONLY:** entity creation/destruction, component mutation, transform
mutation, resource finalization, Application lifecycle.

**WORKERS:** resource read/decode, CPU-only preparation that does not mutate
live ECS.

Workers never mutate live ECS. Main-thread finalizers mutate thread-affine
engine state.

## Application integration

`Application` now owns:

- `app.resources` (`ResourceManager`) — initializes after Tasks.
- `app.ecs` (`World`).

Shutdown order: stop loop → Resources (stop accepting requests, cancel pending,
unload residents) → TaskSystem → Modules → ECS clear → logging.

Modules access Resources and ECS through the public Application API.

## Deliberate NC-2 exclusions

No Graphics, GPU objects, OpenGL/Vulkan, Physics, rigid bodies, colliders,
Input, maps/sectors, prefabs, Audio, UI, gameplay, automatic cache eviction,
memory budgets, network resources, hot reloading, or a full source-asset cooker.
