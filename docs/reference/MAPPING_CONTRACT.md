# Map Format Contract

Authoritative description of the PyMordial map/sector data format and its
runtime interpretation. This document describes **current behaviour** as
implemented in `engine/world/mapping/`.

Status: implemented (schema version 1).

## Runtime ownership layers

Runtime state is split into four layers with distinct lifetimes. Do not merge
them.

### Sector-owned runtime state

Ordinary world content created by `SectorInstance.activate` and destroyed by
`SectorInstance.deactivate`: geometry, collision, props, local lights, triggers,
and entity scripts. Lifetime is exactly one Sector activation.

### Map-bounded Module runtime state

State owned by a `ProjectModule` for the current Map/world. The Player runtime
entity is the reference case: the Module creates its own ECS entity and
character controller from the authored descriptor, and that runtime survives
individual Sector activation/deactivation. It is destroyed on `on_map_end` and
recreated on `on_map_start`, so it never outlives its Map.

Modules receive Map lifecycle notifications through `ProjectModule.on_map_start`
and `ProjectModule.on_map_end`, invoked by `ProjectApp.notify_map_start` /
`notify_map_end` (wired from `MapManager.load_map` / `teardown`). These hooks are
idempotent and are the only Map-bound lifecycle boundary; there is no generic
persistent-entity registry.

### Project/service runtime state

Objects owned above the Map: `ProjectModule` instances, `CameraManager` and its
`VirtualCamera`s, the `EarthSky` Module, and the render pipeline environment
provider. Their internal Map-bound bindings may have narrower lifetimes.

### Authored configuration anchors

`player`, `main_camera`, and `earth_sky` authored entities are configuration /
spawn descriptors. They set `"runtime": false` so Sector activation does not
instantiate a runtime ECS node for them; the owning Project/Module creates the
runtime object. Authored location does not imply runtime ownership.

`EntityAddress` addresses Sector-owned world content only. It is not used as a
fake identity for Module-owned runtime state. ECS IDs remain ephemeral runtime
handles and are never saved identity.

## Entity identity

Entity authoring IDs remain local strings and are unique across roots and
descendants within one Sector. ECS integer IDs remain ephemeral runtime handles.

World lookup supports:

- `SectorInstance.find_entity("local_id")` for Sector-local lookup.
- `MapManager.find_entity(EntityAddress(sector_id, entity_id))` for qualified lookup.
- legacy `MapManager.find_entity("local_id")` for the compatibility case.

Legacy unqualified lookup returns `None` for no active matches, returns the node
for one match, and raises `AmbiguousEntityAddressError` for multiple active
matches. Qualified lookup does not activate or load a Sector.

## Script identity and signaling

`MapEntityNode` carries the stable `sector_id` of its owning Sector as runtime
identity metadata. Root nodes receive it from `SectorInstance.activate`, and
child nodes inherit it during recursive spawn. It is never mutated.

`ScriptRunner` registers scripts under the qualified `EntityAddress`
(`sector_id`, `entity_id`) derived from the owning node. Identical local scripted
IDs in different active Sectors are therefore independent registrations.

Signaling supports:

- `signal_entity(EntityAddress(sector_id, entity_id), ...)` targets exactly one
  address bucket and never falls back to another Sector.
- legacy `signal_entity("local_id", ...)` resolves only when exactly one
  registered address matches that local ID.
- zero matching addresses preserve the existing no-target result (`0`).
- multiple matching addresses raise `AmbiguousEntityAddressError` before any
  script is signaled, so ambiguity is side-effect free.

Multiple scripts attached to one `EntityAddress` are not ambiguous; they all
receive the signal. Attachment is idempotent per script object.

Sector teardown detaches only the scripts owned by that Sector's nodes, so
deactivating one Sector leaves other Sectors' scripts operational. Reactivation
creates fresh script instances registered under the same logical address; stale
pre-unload script objects never receive later signals. ECS IDs remain unrelated
to logical script addressing, and no lookup or signal activates a Sector.

`TriggerActionDef.target` remains a legacy mixed-purpose string and has not been
redesigned; trigger `SIGNAL_ENTITY` dispatch continues to pass a string and
therefore uses the unique-only compatibility behavior above.

## Multi-Sector identity model (SLH-1B)

The complete identity model separates four layers that must never be merged:

1. **Local authoring ID** — a human-authored string (`tree_001`). It is unique
   across one Sector's full hierarchy (roots and all descendants) and may be
   reused freely in another Sector.
2. **Sector identity** — the stable `SectorDef.name`. It is unique within one
   Map's runtime Sector registry and does not change across unload/reactivation.
3. **Qualified world address** — `EntityAddress(sector_id, entity_id)`. It is
   immutable, hashable, and structurally comparable. It may remain meaningful
   while the Sector is inactive, and it never activates or loads content.
4. **ECS ID** — an ephemeral integer runtime handle. It is not a world identity
   and may change after reactivation.

### Lookup

- `SectorInstance.find_entity(local_id)` searches only that Sector.
- `MapManager.find_entity(EntityAddress(...))` resolves exactly one active
  Sector and never falls back to another Sector.
- `MapManager.find_entity("local_id")` returns `None` for zero active matches,
  the node for exactly one match, and raises `AmbiguousEntityAddressError` for
  multiple matches. It never chooses the first match and never activates a
  Sector.

### Lifecycle

- Deactivation makes a Sector's runtime entities unavailable; equivalent IDs in
  other active Sectors remain valid.
- Reactivation recreates runtime nodes and scripts for the same logical
  addresses. ECS IDs are not preserved.

### Content author guidance

- Use simple local IDs; do not globally prefix every ID.
- Use qualified `EntityAddress` values for cross-Sector runtime operations.
- Do not persist ECS IDs.
- Do not assume a qualified address means the target is currently active.
- Do not expect lookup to stream or activate content.

`EntityAddress` is a runtime logical identity, not a permanent save-game ID.

## World Content Lab

`projects/minimal/worlds/world_content_lab.json` is a `MapDef` with two
simultaneously active Sectors:

- `workshop_west` — construction/mechanics district (arch, ramp, low ceiling,
  full collision-station set, unique `west_landmark`).
- `workshop_east` — raised-platform district (platform, steps, primitive
  demonstrations, unique `east_landmark`).

Both Sectors intentionally reuse the local IDs `signal_switch`, `entry_lamp`,
`storage_crate`, and `district_marker`, and both contain a nested fixture group
with repeated `nested_indicator` / `nested_support` descendants. This makes the
lab a live demonstration of qualified addressing, ambiguity handling, and
Sector-local hierarchy identity. The `entry_lamp` entities use the project-owned
`SignalLamp` script to show qualified signal isolation.

## Sector lifecycle

`SectorInstance` activation is transactional from the caller's perspective:
either activation reaches `ACTIVE`, or an entity spawn failure rolls back every
Sector-owned runtime resource and restores `LOADED` before re-raising the
original error.

Nodes are registered as activation-owned before `MapEntityNode.spawn()` begins.
This covers failures after ECS allocation, physics attachment, script creation,
trigger registration, or child spawning. Rollback destroys only nodes owned by
that Sector and does not affect other active Sectors.

- `deactivate()` destroys live runtime state and retains `SectorDef` for reuse.
- `unload()` additionally clears a file-backed cached `SectorDef`, allowing it
  to be loaded again later.
- `ACTIVATING` remains resumable by budgeted `activate(app, budget=N)` calls.
- Failed staged activation rolls back nodes from all earlier chunks as well as
  the currently failing entity.

## 1. Container structure

A map file is loaded either as a `SectorDef` (via `load_sector_file`) or a
`MapDef` (via `load_map_file`). The current content lab
(`projects/minimal/worlds/world_content_lab.json`) is loaded as a **sector**.

### Top-level fields

| Field | Required | Type | Default | Runtime effect |
|---|---|---|---|---|
| `schema_version` | No | int | 1 | Informational. Must be an int; values > 1 are rejected. |
| `name` | No | str | `"sector"` / `"map"` | Label only. Must be non-empty. |
| `bounds` | No | `{center, half_extents}` | `center=(0,0,0)`, `half_extents=(50,50,50)` | Sector spatial containment (`SectorInstance.contains_point`). Only present on `SectorDef`, not `MapDef`. |
| `entities` | No | list | `[]` | Each entry becomes a runtime entity via `MapEntityNode.spawn`. |

### Entity structure

| Field | Required | Type | Default | Runtime effect |
|---|---|---|---|---|
| `id` | No | str | `"entity"` | Runtime identity string. Must be unique within a sector (validated at load). |
| `transform` | No | `{position, rotation, scale}` | position `(0,0,0)`, rotation `(0,0,0,1)`, scale `(1,1,1)` | World transform of the entity/rigid body. |
| `visual` | No | `VisualDef` | none | Rendered shape, color, material parameters. |
| `physics` | No | `PhysicsDef` | none | High-level physics role and material. Parsed but does not directly create a body. |
| `collision` | No | `CollisionDef` | none | Explicit physical collider. If omitted, may be auto-derived from visual/physics. |
| `properties` | No | dict | `{}` | Generic project/module configuration. `capability` key is read by project/module systems, not by the map loader. |
| `scripts` | No | list | `[]` | Attached behavioral scripts. |
| `trigger` | No | `TriggerDef` | none | Trigger zone registration. |
| `prefab` | No | str | none | Prefab template reference. |
| `children` | No | list | `[]` | Child entity definitions, spawned recursively. |
| `runtime` | No | bool | `true` | When `false`, this entry is a configuration/spawn descriptor only: Sector activation does not instantiate a runtime node for it. The owning Project/Module creates any runtime object it describes. |

## 2. Transform convention

### Position
- **Space:** World space after parent-child composition (`M_world = M_parent * M_child`).
- **Axis convention:** Right-handed, Y-up. +X right, +Y up, +Z backward, -Z forward.
- **Default:** `(0, 0, 0)`.
- **Consumers:** ECS rigid-body state position, Rapier rigid body position, transform matrix column 3.

### Rotation
- **Representation:** Quaternion.
- **Component ordering:** `[x, y, z, w]`.
- **Coordinate convention:** Right-handed.
- **Normalization:** None at parse time. The loader does not normalize quaternions.
- **Default:** `(0, 0, 0, 1)` (identity).
- **Consumers:** ECS rigid-body state rotation, Rapier rigid body rotation, transform matrix.

### Scale
- **Affects rendering:** Yes. Applied via the ECS transform matrix (`trs_to_mat4` multiplies rotation columns by scale).
- **Affects explicit collision:** **No.** Entity scale is not passed to Rapier for explicitly authored colliders. Primitive dimensions, inline vertices, compound child offsets/dimensions/rotations are all used as-is in body-local coordinates.
- **Affects auto-derived collision:** Yes. When collision is omitted and `resolved_collision()` synthesizes a collider from the visual, dimensions are multiplied by `transform.scale * 0.5` (e.g. `(sx * 0.5, sy * 0.5, sz * 0.5)` for boxes).

## 3. Visual vs physical geometry

**Visual geometry describes appearance. Collision geometry describes physical representation. They can intentionally differ.**

Example: `visual.shape = "arch"` does not require `collision.shape = "arch"`. An arch may use an explicitly authored compound collider instead. The visual and collision blocks are structurally independent.

## 4. Explicit collision geometry

### Supported explicit collision shapes

These are the shapes the runtime collision dispatcher can construct directly:

| Shape | dimensions convention |
|---|---|
| `box` / `cube` | `[half_x, half_y, half_z]` |
| `sphere` | `[radius]` |
| `capsule` | `[half_height, radius]` |
| `cylinder` | `[half_height, radius]` |
| `cone` | `[half_height, radius]` |
| `plane` | `[half_x, half_z, thickness]` |
| `round_box` | `[half_x, half_y, half_z]` |

### Inline geometry (`convex` / `trimesh`)

- Vertices are body-local coordinates, used as-is (no manual transformation in the loader).
- The owning rigid body's world position/rotation transforms the local geometry into world space at runtime (Rapier composition).
- **Entity scale is NOT applied** to inline vertices.
- Indices are `[a, b, c]` triangles, validated for bounds.
- Convex requires at least 4 vertices.

### Compound geometry

- A `compound` collision attaches multiple colliders to **one** rigid body.
- Each child has a body-local `offset`, body-local `rotation`, and per-shape `dimensions`.
- **Entity scale is NOT applied** to child offsets, dimensions, or rotations.
- Nested compound children are rejected.
- Child world placement = `body_world_transform * child_local_transform`. For a non-identity body rotation, child world position = `body_position + body_rotation * child_offset`.

### `none` / disabled

- `shape: "none"` or `enabled: false` suppresses physics body creation for that entity.
- The remaining collision fields are ignored when `shape: "none"` is set.

## 5. Automatic collision derivation

When `collision` is omitted, `resolved_collision()` may synthesize a collider from the visual and/or physics declaration. This is a separate path from explicitly authored physical geometry:

- Explicit collision = developer-authored physical geometry (body-local, not scaled by entity transform).
- Auto-derived collision = engine-generated approximation derived from visual/entity data (scale may be applied during derivation).

Auto-derivation supports visual primitive shapes (`box`, `cube`, `sphere`, `capsule`, `cylinder`, `cone`, `plane`, `pyramid`, `ramp`/`wedge`/`stairs`, `arch`, `prism`, `pipe`) and converts them into `box`, `cylinder`, or `compound` representations.

## 6. Capabilities

`properties` is generic project/module configuration data. The `capability` key (e.g. `"camera"`, `"player"`, `"earth_sky"`) is interpreted by owning project/module systems, not by the map foundation. The map loader stores `properties` as-is and performs no capability-specific logic.

Unknown capabilities are silently ignored by the map foundation.

## 7. Validation

Validation occurs at map load time, before any runtime construction:

- `schema_version` must be an integer; values > 1 rejected.
- Entity IDs must be non-empty and unique within a sector.
- Sector/map names must be non-empty.
- Transform position/rotation/scale must be sequences of the correct length with finite floats.
- Visual shape must be a known visual shape (or have `mesh_path`).
- Explicit collision shape must be a known explicitly constructible collision shape. Visual-only shapes (`ramp`, `stairs`, `pyramid`, `arch`, `pipe`, `prism`) are rejected as explicit collision shapes with a useful error.
- `dimensions` arity is validated per shape (e.g. sphere requires exactly 1 value, box requires 3).
- Convex/trimesh vertices must be non-empty, 3 floats each, finite.
- Trimesh/compound indices must be valid integer triples within vertex bounds.
- Compound children are individually validated; nested compounds rejected.

## 9. Collision Geometry Debug View

The engine provides a runtime debug visualization of the ACTUAL physical collision geometry as used by the physics runtime. This is a visualization-only system that never creates, modifies, or queries physical colliders.

### 9.1 Enabling the Debug View

The collision geometry overlay is toggled via the F2 debug panel:

    Debug Menu (F2) → Diagnostics: Render Views → [ ] Collision Geometry

Default state: **OFF**. When OFF, no collision overlay is rendered, physics is unchanged, and no per-frame debug work is performed.

When ON, the overlay renders the physics-authoritative collider geometry over the normal scene rendering.

### 9.2 Authoritative Data Source

The visualization derives from `PhysicsManager` collider metadata, which records the exact collider descriptors passed to Rapier at attach time. Body world transforms are read from the live physics runtime each frame, so the overlay tracks dynamic/moving bodies correctly.

The debug geometry is derived from the physics-authoritative representation, NOT from visual geometry. For example:

- `visual.shape = "arch"` with `collision.shape = "compound"` → visualizes the actual compound children
- `visual.shape = "pyramid"` with `collision.shape = "convex"` → visualizes the actual convex hull

### 9.3 Supported Collision Visualization

| Collider Type | Visualization |
|---|---|
| **Primitives** | box/cube, sphere, capsule, cylinder, cone, plane, round_box |
| **Explicit Geometry** | convex hull (wireframe edges), trimesh (triangle edges) |
| **Compound** | Every child individually, respecting local offset/rotation |
| **Disabled** | No overlay (entities with `collision.enabled = false`) |

### 9.4 Transform Correctness

Debug geometry agrees with physics runtime transforms:

- **Primitive/Convex/Trimesh**: `world_geometry = body_world_transform * collider_local_geometry`
- **Compound Children**: `child_world_transform = body_world_transform * child_local_transform`

Entity visual scale is NOT applied to explicit collider geometry. Current runtime body transforms are used (not initial map transforms).

### 9.5 Visual Style

Bright green wireframe/edges for active solid colliders. Compound children have clearly visible separate boundaries. Trimesh/convex geometry exposes enough topology to understand the physical shape.

### 9.6 Visualization Only

The Collision Geometry View is visualization-only. It never:
- Creates physical colliders
- Modifies existing colliders
- Changes collision response
- Affects raycasts
- Modifies map files
- Alters player movement
- Persists debug state into map content

When disabled, the overlay cleanly disappears.

### 9.7 Files

- `engine/debug/collision_debug.py` — `CollisionDebugRenderer`: physics-authoritative collision geometry visualization.
- `engine/debug/debug_draw.py` — `DebugDraw`: oriented collider debug primitives.
- `engine/debug/debug_menu.py` — F2 panel "Collision Geometry" toggle.
- `engine/app/project_app.py` — `ProjectApp`: collision debug rendering integration in `on_render_step`.

## 10. Files

- `engine/world/mapping/schema.py` — Typed dataclasses and JSON load/save/validation.
- `engine/world/mapping/entity_node.py` — `MapEntityNode`: bridges `EntityDef` to ECS entity + Rapier body.
- `engine/world/mapping/sector.py` — `SectorInstance`: sector lifecycle and entity spawning.
- `engine/world/mapping/map_manager.py` — `MapManager`: sector hosting, triggers, scripts, streaming.
- `engine/world/mapping/transform_math.py` — `combine_transforms`: parent-child transform composition.
- `engine/core/ecs.py` — `EntityManager.create_entity`, `recompute_matrix`.
- `engine/physics/rapier_world.py` — `PhysicsManager`: body/collider creation.
- `engine/core/math_utils.py` — `trs_to_mat4`, quaternion math.
- `engine/debug/collision_debug.py` — `CollisionDebugRenderer`: physics-authoritative collision geometry visualization.
- `engine/debug/debug_draw.py` — `DebugDraw`: oriented collider debug primitives.
- `engine/debug/debug_menu.py` — F2 panel "Collision Geometry" toggle.
- `engine/app/project_app.py` — `ProjectApp`: collision debug rendering integration in `on_render_step`.
