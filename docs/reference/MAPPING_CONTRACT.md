# Map Format Contract

Authoritative description of the PyMordial map/sector data format and its
runtime interpretation. This document describes **current behaviour** as
implemented in `engine/world/mapping/`.

Status: implemented (schema version 1).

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
