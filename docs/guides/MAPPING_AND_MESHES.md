# Mapping Geometry, Meshes & Collision Guide

This guide covers all built-in shapes, architectural brushes, custom 3D mesh assets (`.pm_mesh` and `.obj`), material parameters, and compound/auto-derived physics colliders supported by the PyMordial mapping system.

---

## 0. Schema Versioning, Migration & Validation

Serialized map/sector files carry an explicit `schema_version` (currently `CURRENT_MAP_VERSION = 1`, defined in `engine/world/mapping/schema.py`).

- **Authored vs runtime:** `SectorDef`/`MapDef` are the authored data types; `SectorInstance` is the runtime lifecycle abstraction; `MapEntityNode` bridges an authored `EntityDef` to a runtime ECS entity + Rapier body.
- **Migration boundary:** `load_sector_file` / `load_map_file` detect the version, run `_migrate` up to `CURRENT_MAP_VERSION`, then validate before constructing runtime objects. v1 is the only real schema version, so migration is currently a no-op boundary reserved for future evolution.
- **Legacy/unversioned content:** files without a `schema_version` are interpreted as the current version (`LEGACY_UNVERSIONED_VERSION`). This keeps pre-versioning project content loadable.
- **Unsupported versions:** a `schema_version` newer than `CURRENT_MAP_VERSION` raises `MappingSchemaError` before any runtime construction.
- **Validation:** loaders reject empty/duplicate entity IDs within a sector, empty sector/map names, and duplicate sector names within a map. Errors raise `MappingSchemaError` with context.

### World Content Lab

The minimal project loads `projects/minimal/worlds/world_content_lab.json` — a compact, extensible scene demonstrating the collision features currently implemented. Stations are spaced along the X axis (viewed from +X toward −X): `station_compound_gate` (arch), `station_trimesh_ramp` (ramp), `station_convex` (pyramid), `station_capsule`, `station_sphere`, `station_box`, and `station_none` (pass-through sphere, offset into a separate lane at `z = 4`). Every solid station rests on the floor (`position.y = half_height`) and its visual primitive matches its collider shape. The previous 262-entity scene is preserved as `projects/minimal/worlds/legacy_minimal_scene.json` for legacy-schema compatibility and regression testing. The lab is laid out with open space reserved for future areas (external meshes, materials, lights, SSRT checks, Data Layers, streaming).

The lab is verified by `tests/world/test_world_content_lab.py`, which loads the real JSON through the normal mapping lifecycle and asserts station identity, runtime body creation, raycast hits, compound child positions, floor alignment, and player-KCC non-penetration.

---

## 1. Built-In Visual Shapes (`VisualDef.shape`)

Every map entity's visual geometry is declared via `VisualDef` (`"visual"` in map JSON). All unit shapes are centered at `(0, 0, 0)` and scaled by `transform.scale` `[sx, sy, sz]`.

### 1.1 Core Primitives

| Shape | Local Half-Extents | Geometry & Orientation | Auto-Derived Collider (when `collision` omitted) |
|---|---|---|---|
| `"cube"` (or `"box"`) | `(0.5, 0.5, 0.5)` | $1 \times 1 \times 1\text{ m}$ axis-aligned box | `box` with dimensions `(0.5*sx, 0.5*sy, 0.5*sz)` |
| `"sphere"` | `(1.0, 1.0, 1.0)` | Unit sphere (24 sectors $\times$ 16 stacks) | `sphere` with radius `0.5 * max(sx, sy, sz)` |
| `"plane"` | `(0.5, 0.0, 0.5)` | Flat quad in the `XZ` plane (`Y = 0`) | `plane` with `(0.5*sx, 0.5*sz, 0.05)` |
| `"capsule"` | `(0.4, 0.9, 0.4)` | Capsule aligned along `Y` | `capsule` with `(half_h=0.5*sy, radius=0.5*sx)` |
| `"cylinder"` | `(1.0, 0.5, 1.0)` | Cylinder aligned along `Y` | `cylinder` with `(half_h=0.5*sy, radius=1.0*sx)` |
| `"cone"` | `(0.5, 0.5, 0.5)` | Cone aligned along `Y`, apex at `+0.5` | `cone` with `(half_h=0.5*sy, radius=0.5*sx)` |
| `"water"` | `(0.5, 0.0, 0.5)` | Rendered by `WaterPass` (excluded from MDI) | None |

### 1.2 Architectural Brush Primitives

| Shape | Local Half-Extents | Geometry & Orientation | Auto-Derived Collider (when `collision` omitted) |
|---|---|---|---|
| `"ramp"` (alias `"wedge"`) | `(0.5, 0.5, 0.5)` | Wedge rising from `+Z` (`y = -0.5`) to `-Z` (`y = +0.5`) | Smooth angled `box` slope flush with the ramp face |
| `"stairs"` | `(0.5, 0.5, 0.5)` | 8-step staircase ascending from `+Z` to `-Z` | Smooth angled `box` slope (prevents KCC step-stutter) |
| `"pyramid"` | `(0.5, 0.5, 0.5)` | 4-sided pyramid, square base at `y = -0.5`, apex at `y = +0.5` | `box` with `(0.5*sx, 0.5*sy, 0.5*sz)` |
| `"prism"` | `(0.5, 0.5, 0.5)` | Regular 6-sided hexagonal prism along `Y` | `cylinder` with `(half_h=0.5*sy, radius=0.5*sx)` |
| `"arch"` | `(0.5, 0.5, 0.5)` | Walk-through archway spanning `X in [-0.5, 0.5]` (pillars + semicircular arch) | 3-box `compound` collider (left pillar, right pillar, lintel) |
| `"pipe"` | `(0.5, 0.5, 0.5)` | Hollow cylindrical conduit along `Y` (`r_in = 0.36`, `r_out = 0.5`) | `cylinder` with `(half_h=0.5*sy, radius=0.5*sx)` |

> **Tip (`ramp` and `stairs` orientation):**
> At default rotation `[0, 0, 0, 1]`, both `ramp` and `stairs` climb from `+Z` (low end) toward `-Z` (high end). To rotate a ramp to climb along `+X`, `-X`, or `+Z`, set `transform.rotation` to a Y-axis quaternion (`±90°` or `180°`). The auto-derived sloped collider automatically rotates with `transform.rotation`.

---

## 2. `VisualDef` Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `shape` | `str` | `"cube"` | Built-in shape name (see tables above). Normalized to lowercase; `"wedge"` normalizes to `"ramp"`. |
| `material` | `str \| None` | `None` | Material preset name from `MaterialRegistry` (e.g. `"concrete"`, `"metal"`). |
| `color` | `[r, g, b]` | `[1.0, 1.0, 1.0]` | Base albedo tint (linear RGB). |
| `roughness` | `float` | `0.5` | PBR surface roughness (`0.0` mirror to `1.0` matte). |
| `metallic` | `float` | `0.0` | PBR metallic factor (`0.0` dielectric to `1.0` metal). |
| `ao` | `float` | `1.0` | Ambient occlusion multiplier. |
| `emissive_intensity` | `float` | `0.0` | HDR emissive boost (`> 0` makes the surface glow). |
| `layer_idx` | `int` | `0` | Texture array / material layer index. |
| `cast_shadow` | `bool` | `true` | Whether the entity casts shadows in CSM / spot shadow passes. |
| `is_visible` | `bool` | `true` | If `false`, no visual mesh is rendered (useful for invisible colliders). |
| `mesh_path` | `str \| None` | `None` | Path to a custom `.pm_mesh` or `.obj` 3D model file. Overrides `shape` rendering. |
| `submesh_index` | `int` | `0` | Reserved submesh index for multi-part meshes. |

---

## 3. Custom 3D Meshes (`.pm_mesh` & `.obj`)

You can place arbitrary 3D models in your maps by setting `visual.mesh_path`.

### Supported Formats
- **`.pm_mesh`**: PyMordial's 32-byte cache-aligned binary mesh format (`engine/assets/mesh_format.py`). Loads with zero parsing overhead.
- **`.obj`**: Standard Wavefront OBJ (`v`, `vt`, `vn`, `f` with triangles or n-gons). Automatically compiled into a cached `PMMesh` with computed face normals and UV tangents on first load.

### Path Resolution Order
`MeshAssetRegistry` (`engine/assets/mesh_registry.py`) resolves `mesh_path` in the following order:
1. Absolute path (if it exists)
2. Path relative to current working directory
3. Path relative to `app.config.project_dir`
4. Path relative to `app.config.assets_dir`

### Runtime Behavior & Limits
- **MegaBuffer & MDI**: On spawn, `MapEntityNode` uploads the mesh once into `MegaBuffer` and registers its shape key in `EntityManager.register_shape(...)`. Multiple entities sharing the same `mesh_path` are automatically instanced in a single GPU Multi-Draw Indirect batch.
- **Shape Slot Limit**: `EntityManager` uses `uint8` shape IDs, supporting up to **256** distinct shapes (13 built-in + up to 243 custom meshes) simultaneously.
- **Auto-Derived Collision**: If neither `collision` nor `physics` is specified on a `mesh_path` entity, `MapEntityNode` automatically creates a `fixed` box collider matching the mesh's exact bounding box scaled by `transform.scale`.

---

## 4. Physics & Compound Colliders (`CollisionDef` / `PhysicsDef`)

### 4.1 `CollisionDef` Parameters

| Parameter | Type | Default | Description |
|---|---|---|---|
| `enabled` | `bool` | `true` | Set `false` for visual-only props (no physics body). |
| `body_type` | `str` | `"fixed"` | `"fixed"`, `"dynamic"`, `"kinematic_position"`, or `"kinematic_velocity"`. |
| `shape` | `str` | `"box"` | Collision type: a primitive (`"box"`, `"cube"`, `"sphere"`, `"capsule"`, `"cylinder"`, `"cone"`, `"plane"`, `"round_box"`), or `"none"`, `"convex"`, `"trimesh"`, `"compound"`. |
| `dimensions` | `float[]` | `[0.5, 0.5, 0.5]` | Half-extents `[hx, hy, hz]` for boxes; `[radius]` for spheres; `[half_h, radius]` for capsule/cylinder/cone. |
| `friction` | `float` | `0.8` | Surface friction coefficient. |
| `restitution` | `float` | `0.0` | Bounciness (`0.0` inelastic to `1.0` elastic). |
| `density` | `float \| None` | `None` | Mass density in $\text{kg/m}^3$ (for `dynamic` bodies). |
| `is_sensor` | `bool` | `false` | If `true`, acts as a trigger volume without physical blocking. |
| `source` | `str` | `"inline"` | Geometry source for `convex`/`trimesh`. Only `"inline"` is implemented; other values fail validation. |
| `vertices` | `[x,y,z][]` | `None` | Inline vertex list for `convex`/`trimesh`. |
| `indices` | `[a,b,c][]` | `None` | Inline triangle index list for `trimesh`. |
| `compound` | `SubColliderDef[] \| None` | `None` | Child colliders for `shape: "compound"`. |

**Collision precedence:** an explicit `collision` block is authoritative. Omitting `collision` falls back to automatic derivation from `visual`/`physics`. An explicit `shape: "none"` (or `enabled: false`) suppresses automatic derivation entirely — useful for decorative meshes.

**Dimension convention:** `dimensions` are **half-extents** for boxes (`[hx, hy, hz]`), **radius** for spheres (`[radius]`), and `[half_height, radius]` for capsule/cylinder/cone. The authored `transform.scale` multiplies these. The sphere visual primitive is generated at radius 1.0, so `MapEntityNode` scales sphere visuals by 0.5 to match the authored scale and collider radius.

**Transform/pivot convention:** an entity's `transform.position` is the **center** of its shape (all primitives are centered at their local origin). To rest an object on the ground, author `position.y = half_height` (e.g. a 1 m box rests at `y = 0.5`).

**Player movement:** the Player Module uses Rapier's Kinematic Character Controller (`PhysicsManager.create_character_controller` / `move_character`). Horizontal and vertical movement are resolved together by one collision-aware sweep, so the player stops at walls, slides along surfaces, and lands correctly. The controller uses a small `offset` (0.02 m) for stable movement; this is the only intentional separation between the player capsule and surfaces.

**Inline mesh collision** (`convex`/`trimesh`) is intended for small procedural/test geometry. External visual/asset-derived collision sources are deferred to a later phase.

### 4.2 `SubColliderDef` Parameters (Compound Colliders)

A `compound` collision attaches **multiple colliders to one rigid body** (not separate bodies). Each child supports primitives plus inline `convex`/`trimesh`; nested compounds are rejected.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `shape` | `str` | `"box"` | Primitive, `"convex"`, or `"trimesh"` (not `"compound"`). |
| `offset` | `[x, y, z]` | `[0.0, 0.0, 0.0]` | Local translation relative to the body. |
| `rotation` | `[x, y, z, w]` | `[0.0, 0.0, 0.0, 1.0]` | Local quaternion relative to the body. |
| `dimensions` | `float[]` | `[0.5, 0.5, 0.5]` | Collider half-extents / radius parameters. |
| `friction` | `float` | `0.8` | Sub-collider friction. |
| `restitution` | `float` | `0.0` | Sub-collider restitution. |
| `source` / `vertices` / `indices` | — | — | Inline geometry for `convex`/`trimesh` children. |

### 4.3 High-Level `PhysicsDef` Alternative

Instead of low-level `collision`, entities can declare a semantic `"physics"` block:
- `role`: `"static"`, `"kinematic"`, `"dynamic"`, `"sensor"`, or `"none"`
- `material`: `"concrete"`, `"stone"`, `"wood"`, `"metal"`, `"rubber"`, `"ice"`, `"cardboard"`, or `"default"`
- Optional overrides: `mass`, `friction`, `restitution`, `density`, `linear_damping`, `angular_damping`, `shape`, `dimensions`

---

## 5. JSON Map Examples

### Example A: Walkable Ramp & Stairs
Omitting `collision` automatically generates a smooth sloped collider matching `scale`:

```json
{
  "id": "terrace_ramp",
  "transform": {
    "position": [0.0, 1.5, 8.0],
    "rotation": [0.0, 0.0, 0.0, 1.0],
    "scale": [4.0, 3.0, 8.0]
  },
  "visual": {
    "shape": "ramp",
    "material": "concrete",
    "color": [0.55, 0.58, 0.62],
    "roughness": 0.7
  }
}
```

### Example B: Walk-Through Archway
Using `"shape": "arch"` auto-derives a 3-box hollow compound collider, or you can specify `compound` explicitly for custom meshes:

```json
{
  "id": "courtyard_arch",
  "transform": {
    "position": [12.0, 3.0, 0.0],
    "rotation": [0.0, 0.7071, 0.0, 0.7071],
    "scale": [6.0, 6.0, 1.2]
  },
  "visual": {
    "shape": "arch",
    "color": [0.72, 0.68, 0.60],
    "roughness": 0.8
  }
}
```

### Example C: Custom `.obj` / `.pm_mesh` Asset with Explicit Compound Collision

```json
{
  "id": "industrial_gate",
  "transform": {
    "position": [0.0, 0.0, -15.0],
    "rotation": [0.0, 0.0, 0.0, 1.0],
    "scale": [1.0, 1.0, 1.0]
  },
  "visual": {
    "shape": "cube",
    "mesh_path": "assets/models/industrial_gate.obj",
    "color": [0.8, 0.8, 0.85],
    "metallic": 0.6,
    "roughness": 0.35
  },
  "collision": {
    "enabled": true,
    "body_type": "fixed",
    "shape": "box",
    "dimensions": [3.0, 2.5, 0.5],
    "compound": [
      { "shape": "box", "offset": [-2.2, 2.5, 0.0], "dimensions": [0.8, 2.5, 0.5] },
      { "shape": "box", "offset": [2.2, 2.5, 0.0], "dimensions": [0.8, 2.5, 0.5] },
      { "shape": "box", "offset": [0.0, 4.5, 0.0], "dimensions": [3.0, 0.5, 0.5] }
    ]
  }
}
```

### Example D: Script-Driven Moving Platform
Use `"body_type": "fixed"` with `MovingPlatformScript` so `CharacterMotor` can walk and sprint at full speed on top of the platform without KCC obstacle sticking:

```json
{
  "id": "shuttle_platform",
  "transform": {
    "position": [-6.0, 7.5, 0.0],
    "scale": [4.0, 0.4, 4.0]
  },
  "visual": {
    "shape": "cube",
    "color": [0.92, 0.72, 0.22],
    "metallic": 0.85,
    "roughness": 0.25
  },
  "collision": {
    "enabled": true,
    "body_type": "fixed",
    "shape": "box",
    "dimensions": [2.0, 0.2, 2.0],
    "friction": 0.95
  },
  "scripts": [
    {
      "script_type": "MovingPlatformScript",
      "params": { "axis": [1.0, 0.0, 0.0], "distance": 12.0, "speed": 1.2 }
    }
  ]
}
```

---

## 6. Programmatic Python Usage

```python
from engine.world.mapping.schema import EntityDef, SectorDef, TransformDef, VisualDef
from engine.world.mapping.sector import SectorInstance

sector_def = SectorDef(
    name="demo_sector",
    entities=[
        EntityDef(
            id="main_stairs",
            transform=TransformDef(position=(0.0, 1.5, 0.0), scale=(3.0, 3.0, 6.0)),
            visual=VisualDef(shape="stairs", color=(0.6, 0.6, 0.65)),
        ),
        EntityDef(
            id="custom_statue",
            transform=TransformDef(position=(6.0, 0.0, -4.0), scale=(1.5, 1.5, 1.5)),
            visual=VisualDef(mesh_path="assets/models/statue.pm_mesh", metallic=0.8),
        ),
    ],
)

sector = SectorInstance(sector_def=sector_def)
sector.activate(app)
```
