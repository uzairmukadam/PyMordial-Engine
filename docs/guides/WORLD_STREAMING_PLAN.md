# Large World / City-Scale Rendering Plan

Plan for GTA-like open worlds and large map games on PyMordial. The map module
already provides grid + irregular streaming, neighbor rings with 2D/3D support,
spatial-hash streaming for arbitrary volumes, layers, biomes, triggers, stable
world IDs and persistence. The remaining work is mostly Core/renderer scale.

## 1. GPU instancing (Core renderer) — first step, implemented

`Renderer.register_instance_batch(mesh, material, transforms, cast_shadow=...)`,
`update_instance_batch(id, transforms)`, `unregister_instance_batch(id)`,
`clear_instance_batches()`.

- One instanced draw renders all instances into the G-buffer with
  per-instance model matrices (`instance_row0..3`).
- Instanced shadow casting goes through the same shadow cascades.
- Intended for foliage, rocks, props, windows and repeated city elements.
- Next extensions: per-instance culling, LOD selection per instance, GPU
  indirect draws and instance color/tint attributes.

## 2. Foliage module (`pymordial-foliage`, later)

- A separate module, not part of the map module.
- Uses `register_map_components` to bind components like `foliage:patch` /
  `foliage:scatter` on map nodes/prefabs; detach frees instances on cell
  unload.
- Generates deterministic scatter from cell bounds, biome masks and seeds.
- Renders via Core instance batches; supports wind animation, density by
  biome/layer and quality scaling from the global quality profile.
- Grass/foliage LODs and fade distances keyed on the quality profile.

## 3. LOD / HLOD for city-scale maps

- **Per-prefab LODs**: prefab variants with LOD meshes (near/mid/far/impostor)
  selected by camera distance; far LODs are always streamed in larger cells.
- **Tiered streaming**: coarse "supercells" (e.g. 128–256 m) for distant skyline
  with low-detail meshes/impostors, fine cells (32 m) for gameplay layer.
  `GridNeighborhoodPolicy` can be instantiated per layer or a second streamer
  used for the far tier, with its own layer mode and budgets.
- **HLOD**: per-supercell merged proxy mesh generated offline (or at load) for
  far districts; shown when all child cells are beyond their LOD distance.
- **Impostors**: billboard/card impostors for very distant buildings.

## 4. Streaming & culling at city scale

- Layer modes (`streamed` / `always` / `trigger_only`) already cover districts
  and mission areas; pinned chunks cover cutscenes and load doors.
- Tune ring sizes, max active cells and concurrency per quality profile.
- Core already provides frustum culling, Hi-Z and visibility; add occlusion
  culling (software/Hi-Z based) and distance-based cell culling in the
  renderer.
- Use update time budgets + load cancellation (already in map streamer) for
  smooth streaming while driving/flying.

## 5. Quality profiles everywhere

- Global game-owned quality profile controls: render scale, shadow cascades,
  cloud/fog steps and distances, cloud shadows, foliage density, LOD bias,
  streaming radii and active-cell budgets.
- Biome/content payloads never include quality keys
  (`AtmosphereModule.set_content_parameters` vs `set_quality_profile`).
- Persist the profile with settings and re-apply after content changes.

## 6. Order of work

1. GPU instancing in Core (done in this step).
2. View-frustum/distance culling for instance batches and LOD fields.
3. LOD/HLOD data in prefabs and cells; far-tier streaming layer.
4. Foliage module on instancing + LOD + biomes.
5. Occlusion culling and indirect/GPU culling for dense city props.
6. Tooling: validation CLI/F3 inspector, compiled map format.
