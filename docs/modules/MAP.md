# Map

Package: `pymordial-module-map` → import `pymordial_map`.

Data-driven, chunked map streaming built on Core's `WorldStreamer`, async task
system, ECS/world ownership and `Scene`/`SceneNode` JSON format.

> **Status: Phase 3 + schema v2 (in progress)** — versioned map schema,
> validation, grid or irregular cells, prefab library v2 (inheritance, nested
> prefabs, overrides, repeat/grid placement), module-contributed component
> binders, async chunk load/unload, ECS activation and ownership, streaming
> policies, anchors/hysteresis, budgets and triggers.
>
> Schema v2 overview:
>
> - `schema_version: 2` manifests, validated with `validate_map_dict` /
>   `MapValidationError`.
> - `MapGrid` (`cell_size`, `origin`) and `ChunkDefinition.grid_cell(...)` for
>   open-world partition cells addressed by `(x, z)` coords; explicit `bounds`
>   cells continue to work for linear games and irregular interiors.
> - `cells` list in JSON (`chunks` accepted while migrating), optional `layer`,
>   `metadata`, `coords`, `depends_on`.
> - `prefabs` in the manifest can point to a prefab library file loaded with
>   `load_prefab_library`.
> - Module components: a module may implement
>   `register_map_components(registry)` to register binders for its own
>   component keys (e.g. `"water:surface"`), or games can call
>   `map_module.register_component(name, handler, detach=...)`. Map nodes/prefabs
>   carrying that key invoke the binder on the main thread when the cell
>   activates and the optional `detach` hook when it unloads (release renderer,
>   physics or audio resources there). Streamed entities are detached and
>   unregistered from the renderer cleanly on chunk unload.

## Public API

- `ChunkDefinition` — chunk id, 6-float bounds, inline nodes or scene `source`
  file, dependencies, tags, priority
- `MapDefinition` — map id, chunks, metadata; `load_chunk_scene(chunk_id)`
- `load_map_definition(path)`, `serialize_map_definition`, `deserialize_map_definition`
- `MapComponentRegistry` — maps node `components` keys to main-thread binder
  callbacks `(app, entity, value, node)`
- **Stable world IDs & persistence** — every streamed entity gets a stable id
  `cell_id:node/path` (`streamer.entity_id(entity)`, `entity_for_id(id)`),
  surviving unload/reload. `entity_state(entity)` returns a persistent delta
  dict; `set_entity_state(entity, key, value)` writes it.
  `streamer.save_state()` / `load_state(data)` serialize chunk state, entity
  state, map state, trigger one-shot flags and layer toggles;
  `MapModule.save_state()` / `load_state(data)` aggregate all streamers.
- `MapStreamer` — async streaming runtime (wraps Core `WorldStreamer`),
  applies a `StreamingPolicy` in `update(dt)`, persists per-chunk delta state

  - `chunk_state(chunk_id)` — persistent dict restored to `MapChunk.state` on
    reload (doors, pickups, puzzles)
  - `clear_state(chunk_id=None)`
  - `preload(chunk_ids)`, `wait_for_pending()`
  - `debug_snapshot()` / `MapModule.debug_snapshot()` for debug UI
- `MapModule` (`pymordial.map`) — manages streamers and exposes manual
  `load_chunk` / `unload_chunk`
- **Data layers** — manifest `layers` map (`mode`: `streamed`, `always`,
  `trigger_only`, `disabled`). Cells reference a layer. `always` loads without
  a policy and is protected from policy unload; `trigger_only` is skipped by
  streaming policies (triggers/manual load still work); `set_layer_enabled(name,
  bool)` toggles a layer and unloads its loaded cells when disabled.
- **Streaming runtime depth** — `pin_chunk`/`pin_chunks`/`unpin_chunk` keep
  cells loaded regardless of policies; `cancel_load(chunk_id)` discards an
  in-flight load; `update_budget_ms` time-slices per-frame policy work;
  `streaming_diagnostics()` reports loads started/completed/cancelled, update
  timings and peaks.
- **Biomes** — manifest `biomes` map of named parameter bags + `default_biome`;
  cells reference a biome, trigger volumes may override it while occupied.
  `streamer.active_biome`, `biome_at(position)`, `biome_parameters()`, and a
  `biome_changed` event let games drive environment systems (for example
  `AtmosphereModule.set_parameters(biome_parameters)`).
- `MapAnchor` — world position source (`static`, `from_entity`, callable) with
  optional `weight` for multi-source priority (higher weight prefers cells near
  that anchor)
- `StreamingPolicy` / `StreamingDecision` — policy contract
- `ManualPolicy` — no automatic streaming (default)
- `RadiusPolicy` — load/unload radii with hysteresis, `max_active` budget
  (distance-based; best for small irregular maps)
- `SpatialRadiusPolicy` — radius streaming accelerated by `ChunkSpatialIndex`
  (spatial hash): gathers candidates from nearby hash buckets instead of
  scanning every cell; handles arbitrary 3D bounds (outer space, volumes)
- `MapGrid` supports 2D `[x, z]` or 3D `[x, y, z]` `cell_size`; 3D grids emit
  `x_y_z` cell ids and full 3D bounds for space-style streaming
- `GridNeighborhoodPolicy` — grid-native streaming: resolves anchor cell in
  O(1) via `MapGrid.cell_coords`, enumerates a fixed ring of integer cell
  offsets (square/diamond/circle) with hysteresis and `max_active`, no
  per-chunk distance math per frame (cached rings until anchor changes cell).
  `dimensions="auto"` uses 3D rings only for 3D `MapGrid`s (no extra cost on
  2D maps); `"2d"` forces a 2D ring (same y layer on 3D grids) and `"3d"`
  requests 3D rings when the grid is 3D.
- `LinearPolicy` — ordered chunk window (`behind`/`ahead`) following an anchor
  or a manual current index
- `MapTrigger` — box or sphere volume that loads/unloads chunks, sets map
  state and dispatches named events when anchors enter/exit. Supports
  condition gating, one-shot, cooldown, enter/exit/stay callbacks. Triggers
  can be authored in the manifest (`triggers` section) and are auto-registered
  by the streamer. Subscribe with `streamer.add_event_listener(event, fn)`
  for game events (cutscenes, dialogs, gates); state helpers:
  `streamer.set_state(...)`, `streamer.get_state(...)`.
- `MapKit` — reusable prefab library; chunk nodes can reference `prefab`
  instances with optional transforms and `repeat`, expanded on the worker
  thread before ECS activation
- `chunk_state(chunk_id)` / `clear_state()` — persisted delta state restored
  across unload/reload
- `debug_snapshot()` — chunk/trigger status snapshot for diagnostics
- `depends_on` chunk dependencies — loaded before dependents and unloaded with
  them; `register_debug_options` adds F3 map status rows

## Manifest format

`manifest.json`:

```json
{
  "map_id": "palace",
  "metadata": {"region": "desert"},
  "chunks": [
    {
      "id": "gate",
      "bounds": [0, 0, 0, 16, 8, 16],
      "source": "chunks/gate.json",
      "depends_on": [],
      "tags": ["interior"],
      "priority": 1
    },
    {
      "id": "courtyard",
      "bounds": [0, 0, 16, 16, 8, 32],
      "nodes": [
        {"name": "floor", "position": [8, 0, 24], "scale": [8, 1, 8]}
      ]
    }
  ]
}
```

Chunk `source` files use Core Scene JSON (`engine.serialize_scene` /
`deserialize_scene`). `nodes` can be used for small inline chunks.

## Example

```python
from pymordial_map import MapComponentRegistry, MapModule

map_module = MapModule()
app.add_module_instance(map_module)

definition = MapModule.load_definition("maps/palace/manifest.json")

binders = MapComponentRegistry()
binders.register("box_collider", my_box_binder)
binders.register("render_mesh", my_render_binder)

streamer = map_module.create_streamer(
    app,
    definition,
    component_binder=binders,
    on_chunk_loaded=lambda chunk: print("loaded", chunk.chunk_id),
    on_chunk_unloaded=lambda chunk_id: print("unloaded", chunk_id),
)

# Async request (activate happens on main-thread finalization):
handle = streamer.request_chunk("courtyard")

# Manual synchronous helper (blocks until loaded + finalizes):
chunk = streamer.load_chunk("gate")

# Unload destroys every entity owned by the chunk:
streamer.unload_chunk("gate")
```

### Phase 2: automatic streaming policies

```python
from pymordial_map import MapAnchor, RadiusPolicy, LinearPolicy

# Radius policy around the player with hysteresis and a budget:
anchor = MapAnchor.from_entity(app, player_entity)
radius_policy = RadiusPolicy(
    anchors=[anchor],
    load_radius=40.0,
    unload_radius=60.0,
    max_active=6,
)
streamer = map_module.create_streamer(
    app, definition, policy=radius_policy, max_concurrent_loads=2
)

# In the frame loop the MapModule calls streamer.update(dt), which:
#  - unloads chunks beyond unload_radius (loaded chunks inside load_radius
#    but before unload_radius stay loaded),
#  - requests the nearest chunks within load_radius up to budgets.

# Linear corridor policy: load the current chunk + neighbours and unload
# behind. The anchor determines the current chunk from chunk bounds.
linear_policy = LinearPolicy(
    order=("gate", "courtyard", "hall"),
    anchor=anchor,
    behind=1,
    ahead=1,
)
streamer.set_policy(linear_policy)
```

`streamer.update(dt)` prunes finished/failed load states, asks the policy for
`StreamingDecision(load, unload)`, applies unloads, then issues loads up to
`max_concurrent_loads`. Use `streamer.wait_for_pending()` in tests/manual
tools to wait for pending loads and run main-thread finalization.

### Phase 3: triggers and conditions

```python
from pymordial_map import MapTrigger

trigger = MapTrigger(
    "palace_gate",
    bounds=(-2, 0, -24, 2, 4, -22),
    load_chunks=("palace_hall",),
    unload_chunks=("courtyard_extra",),      # optional: on enter
    unload_on_exit=("palace_hall",),
    condition=lambda: quest_state["gate_unlocked"],
    once=False,
    on_enter=lambda streamer, trigger: print("entered", trigger.trigger_id),
    on_exit=lambda streamer, trigger: print("left", trigger.trigger_id),
)
streamer.add_trigger(trigger, anchor)       # anchor optional -> policy anchors
```

- `condition` is evaluated while inside the volume until it becomes true
  (condition-gated firing); failing conditions simply wait.
- `once=True` prevents re-firing on re-entry; `trigger_inside(id)` queries
  current occupancy.
- Triggers use anchors explicitly or fall back to the current policy's
  anchors (`RadiusPolicy.anchors`, `LinearPolicy.anchor`).

## Behaviour

- `request_chunk` validates the chunk exists and delegates to Core
  `WorldStreamer` → `TaskSystem` (`io` pool). Scene loading/parsing runs on a
  worker; entity creation runs on the main thread during task finalization.
- Every node becomes an ECS entity with a transform and parent hierarchy.
  `component_binder` runs on the main thread for each node and may attach
  physics bodies, renderer registrations or gameplay components.
- Unload destroys all chunk-owned entities via `World.destroy_entity` (which
  also cleans physics bindings) and invokes `on_chunk_unloaded`.
- `MapStreamer.shutdown` / `MapModule.on_detach` unload all chunks.
- MapStreamer currently exposes status (`status_of`), `active_chunks`,
  `is_loaded` and `chunk(chunk_id)`.

The `core-demo` project builds its palace geometry as 16x16 inline map chunks
streamed with a `RadiusPolicy`. It also contains a modular-kit **medieval
quarter** demo (`python -m core_demo.city_demo`): a flat cobblestone plane with
kit prefabs for medieval building parts/buildings (timber houses, tavern,
guard tower), street decorations (torches, well, market stall, barrels), sign
boards and medieval road blocks, placed via prefab references/repeats and
streamed across four chunks. A larger **small town** demo
(`python -m core_demo.town_demo`) uses the same medieval kit but expands and
loads the whole map once (no streaming). The F3 debug menu shows active maps,
loaded and loading chunks when using the MapModule streamer.

## Modular kits example

```python
from pymordial_map import MapKit, MapDefinition, ChunkDefinition

kit = MapKit("city_kit")
kit.add_prefab("lamp_post", [ ...SceneNodes... ])

definition = MapDefinition(
    "city_block",
    chunks={
        "nw": ChunkDefinition(
            "nw",
            bounds=(-24, -1, -24, 0, 12, 0),
            nodes=(
                {"prefab": "ground_tile", "position": [-12, 0, -12]},
                {"prefab": "lamp_post", "position": [-9, 0, -4]},
                {
                    "prefab": "road_stripe",
                    "position": [-20, 0, 0],
                    "repeat": {"count": 4, "step": [4, 0, 0]},
                },
            ),
        ),
    },
    kit=kit,
)
```
