# Graphics & World

## Display / window configuration

`Graphics` owns an OpenGL 4.3 baseline context and a window presenter. In
non-headless mode, `app.start_graphics()` creates the window/GL context/presenter
if one does not already exist (reusing the input window if started first).

```python
gfx = app.start_graphics(width=1280, height=720)
gfx.set_resolution(1920, 1080)                  # window / drawable size
gfx.set_render_scale(0.75)                      # fractional render scale
gfx.set_main_resolution(1920, 1080, 0.75)       # fixed internal resolution × scale
gfx.set_window_mode(engine.WindowMode(fullscreen=True, exclusive=True))
gfx.set_vsync("adaptive")                       # "off" | "on" | "adaptive"
gfx.set_fps_limit(144)
gfx.set_refresh_rate(144)                       # preferred refresh (where supported)
gfx.set_output_refresh_rate(144)
gfx.set_display_index(1)
```

Display metrics are available via `gfx.display_width/height`,
`gfx.framebuffer_width/height`, `gfx.render_width/height`,
`gfx.display_config`, `gfx.display_metrics`.

Core types: `DisplayConfig`, `DisplayMetrics`, `DisplayCapabilities`,
`ScalingMode`, `WindowMode`, `resolve_render_size()`, `compute_render_size()`,
`compute_letterbox_viewport()`, `FramePacer`.

## Deferred renderer

The Core renderer package is `engine.graphics.renderer`:

```python
from engine.graphics.renderer import (
    FirstPartyRenderer, RendererSettings, RendererMaterial, RenderLight,
)
```

It provides the deferred G-buffer/lighting pipeline, shadows, SSRT transparency
and refraction, volumetrics, GPU particles, Hi-Z surface data and the 2D
overlay/UI renderer (`UIRect`, `UIText`, `OverlayRenderer`, `PresentationPipeline`).
Add renderer features via `RenderFeature` / `RenderFeatureRegistry` and the
`RenderGraph`.

See the Developer Guide for a minimal render-frame example and
`tests/renderer/` and `tests/graphics/` for contract usage.

## ECS hierarchy

`engine.World` (ECS) supports parent/child transforms:

```python
ecs.set_parent(child, parent)     # raises on cycles / dead entities
ecs.get_parent(child)
ecs.children_of(parent)
ecs.world_matrix(child)           # parent chain applied
ecs.world_position(child)
ecs.set_parent(child, None)       # detach
```

## Scenes, prefabs, spawn points

```python
from engine import (
    Scene, SceneNode, Prefab, SpawnPoint,
    serialize_scene, deserialize_scene, serialize_prefab, deserialize_prefab,
    instantiate_scene,
)

scene = Scene(
    name="level",
    nodes=[
        SceneNode(
            name="root",
            position=(1, 2, 3),
            children=[SceneNode(name="child", position=(0, 1, 0))],
        )
    ],
    spawn_points={"start": SpawnPoint("start", position=(1, 2, 3))},
)

raw = serialize_scene(scene)              # JSON bytes
loaded = deserialize_scene(raw)
roots = instantiate_scene(loaded, app.ecs)  # creates entities + hierarchy
```

`Prefab` is a reusable node list with the same serialization support. The
`scene` resource type loads scene JSON through the ResourceManager.

## Spatial index

```python
index = engine.SpatialIndex(cell_size=8.0)
index.insert("crate-1", (0, 0, 0, 1, 1, 1))   # min_x,min_y,min_z,max_x,max_y,max_z
index.query_aabb((0, 0, 0), (10, 10, 10))     # ids
index.query_point((0.5, 0.5, 0.5))
index.query_radius((5, 0, 0), radius=4.0)
index.update("crate-1", new_aabb)
index.remove("crate-1")
```

## World and streaming

`World` (GameWorld) owns the ECS reference and physics body/collider ownership.
`Application` creates one bound to the authoritative ECS.

```python
world = app.start_world()                # activate
entity = world.create_entity()
world.create_body_for_entity(entity, body_desc, collider_desc)
world.destroy_entity(entity)             # also destroys world-owned physics
world.shutdown()
```

Streaming is a Core contract; policy (linear levels, open-world sectors) is
Module/Project-side:

```python
from engine import (
    ChunkSource, ChunkStatus, StaticChunkSource,
    WorldStreamer, SingleWorldStreamer,
)

class MyChunkSource(ChunkSource):
    def load_chunk(self, key):
        return load_data(key)             # runs on an IO worker

    def unload_chunk(self, key, data):
        release_data(data)                # main thread

streamer = WorldStreamer(
    world,
    MyChunkSource(),
    app.tasks,
    on_chunk_loaded=lambda key, data: activate_chunk(world, key, data),
    on_chunk_unloaded=lambda key: ...,
)
streamer.request_chunk("sector_0")
streamer.unload_chunk("sector_0")
streamer.shutdown()

# Single-world default:
single = SingleWorldStreamer(world, StaticChunkSource({}), app.tasks)
```

`ChunkStatus`: `UNLOADED`, `LOADING`, `LOADED`, `FAILED`, `CANCELLED`.
`WorldStreamer.active_chunks` lists loaded chunk keys.
