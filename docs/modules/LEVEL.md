# Level

Package: `pymordial-module-level` → import `pymordial_level`.

Bounded level lifecycle, spawn points and simple primitive/trimesh geometry
helpers layered over Core World/ECS/Physics.

## Public API

- `Level` — owned entity/resource lifecycle, spawn points, geometry helpers
- `LevelManager` — Core module; registers levels and performs staged transitions
- `SpawnPoint` / `LevelShape` / `LevelState`

## Example

```python
from pymordial_level import Level, LevelManager, SpawnPoint

level = Level("demo")
level.add_spawn_point(SpawnPoint("start", position=(0, 1, 6)))
manager = LevelManager()
manager.register(level)
app.add_module_instance(manager)
level.activate(app)

# Primitive box: visual scale = half extents; physics collider matches.
level.add_box(app, (0, -0.5, 0), (10, 0.5, 10), name="ground")
# Dynamic box (transform updated by physics)
target = level.add_box(
    app, (0, 3, 0), (0.4, 0.4, 0.4),
    body_type=engine.BodyType.DYNAMIC, name="target",
)
# Triangle-mesh collider (vertices/indices attached to one entity)
level.add_trimesh(app, vertices, indices, position=(0, 1, -3), name="ramp")
```

`Level.shapes` exposes created shapes for visual registration (e.g. a project
registers them with the Core renderer). Deactivating destroys owned entities and
releases tracked resource handles.

## Staged transitions

```python
def prepare():
    # background IO work; returns data passed to activate
    ...

manager.transition_to(app, level, prepare=prepare, on_ready=lambda lv, data: ...)
```

`deactivate` runs immediately, `prepare` runs on the IO task pool, and
`activate`/`on_ready` run on the main thread after completion.
