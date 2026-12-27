# Game Project Guide

A game project uses Core (and optional Modules); Core never depends on a
project. The target repository layout for projects is:

```text
projects/
  my-game/
    pyproject.toml
    my_game/
      __init__.py
      main.py
      config.py
      systems/
      gameplay_module.py
```

`pyproject.toml` depends on `pymordial-core` (and any used modules). Never
import backend libraries (`moderngl`, `rapier3d`, `pygame`) directly from game
code — use `engine` services and types.

## Minimal bootstrap

```python
# my_game/main.py
import engine

def run():
    app = engine.Application(engine.AppConfig(name="my-game"))

    app.start_input()
    gfx = app.start_graphics(width=1280, height=720)
    app.start_physics()
    app.start_audio()

    # Activate the shared authoritative world before creating entities.
    world = app.start_world()

    app.add_module_instance(MyGameplayModule(), "mygame.gameplay")

    app.start()          # shared services + modules
    try:
        app.run()        # runs the frame loop and shuts down deterministically
    finally:
        app.shutdown()

if __name__ == "__main__":
    run()
```

For custom loops (fixed-step animation, loading screens, debug UI), drive
`app.start(); app.step(frame_time=...); app.shutdown()` yourself and use
`app.loop.on_render` for drawing.

## Ordering conventions

1. Create Application.
2. Start input (creates or reuses the window) and graphics (creates the GL
   context/presenter if not headless).
3. Start physics/audio as needed and `start_world()`.
4. Register modules before `app.start()`.
5. Use `app.loop.on_render` for rendering, `on_frame_end` for end-of-frame work.

`app.start_world()` activates the `GameWorld` that shares `app.ecs`; entities
created via `world.create_entity()` live in the authoritative ECS and can carry
physics bodies via `world.create_body_for_entity(entity, body_desc, collider_desc)`.

## Recommended structure

- `config.py` — game constants and `AppConfig` values (build CVars via
  `app.config_registry.register(engine.CVar(...))`).
- `gameplay_module.py` — reusable gameplay policy implementing `engine.Module`
  (see [Module Authoring](MODULE_AUTHORING.md)).
- `world/` — scenes/prefabs (JSON via `engine.Scene` /
  `engine.serialize_scene`) and streaming sources (see [Graphics & World](GRAPHICS_AND_WORLD.md)).
- `systems/` — pure logic helpers operating on `app.ecs`, `app.physics`, etc.
- `resources/` or `assets/` — mounted at runtime with
  `app.resources.mount_directory("assets", path)`.

## Typical frame

Core's loop already sequences input polling, ECS↔physics synchronization,
module fixed/variable updates, physics stepping, task finalization, events,
world/audio updates and your `on_render` hook. A typical game only needs:

- module (`on_fixed_update` for authority, `on_update` for presentation)
- render hook (`renderer.render_frame(view)`)
- input queries
- audio updates (loop handles `audio.update`)

## Cleanup and ownership

- `app.shutdown()` stops the loop, shuts down graphics, world/physics, input,
  audio, resources, tasks, detaches modules, clears ECS and shared services.
- Destroy world-owned physics resources by destroying entities or shutting down
  the world; never keep stale handles after destruction (handles fail safely).

## Testing game code

- Test logic with an `Application(AppConfig(headless=True))`.
- Inject fakes with `app.start_graphics(device=...)`,
  `app.start_physics(device=...)`, etc.
- Use `app.step(frame_time=1/60)` for deterministic stepping.
- Use the reference physics backend when deterministic, dependency-free
  simulation helps (`engine.Physics(use_rapier=False)`).
