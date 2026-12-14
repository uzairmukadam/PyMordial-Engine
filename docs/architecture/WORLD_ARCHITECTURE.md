# World Core Architecture (NC-4B)

NC-4B adds a minimal World abstraction to the PyMordial Core.

## Responsibility split

World owns an NC-2 ECS world and coordinates its runtime lifecycle. It is the
minimum world abstraction: entity/transform ownership, physics body/collider
association, deterministic update participation, and safe cleanup.

World is NOT a level/map streaming system. It does not duplicate ECS
functionality; the NC-2 ECS remains the entity universe. World adds lifecycle,
ownership, and cleanup semantics that modules and games build upon.

## Directory structure (NC-4B)

```
engine/
    world/
        __init__.py   # Public surface
        world.py      # World: high-level service
tests/
    world/
```

## Layer boundaries

World sits between the Application and the NC-2 ECS / NC-4A Physics:

```
Application
    ->
World (owns ECS world + physics body/collider ownership)
    ->
ECS world (NC-2) + Physics (NC-4A)
```

World does not import Graphics, Audio, or Input. It owns only ECS and physics
resources associated with its entities.

## World contract

- `activate()` / `deactivate()` — lifecycle; no new entities after deactivation.
- `create_entity()` / `destroy_entity()` — entity lifecycle; destroying an
  entity also destroys its world-owned physics body/collider.
- `is_alive(entity)` / `active_count` — entity queries.
- `ecs` — access to the owned NC-2 ECS world.
- `bind_physics(physics)` — associate with a physics service.
- `create_body_for_entity(entity, description, collider)` — create a
  physics body/collider owned by this world for an entity.
- `body_for_entity(entity)` — return the world-owned body, if any.
- `update(dt)` — deterministic per-frame update (no-op when inactive).
- `shutdown()` — destroy all world-owned resources and deactivate.

## Ownership model

World owns:
- The NC-2 ECS world (entities, components, transforms).
- Physics bodies/colliders created via `create_body_for_entity`.

World does NOT own:
- The Physics service itself (Application owns it).
- Graphics, Audio, or Input resources.

## ECS relationship

World wraps an NC-2 `World` (ECS). It does not duplicate ECS functionality.
Entity creation, component storage, and transform storage all delegate to the
owned ECS world. World adds lifecycle, physics body/collider ownership, and
cleanup semantics.

## Runtime lifecycle

World is activated explicitly via `start_world()` on Application (or
`world.activate()` directly). It participates in the engine frame through
`update(dt)`, called by the EngineLoop after the physics step.

World is shut down via `world.shutdown()` or `Application.shutdown()`, which
destroys all world-owned physics bodies/colliders and clears the ECS.

## Future streaming integration

World establishes the ownership boundary that future async loading/unloading
systems (map streaming, sector loading) can integrate with: a future system
would create/destroy World instances or entities within a World as assets load
and unload, without redesigning World.

## What NC-4B World does not implement

Map sectors, terrain streaming, open-world streaming, portals, mission systems,
save games, serialization frameworks, procedural generation, chunks, LOD
systems, game-specific scene management, level editors.

## Backend object isolation

World exposes only PyMordial concepts (Entity, BodyHandle, ColliderHandle).
No backend objects leak.
