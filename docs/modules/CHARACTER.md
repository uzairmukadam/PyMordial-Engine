# Character Motor and Player Controller

Purpose: provide reusable physics-backed character intent and movement.

Public API:

- `CharacterMotor`
- `CharacterConfig`
- `CharacterState`
- `MovementIntent`
- `PlayerControllerModule`

The Motor consumes planar movement intent, jump requests and external impulses.
It accelerates/decelerates toward desired planar velocity, caps maximum speed,
detects ground with a Core Physics raycast, applies jump impulses, preserves
vertical gravity, and writes facing into the ECS transform.

The Motor uses `engine.Physics`, `engine.GameWorld`, ECS transforms and opaque
physics handles only. It has no provider or input dependency. `PlayerControllerModule`
reads semantic move/camera-like action values and produces Motor commands.

Lifecycle: the Motor is advanced in fixed update. Player intent is converted
by `PlayerControllerModule.on_fixed_update`. ECS-to-Physics and Physics-to-ECS
synchronization remains owned by the Core fixed loop.
