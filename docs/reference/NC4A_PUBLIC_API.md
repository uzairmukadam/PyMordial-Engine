# NC-4A Public API Reference

PyMordial Physics Core public surface. All types are importable from `engine`
(top-level) or `engine.physics`.

## Version

`ENGINE_API_VERSION = "1.0.0-nc4a"` (physics additions on top of NC-3)

## Physics service

### `Physics`

High-level physics service. Owns a `PhysicsDevice` and provides the public
physics API. The Rapier backend is the default production backend; the
pure-Python backend is available via `Physics(use_rapier=False)` for
testing/reference and is never selected silently when Rapier is available.

```python
Physics(use_rapier=True)
```

Properties:
- `device` -> `PhysicsDevice`
- `capabilities` -> `PhysicsCapabilities`

Methods:
- `start()` / `shutdown()`
- `set_gravity(x, y, z)` / `get_gravity() -> (x, y, z)`
- `step(dt)` — advance one fixed timestep

### Bodies

- `create_body(description: BodyDescription) -> BodyHandle`
- `destroy_body(handle: BodyHandle)`
- `set_body_transform(handle, position, rotation)`
- `get_body_transform(handle) -> ((x,y,z), (x,y,z,w)) or None`
- `set_body_linear_velocity(handle, velocity)`
- `get_body_linear_velocity(handle) -> (x, y, z) or None`
- `set_body_angular_velocity(handle, velocity)`
- `get_body_angular_velocity(handle) -> (x, y, z) or None`
- `apply_force(handle, force)`
- `apply_torque(handle, torque)`
- `apply_impulse(handle, impulse)`
- `apply_torque_impulse(handle, torque_impulse)`
- `set_body_damping(handle, linear, angular)`
- `set_body_gravity_scale(handle, scale)`
- `wake_body(handle)`
- `is_body_valid(handle) -> bool`

### Colliders

- `create_collider(body: BodyHandle, description: ColliderDescription) -> ColliderHandle`
- `destroy_collider(handle: ColliderHandle)`
- `set_collider_filter(handle, filter: CollisionFilter)`
- `set_collider_sensor(handle, is_sensor: bool)`
- `is_collider_valid(handle) -> bool`

### Queries

- `raycast(origin, direction, max_distance=1000.0, filter=None) -> RayHit or None`
- `overlap_point(point, filter=None) -> list[OverlapResult]`
- `overlap_shape(description, position, rotation, filter=None) -> list[OverlapResult]`

### Events

- `poll_collision_events() -> list[CollisionEvent]`
- `poll_sensor_events() -> list[SensorEvent]`

## PhysicsDevice contract

Internal surface between high-level Physics and the backend. Implemented by
`PurePhysicsBackend` (reference); Rapier backend later.

Methods: `capabilities`, `set_gravity`, `get_gravity`, `step`, `shutdown`,
`create_body`, `destroy_body`, `set_body_transform`, `get_body_transform`,
`set_body_linear_velocity`, `get_body_linear_velocity`,
`set_body_angular_velocity`, `get_body_angular_velocity`, `apply_force`,
`apply_torque`, `apply_impulse`, `apply_torque_impulse`, `set_body_damping`,
`set_body_gravity_scale`, `wake_body`, `is_body_valid`, `create_collider`,
`destroy_collider`, `set_collider_filter`, `set_collider_sensor`,
`is_collider_valid`, `raycast`, `overlap_point`, `overlap_shape`,
`poll_collision_events`, `poll_sensor_events`.

`PhysicsDeviceError` is raised for backend failures.

## Handles

Opaque, immutable, cheap to copy, generation-safe:

- `BodyHandle(index, generation)`
- `ColliderHandle(index, generation)`
- `NULL_HANDLE` (invalid sentinel)

Properties: `kind`, `index`, `generation`, `is_null`.

## Types

Enums: `BodyType` (STATIC, DYNAMIC, KINEMATIC), `ColliderShape` (BOX, SPHERE,
CAPSULE, CONVEX_HULL, TRIANGLE_MESH).

`CollisionLayer` (IntFlag): DEFAULT, LAYER_1..LAYER_7, ALL.

Dataclasses:
- `CollisionFilter(layers=DEFAULT, mask=ALL)`
- `BodyDescription(body_type, position, rotation, linear_velocity,
  angular_velocity, gravity_scale, linear_damping, angular_damping, can_sleep,
  is_sensor)`
- `ColliderDescription(shape, dimensions, vertices, indices, density, friction,
  restitution, is_sensor, filter, offset, offset_rotation)`
- `RayHit(collider, body, position, normal, distance)`
- `OverlapResult(collider, body)`
- `CollisionEvent(collider_a, collider_b, body_a, body_b, started)`
- `SensorEvent(sensor, sensor_body, other, other_body, started)`
- `PhysicsCapabilities(backend, ccd, continuous_detection)`

## ECS sync

`PhysicsBody(body=NULL_HANDLE, body_type=DYNAMIC, sync_enabled=True)` — ECS
component associating an entity with a physics body.

`PhysicsSync(device)`:
- `register(entity, body, body_type)`
- `unregister(entity)`
- `has(entity) -> bool`
- `body_for(entity) -> BodyHandle or None`
- `body_type_for(entity) -> BodyType or None`
- `sync_to_physics(positions, rotations, entity_indices, entity_to_slot) -> int`
- `sync_to_ecs(positions, rotations, entity_indices, entity_to_slot) -> int`
- `clear()`

## Application integration

`Application.start_physics() -> Physics` — lazy initialization.
`Application.physics` — the physics service (None until started).
`Application.physics_sync` — the PhysicsSync instance.

Physics is shut down during `Application.shutdown()` before Resources/Tasks.

## What is NOT in the public API

No Rapier objects, handles, or types. No character controllers, vehicles,
ragdolls, joints/constraints, gameplay triggers, physics GUI, GPU physics,
network physics, physical audio, animation integration.
