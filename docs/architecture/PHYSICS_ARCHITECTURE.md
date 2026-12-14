# Physics Core Architecture (NC-4A)

NC-4A adds a lean, production-quality 3D rigid-body physics foundation to the
PyMordial Core. It is the first of the NC-4 Game Core Services stages.

## Responsibility split

```
Project
   ↓
Modules
   ↓
Core (Physics)
```

- **Core Physics** owns the simulation world, rigid bodies, colliders, queries,
  and events. It knows nothing about gameplay, characters, vehicles, or input.
- **Modules** build character controllers, vehicles, ragdolls, etc. on top of
  the public Physics API.
- **Projects** call Core Physics directly and use Modules.

Core MUST NOT import optional Modules. Core MUST NEVER import Projects.

## Directory structure (NC-4A)

```
engine/
    physics/
        __init__.py          # Public surface
        physics.py           # Physics: high-level service
        device.py            # PhysicsDevice contract (internal surface)
        handles.py           # Opaque resource handles (Body, Collider)
        types.py             # Backend-neutral enums/types
        ecs_sync.py          # ECS <-> Physics batch transform synchronization
        backend/
            __init__.py
            rapier.py        # Rapier3D production backend (default)
            pure.py          # Pure-Python reference/test backend
tests/
    physics/
    benchmarks/
docs/
    architecture/PHYSICS_ARCHITECTURE.md
    guides/PHYSICS.md
    reference/NC4A_PUBLIC_API.md
```

## Layer boundaries

```
Physics (high-level API)
    ->
PhysicsDevice contract (internal surface)
    ->
RapierPhysicsBackend (default production backend)
    ->
rapier3d (Rapier 3D physics engine)
```

Only the backend may know that Rapier exists. No normal Core Physics file
exposes Rapier objects, handles, or types in its public contract.

## Backend selection

`Physics()` defaults to the Rapier backend. The pure-Python backend is
available via `Physics(use_rapier=False)` for testing/reference and is never
selected silently when Rapier is available. It is not production-capable
(O(n²) narrow-phase, bounding-sphere approximations for convex/trimesh).

## Handle contract

Physics resources are referenced through opaque handles:

- `BodyHandle`, `ColliderHandle`

Handles are immutable, cheap to copy, resource-type-safe, and carry a
generation so stale handles are rejected safely. No backend object is exposed.

Backend-owned resource tables map handle identities to actual backend objects.

## PhysicsDevice contract

The internal surface between high-level Physics and the backend expresses
physics concepts, not renamed Rapier calls:

- **Lifecycle**: capabilities, set/get gravity, step, shutdown
- **Bodies**: create/destroy, transform, linear/angular velocity, force/torque,
  impulse, damping, gravity scale, wake, validity
- **Colliders**: create/destroy, filter, sensor, validity
- **Queries**: raycast, overlap_point, overlap_shape
- **Events**: poll_collision_events, poll_sensor_events

`PhysicsDeviceError` is raised for backend failures.

## Capabilities

`PhysicsCapabilities` is read-only to consumers:

- backend name
- ccd support
- continuous detection support

## Body types

| Type | Transform authority | Synced |
|------|--------------------|--------|
| STATIC | ECS/game | ECS -> Physics (before step) |
| DYNAMIC | Physics | Physics -> ECS (after step) |
| KINEMATIC | ECS/game | ECS -> Physics (before step) |

- **STATIC**: ECS/game transform is authoritative. Never moves under
  simulation. Written to Physics before the step.
- **DYNAMIC**: Physics is authoritative after simulation. Supports forces,
  impulses, velocity, damping, gravity scale. Written to ECS after the step.
- **KINEMATIC**: ECS/game drives target motion. Physics resolves collisions
  but does not integrate the body. Written to Physics before the step.

## Colliders

Supported 3D shapes: box, sphere, capsule, convex hull, triangle mesh.

Properties: friction, restitution, density, sensor state, collision filter
(layers/mask), local offset/rotation.

Rendering geometry and collision geometry are different concepts. A render mesh
must never implicitly become the collision representation.

## Collision filtering

Generic `CollisionFilter` with `layers` (layers this collider belongs to) and
`mask` (layers it collides with). A collision occurs when
`(a.layers & b.mask) != 0 and (b.layers & a.mask) != 0`.

Core understands no game semantics (Player, Enemy, Projectile, etc.).

## Sensors and events

Sensors report intersection without contact response.

Generic lifecycle events:
- `CollisionEvent`: collision started / stopped between two colliders
- `SensorEvent`: sensor intersection started / stopped

Events are polled each fixed step and delivered through the engine's event
mechanisms. Rapier event objects are never exposed publicly.

## Spatial queries

- `raycast(origin, direction, max_distance, filter)` -> `RayHit` (collider,
  body, position, normal, distance)
- `overlap_point(point, filter)` -> list of `OverlapResult`
- `overlap_shape(description, position, rotation, filter)` -> list of
  `OverlapResult`

Query results use engine-facing handles and data. Rapier query result objects
are never exposed.

## Fixed-step lifecycle

Physics integrates into the existing NC-1 fixed-step engine loop:

```
Before physics step
    ECS-owned transforms (static/kinematic) -> Physics
Simulation
    Physics fixed step (dt = fixed_dt)
After physics step
    Physics-owned dynamic transforms -> ECS
```

Physics does not create a second game loop or timing system. It translates the
engine's fixed timestep into the backend simulation step.

Physics is optional and lazy: `app.start_physics()` initializes it only when
needed.

## ECS synchronization and transform ownership

`PhysicsBody` is the ECS component associating an entity with a physics body.
`PhysicsSync` performs bulk transform synchronization using contiguous ECS
batch views, avoiding per-entity Python overhead where practical.

The `EngineLoop` calls `sync_to_physics` (static/kinematic) before the step and
`sync_to_ecs` (dynamic) after the step automatically.

## Lifecycle and shutdown

Physics is shut down during `Application.shutdown()` before Resources/Tasks,
destroying all simulation resources deterministically. Bodies and colliders can
be removed individually; destroying a body removes its attached colliders.

Stale handles are rejected safely and never address resurrected resources.

## What NC-4A deliberately does not implement

Character controllers, player movement, vehicles, ragdolls, cloth, soft-body,
destruction/fracturing, fluid simulation, IK, navigation/pathfinding, gameplay
trigger frameworks, physics editor/debug GUI, GPU physics, network physics,
physical audio, animation integration, World/Sector integration beyond generic
ECS/lifecycle compatibility, Input, Audio, SSRT, joints/constraints.

Joints are not added simply because Rapier provides them.

## Known limitations (intentionally deferred)

- The Rapier backend's narrow-phase collision cost grows with body count;
  benchmarks are recorded for NC-5 optimization.
- Convex hull and triangle mesh colliders use genuine Rapier shapes in the
  Rapier backend; the pure-Python backend approximates them with bounding
  spheres.
- No joint/constraint framework.

## Rapier features mapped

| PyMordial concept | Rapier feature |
|-------------------|----------------|
| Body (static/dynamic/kinematic) | `RigidBodyType.FIXED/DYNAMIC/KINEMATIC_POSITION_BASED` |
| Collider (box/sphere/capsule/convex/trimesh) | `Collider.cuboid/ball/capsule/convex_hull/trimesh` |
| Collision filtering | `InteractionGroups` (memberships/filter) |
| Sensors | `Collider.sensor` + `ActiveEvents.COLLISION_EVENTS` |
| Collision/sensor events | `ChannelEventCollector` + narrow-phase contact/intersection pairs |
| Raycast | `QueryPipeline.cast_ray_and_get_normal` |
| Overlap point/shape | `QueryPipeline.intersect_point/intersect_shape` |
| Forces/impulses/torque | `RigidBody.add_force/add_torque/apply_impulse/apply_torque_impulse` |
| Damping | `RigidBody.linear_damping/angular_damping` |
| Gravity scale | `RigidBody.gravity_scale` |
| Sleep/wake | `RigidBody.sleep/wake_up` |
| CCD | `RigidBody.ccd_enabled` + `PhysicsWorld.ccd_solver` |
