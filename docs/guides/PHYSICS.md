# Physics Guide (NC-4A)

PyMordial Physics provides a backend-neutral rigid-body physics API over one
simulation world. The Rapier3D backend is the default production backend; a
pure-Python reference backend is available for testing and is never selected
silently when Rapier is available.

## Initializing Physics (optional, lazy)

```python
import engine

app = engine.Application(engine.AppConfig(name="game", headless=True))
physics = app.start_physics()  # only when needed
```

Physics is not initialized by default. `app.physics` is `None` until
`start_physics()` is called. The default backend is Rapier; use
`Physics(use_rapier=False)` directly for the pure-Python reference backend.

## Fixed-step integration

Physics steps automatically inside the NC-1 fixed-step loop when
`app.physics` is set:

```
ECS transforms (static/kinematic) -> Physics
Physics fixed step (dt = fixed_dt)
Physics transforms (dynamic) -> ECS
```

You do not call `physics.step()` manually unless you want to drive simulation
outside the loop.

## Gravity

```python
physics.set_gravity(0.0, -9.81, 0.0)
gravity = physics.get_gravity()
```

## Bodies

```python
from engine.physics import BodyDescription, BodyType

desc = BodyDescription(
    body_type=BodyType.DYNAMIC,
    position=(0.0, 10.0, 0.0),
    rotation=(0, 0, 0, 1),   # [x, y, z, w]
    gravity_scale=1.0,
    linear_damping=0.1,
    angular_damping=0.1,
    can_sleep=True,
)
body = physics.create_body(desc)
```

Transform authority:
- Static: ECS/game writes transform to Physics before the step.
- Kinematic: ECS/game writes target transform to Physics before the step.
- Dynamic: Physics writes transform to ECS after the step.

```python
# ECS -> Physics (static/kinematic)
physics.set_body_transform(body, (1.0, 2.0, 3.0), (0, 0, 0, 1))

# Physics -> ECS (dynamic, after step)
tr = physics.get_body_transform(body)
# tr = ((x, y, z), (x, y, z, w))
```

Velocity:

```python
physics.set_body_linear_velocity(body, (1.0, 0.0, 0.0))
vel = physics.get_body_linear_velocity(body)
physics.set_body_angular_velocity(body, (0.0, 1.0, 0.0))
```

Forces / impulses:

```python
physics.apply_force(body, (0.0, 10.0, 0.0))
physics.apply_impulse(body, (5.0, 0.0, 0.0))
physics.apply_torque(body, (0.0, 0.0, 1.0))
physics.apply_torque_impulse(body, (0.0, 0.0, 5.0))
```

Damping / gravity scale / wake:

```python
physics.set_body_damping(body, 0.1, 0.1)
physics.set_body_gravity_scale(body, 0.5)  # 0 = no gravity
physics.wake_body(body)
```

Validity:

```python
assert physics.is_body_valid(body)
physics.destroy_body(body)
assert not physics.is_body_valid(body)
```

## Colliders

```python
from engine.physics import ColliderDescription, ColliderShape, CollisionFilter, CollisionLayer

desc = ColliderDescription(
    shape=ColliderShape.BOX,
    dimensions=(0.5, 0.5, 0.5),   # (half_x, half_y, half_z)
    density=1.0,
    friction=0.5,
    restitution=0.0,
    is_sensor=False,
    filter=CollisionFilter(
        layers=CollisionLayer.DEFAULT,
        mask=CollisionLayer.ALL,
    ),
)
collider = physics.create_collider(body, desc)
```

Shapes: box, sphere, capsule, convex_hull, triangle_mesh.

- Box: dimensions = (half_x, half_y, half_z)
- Sphere: dimensions = (radius,)
- Capsule: dimensions = (half_height, radius)
- Convex hull: vertices = flat [x,y,z,...] list
- Triangle mesh: vertices + indices

```python
physics.destroy_collider(collider)
assert not physics.is_collider_valid(collider)
```

Filtering:

```python
physics.set_collider_filter(
    collider,
    CollisionFilter(layers=CollisionLayer.LAYER_1, mask=CollisionLayer.LAYER_1 | CollisionLayer.LAYER_2),
)
```

Sensors:

```python
physics.set_collider_sensor(collider, True)
```

Rendering geometry and collision geometry are different concepts. A render mesh
must never implicitly become the collision representation.

## Events

Poll each fixed step:

```python
for event in physics.poll_collision_events():
    # event: CollisionEvent(collider_a, collider_b, body_a, body_b, started)
    if event.started:
        print("collision started")
    else:
        print("collision stopped")

for event in physics.poll_sensor_events():
    # event: SensorEvent(sensor, sensor_body, other, other_body, started)
    ...
```

## Queries

```python
from engine.physics import RayHit, OverlapResult

hit = physics.raycast(
    origin=(0.0, 10.0, 0.0),
    direction=(0.0, -1.0, 0.0),
    max_distance=100.0,
)
if hit is not None:
    # hit: RayHit(collider, body, position, normal, distance)
    print(hit.distance, hit.normal)

results = physics.overlap_point((0.0, 0.0, 0.0))
# results: list of OverlapResult(collider, body)

desc = ColliderDescription(shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5))
results = physics.overlap_shape(desc, (0.0, 0.0, 0.0), (0, 0, 0, 1))
```

## ECS integration

`PhysicsBody` is the ECS component associating an entity with a physics body:

```python
from engine.physics import PhysicsBody, PhysicsSync

comp = PhysicsBody(body=body_handle, body_type=BodyType.DYNAMIC, sync_enabled=True)
world.add_component(entity, PhysicsBody, comp)
```

`PhysicsSync` performs bulk transform synchronization:

```python
sync = app.physics_sync
sync.register(entity, body, BodyType.DYNAMIC)
# Before step: sync.sync_to_physics(...)  (handled by EngineLoop)
# After step:  sync.sync_to_ecs(...)      (handled by EngineLoop)
sync.unregister(entity)
```

The EngineLoop calls `sync_to_physics` (static/kinematic) before the step and
`sync_to_ecs` (dynamic) after the step automatically.

## Capabilities

```python
caps = physics.capabilities
print(caps.backend, caps.ccd, caps.continuous_detection)
```

## CCD

CCD is supported on dynamic bodies through the Rapier backend:

```python
# Enable CCD on a body to prevent tunneling at high speeds.
device = physics.device
rh = device._bodies.get(body.index)
rapier_body = device._world.rigid_bodies.get(rh)
rapier_body.ccd_enabled = True
```

CCD is a body configuration in backends that support it. The Rapier backend
exposes it as a per-body flag; the pure backend exposes it as a capability flag.

```python
caps = physics.capabilities
assert caps.ccd is True
```

## What NC-4A does not implement

Character controllers, player movement, vehicles, ragdolls, cloth, soft-body,
destruction/fracturing, fluid simulation, IK, navigation/pathfinding, gameplay
trigger frameworks, physics editor/debug GUI, GPU physics, network physics,
physical audio, animation integration, joints/constraints.

## Known limitations (intentionally deferred)

- Pure-Python backend uses O(n²) narrow-phase collision detection; use a Rapier
  backend for production body counts.
- Convex hull and triangle mesh colliders approximated by bounding spheres in
  the pure backend.
- No joint/constraint framework.
