# Physics API

## Construction

```python
physics = app.start_physics()
```

Advanced/custom implementations may be injected:

```python
physics = app.start_physics(device=my_physics_device)
```

## Core concepts

- `PhysicsDevice` / `PhysicsDeviceError`
- `BodyHandle`, `ColliderHandle`
- `BodyDescription`, `ColliderDescription`
- `BodyType`, `ColliderShape`
- collision filtering and event types
- raycast and overlap query results
- `PhysicsSync` and `PhysicsBody`

Physics steps inside the fixed loop. Static and kinematic body transforms are
written from ECS to Physics before the step; dynamic body transforms are written
back to ECS after the step.

The standard providers are:

- Rapier: `pymordial-provider-physics-rapier`
- pure-Python reference: `pymordial-provider-physics-reference`

The pure-Python provider is not implicitly selected for production.
