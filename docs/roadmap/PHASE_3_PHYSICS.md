# Phase 3 — Complete Physics

**Status:** 🟢 Complete
**Depends on:** Phase 1
**Decisions:** Rapier stays the solver; full physics-engine surface moves into
Core; softbody/cloth/vehicles remain module extensions.

## Goal

Core exposes a complete physics-engine surface (bodies, colliders, joints,
queries, events, world config) backed by the built-in Rapier solver, with a
reference backend for contract tests.

## Tasks

### Consolidation
- [x] Move `packages/providers/physics-rapier/pymordial_physics_rapier/device.py`
      → `engine/physics/rapier/` (provider is now a shim)
- [x] Move `packages/providers/physics-reference/pymordial_physics_reference/device.py`
      → `engine/physics/reference/` (provider is now a shim)
- [x] Keep `engine/physics/device.py` contract as internal seam
- [x] Auto-register built-in physics backend; keep reference selectable for tests
- [x] Move `rapier3d` dependency into `packages/core/pyproject.toml` (lock updated)

### Contract + high-level Physics surface
- [x] Joints/constraints: revolute (hinge), prismatic (slider), spherical (ball), fixed, distance
- [x] Joint limits, motors, anchors/frames, create/destroy
- [x] Queries: shape-cast, multi-hit raycast (`raycast_all`), overlap with excludes
- [x] Query filters: exclude collider/body, layers, sensor inclusion
- [x] Events: collision/sensor start/stop + contact detail (point/normal/distance)
- [x] Event filtering (`predicate` on `poll_*_events`)
- [x] Per-body config: CCD, additional mass, sleep control, damping, force/impulse methods
- [x] World config: gravity, solver iterations, fixed timestep, interpolation alpha helper
- [x] ECS: first-class `PhysicsBody` registration component + automatic sync registration

### Backends
- [x] Rapier backend implements the expanded contract
- [x] Remove post-hoc `body.body_type` hack; make CCD configurable
- [x] Reference backend parity/stub for contract tests

### Deferred to modules
- [x] Intentionally left to modules: softbody/cloth/fluids
- [x] Intentionally left to modules: vehicle/ragdoll gameplay helpers

## Testing

- [x] Contract tests for joints, queries, events, body/world config
- [x] Both backends pass the contract suite
- [x] ECS integration tests (body creation + sync)
- [x] Full suite green

## Exit criteria

- [x] Core-only game can create static/dynamic/kinematic bodies, joints, queries
- [x] Detailed events delivered
- [x] Both backends pass contract tests
