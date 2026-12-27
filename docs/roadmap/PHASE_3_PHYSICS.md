# Phase 3 — Complete Physics

**Status:** ⬜ Planned
**Depends on:** Phase 1
**Decisions:** Rapier stays the solver; full physics-engine surface moves into
Core; softbody/cloth/vehicles remain module extensions.

## Goal

Core exposes a complete physics-engine surface (bodies, colliders, joints,
queries, events, world config) backed by the built-in Rapier solver, with a
reference backend for contract tests.

## Tasks

### Consolidation
- [ ] Move `packages/providers/physics-rapier/pymordial_physics_rapier/device.py`
      → `engine/physics/rapier/`
- [ ] Move `packages/providers/physics-reference/pymordial_physics_reference/device.py`
      → `engine/physics/reference/`
- [ ] Keep `engine/physics/device.py` contract as internal seam
- [ ] Auto-register built-in physics backend; keep reference selectable for tests
- [ ] Move `rapier3d` dependency into `packages/core/pyproject.toml`

### Contract + high-level Physics surface
- [ ] Joints/constraints: hinge, slider, ball, fixed, distance
- [ ] Joint limits, motors, anchors/frames, create/destroy
- [ ] Queries: shape-cast, multi-hit raycast, overlap with excludes
- [ ] Query filters: exclude collider/body, layers, sensor inclusion
- [ ] Events: collision/sensor start/stop + contact detail (point/normal/distance)
- [ ] Event filtering
- [ ] Per-body config: CCD, mass/inertia overrides, sleep control, damping, force modes
- [ ] World config: gravity, solver iterations, fixed timestep, deterministic step, interpolation alpha
- [ ] ECS: first-class `PhysicsBody` registration component + automatic sync registration

### Backends
- [ ] Rapier backend implements the expanded contract
- [ ] Remove post-hoc `body.body_type` hack; make CCD configurable
- [ ] Reference backend parity/stub for contract tests

### Deferred to modules
- [ ] Softbody/cloth/fluids
- [ ] Vehicle/ragdoll gameplay helpers

## Testing

- [ ] Contract tests for joints, queries, events, body/world config
- [ ] Both backends pass the contract suite
- [ ] ECS integration tests (body creation + sync)
- [ ] Full suite green

## Exit criteria

- [x] Core-only game can create static/dynamic/kinematic bodies, joints, queries
- [x] Detailed events delivered
- [x] Both backends pass contract tests
