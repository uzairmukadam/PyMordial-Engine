# PyMordial Architecture

PyMordial is a Python-first engine Core for 2D/3D games and interactive
research. Core owns the engine systems and the built-in backend implementations,
so a game can be built from Core alone; Modules remain optional extensions.

## Layers

```text
Project / Game
      |
      v
Modules (optional)
      |
      v
Core
  ├── Engine systems (ECS, Resources, Tasks, World, Runtime)
  ├── Built-in backends behind Device contracts
  └── Subsystem contracts
```

**Core** owns lifecycle, the frame loop, ECS, Resources, Tasks, shared services,
subsystem contracts and fundamental integration, and houses the built-in backend
implementations. A game can be built from Core alone.

**Built-in backends** live inside Core behind internal `Device` contracts
(`engine/graphics/opengl`, `engine/physics/rapier`, `engine/physics/reference`,
`engine/audio/mixer`). Backend types never leak into game-facing APIs and remain
swappable.

**Modules** are optional reusable game-facing capabilities and policy layered
over Core. Modules depend on Core and declared Modules.

**Projects/Games** own game-specific content, rules and behavior.

## Core-owned backends

Core depends on its own runtime dependencies (`moderngl`, `rapier3d`,
`pygame-ce`) and auto-registers built-in backends during subsystem
initialization. The `Device` contracts remain internal seams for testing and
explicit injection. The standard entry point
[pymordial/](/d:/Projects/PyMordial-Engine/packages/pymordial/pymordial) re-exports Core.

Normal applications use `Application()` and `start_*()`; advanced callers may
inject a `Device` directly.

## Core responsibilities

- [Application](/d:/Projects/PyMordial-Engine/packages/core/engine/runtime/app.py): composition
  and deterministic subsystem lifecycle
- [EngineLoop](/d:/Projects/PyMordial-Engine/packages/core/engine/runtime/loop.py): fixed
  accumulator, variable update, task finalization and event phases
- ECS: entities, components and dense transform storage
- Tasks: worker execution and main-thread completion handoff
- Resources/VFS: resource identity, loading, residency and cleanup
- Graphics: GPU contract, handles, passes, render graph and approved utilities
- Physics: rigid-body contract, collisions, queries and ECS synchronization
- Input: backend-neutral frame state and transition semantics
- Audio: playback and listener contract
- World: fundamental ECS/world and physics-binding lifecycle
- Module infrastructure: manifests, dependency resolution and attach/detach

## Package workspace

The source architecture and package architecture are separate concerns.

- `packages/core/` owns the `engine` Core package, its built-in backend
  implementations and its direct runtime dependencies.
- `packages/providers/*/` are legacy provider packages being folded into Core
  during the roadmap migration.
- `packages/pymordial/` re-exports Core as the standard entry point.
- `tests/` remains shared workspace validation.

The workspace uses one `uv.lock` and `uv sync --all-packages`. Root development
dependencies are not runtime dependencies.

Dependency ownership (target after migration):

- Core declares NumPy, Zstandard, moderngl, rapier3d and pygame-ce for direct
  Core imports.
- `pymordial` re-exports Core; it does not add separate low-level
  provider dependencies.

## Lifecycle

Application is the composition root. Optional subsystems remain uninitialized
until `start_*()` is called. Providers start once and are shut down by
Application; backend resources belong to the provider.

The fixed loop performs ECS-to-Physics synchronization, module fixed updates,
Physics stepping, Physics-to-ECS synchronization and fixed-time advancement.
Variable updates, task finalization, events and frame-end work follow separate,
deterministic phases.

## ECS and World

Application owns the authoritative ECS World. An Application-attached GameWorld
uses that same ECS, preventing entities created through the World from entering
a disconnected universe.

Standalone `World` instances may own their own ECS. World shutdown does not
clear an ECS owned by Application.

PhysicsSync participates in both ECS directions: ECS static/kinematic transforms
drive Physics before fixed steps; dynamic Physics transforms update ECS after
fixed steps.

## Async model

Workers may execute background-safe work and request cooperative cancellation.
Live ECS, GPU, provider and other thread-affine state must not be mutated by
workers. Callbacks that mutate engine state use `finalize_on_main()` and execute
during the deterministic main-thread finalization phase.

## Performance philosophy

Provider implementations are resolved once during initialization. Frame and fixed
hot paths call stored Device contracts directly.

Graphics submissions and Physics/ECS synchronization are batched where practical.
Python orchestration should remain shallow; native/GPU work should operate on
coarse batches rather than repeated tiny crossings.

## Core invariants

- Game-facing APIs never expose backend types; built-in backends are swappable.
- Built-in backends never replace Core entity identity or public subsystem semantics.
- Application owns subsystem startup/shutdown.
- ECS mutation remains main-thread-owned.
- Backend objects remain private to their backend package.
- Handles fail safely after destruction.
- Optional subsystems have no required provider initialization until requested.
- Module order is resolved once and cached.

## Python-first, native-optional

Normal game code uses PyMordial Python APIs. Native and accelerated implementations
may exist behind those APIs without requiring game code to know native details.
