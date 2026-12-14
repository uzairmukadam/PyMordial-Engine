# PyMordial Architecture

PyMordial is a Python-first engine Core for 2D/3D games and interactive
research. The standard distribution provides practical implementations while
Core remains backend-neutral and provider-independent.

## Layers

```text
Project / Game
      |
      v
Modules
      |
      v
Providers -> Core contracts
      |            |
      +------> Core mechanisms
```

**Core** owns lifecycle, the frame loop, ECS, Resources, Tasks, shared services,
subsystem contracts and fundamental integration.

**Providers** implement Graphics, Physics, Input and Audio behind Core Device
contracts. Standard providers are machine-facing implementations; they are not
normal game-facing abstractions.

**Modules** add reusable game-facing capabilities and policy. Modules depend on
Core and declared Modules.

**Projects/Games** own game-specific content, rules and behavior.

## Standard distribution

The package entry point [pymordial/](/d:/Projects/PyMordial-Engine/packages/pymordial/pymordial) installs
explicit initialization-time factories for:

- Rapier Physics
- pure-Python reference Physics
- Pygame Input
- Pygame mixer Audio
- OpenGL/ModernGL Graphics

Minimal Core package [engine/](/d:/Projects/PyMordial-Engine/packages/core/engine) has no provider
imports. Providers depend on Core contracts. Normal applications may use
`pymordial.Application()` and `start_*()`; advanced callers may inject a Device.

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

- `packages/core/` owns the `engine` Core package and its direct runtime
  dependencies.
- `packages/providers/*/` owns provider implementations and provider-specific
  runtime dependencies.
- `packages/pymordial/` owns the batteries-included standard distribution.
- `tests/` remains shared workspace validation.

The workspace uses one `uv.lock` and `uv sync --all-packages`. Provider packages
depend on `pymordial-core`; the standard package depends on Core and the standard
provider packages. Root development dependencies are not runtime dependencies.

Dependency ownership:

- Core declares NumPy and Zstandard for direct Core imports.
- Rapier declares NumPy and rapier3d.
- Pygame Input declares pygame-ce.
- Pygame Audio declares NumPy and pygame-ce.
- OpenGL declares NumPy and ModernGL.
- Reference Physics declares NumPy as its actual direct dependency.
- `pymordial` depends on provider packages and Core, not repeated low-level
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

- Core never imports provider implementations.
- Providers never replace Core entity identity or public subsystem semantics.
- Application owns subsystem startup/shutdown.
- ECS mutation remains main-thread-owned.
- Backend objects remain private to providers.
- Handles fail safely after destruction.
- Optional subsystems have no required provider initialization until requested.
- Module order is resolved once and cached.

## Python-first, native-optional

Normal game code uses PyMordial Python APIs. Native and accelerated implementations
may exist behind those APIs without requiring game code to know native details.
