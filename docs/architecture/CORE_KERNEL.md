# Core Kernel (NC-1)

The Core Kernel is the foundation of the new PyMordial Core. It is a small,
real-time engine kernel responsible for the application lifecycle, the frame
loop, module hosting, shared infrastructure, and background tasks.

## Three-layer philosophy

```
Project
   ↓
Modules
   ↓
Core
```

- **Core** (this stage): runtime, modules, shared services, tasks. Knows nothing
  about projects, graphics, physics, audio, or input.
- **Modules**: reusable capabilities layered over Core. Modules depend only on
  Core (never on Projects or other Modules except via declared dependencies).
- **Projects**: game-specific content, maps, AI scripts, and gameplay rules.
  Projects may call Core directly and use Modules.

Core MUST NOT import optional Modules. Core MUST NEVER import Projects.

## Directory structure (NC-1)

```
engine/
    __init__.py          # Small public surface (ENGINE_API_VERSION = 1.0.0-nc1)
    runtime/
        __init__.py
        app.py           # Application (composition root) + AppConfig
        loop.py          # EngineLoop: fixed-accumulator frame loop
        modules.py       # ModuleRegistry + ModuleHost (dependency resolution)
        manifest.py      # ModuleManifest + ModuleDependency + validation
        module.py        # Module base contract
    shared/
        __init__.py
        events.py        # EventBus: subscribe/publish/queue/flush
        config.py        # CVar + ConfigRegistry
        logging.py       # Logger + LogLevel + sinks
        time.py          # Time + Stopwatch
        diagnostics.py   # Diagnostics: named scopes, counters, snapshots
    tasks/
        __init__.py
        handles.py       # TaskHandle + TaskState + CancelledError
        system.py        # TaskSystem + CancellationToken
tests/
    shared/, runtime/, tasks/, integration/
```

## Application ownership

The `Application` is the composition root and owns only:

- `config` (`AppConfig`)
- `time` (`Time`)
- `events` (`EventBus`)
- `config_registry` (`ConfigRegistry`)
- `logging` (`Logger`)
- `diagnostics` (`Diagnostics`)
- `tasks` (`TaskSystem`)
- `modules` (`ModuleHost`)
- `loop` (`EngineLoop`)
- `resources` (`ResourceManager`, NC-2)
- `ecs` (`World`, NC-2)
- `graphics` (`Graphics`, NC-3)
- `physics` (`Physics`, NC-4A)
- `input` (`Input`, NC-4B)
- `world` (`World`, NC-4B)
- `audio` (`Audio`, NC-4B)

It intentionally holds no references to future subsystems beyond Resources,
ECS, Graphics, Physics, Input, World, and Audio. Later stages extend the
composition cleanly.

## Frame / fixed loop

`EngineLoop.step_frame()` executes these phases per frame:

1. **poll / frame start** — measure real delta, advance clocks
2. **zero or more fixed updates** — fixed-accumulator sub-ticks at `fixed_dt`
3. **one variable update** — per-frame variable delta
4. **main-thread task finalization** — drain the bounded finalizer queue
5. **event flush** — dispatch queued events
6. **frame end** — generic `on_frame_end` hook

There is no rendering during NC-1. The fixed accumulator uses `max_delta_time`
clamping to prevent death-spirals on hitches. Module update order is resolved
once at startup and cached; no topological sort occurs per frame.

## Module lifecycle

A `Module` exposes a minimal lifecycle:

- `on_attach(app)` — once, after dependencies are attached
- `on_fixed_update(app, dt)` — fixed simulation tick
- `on_update(app, dt)` — variable frame update
- `on_detach(app)` — once, during shutdown or removal

Modules are registered with a `ModuleManifest` (id, version, api_version,
dependencies). The `ModuleRegistry` validates manifests, rejects duplicate IDs,
detects missing and cyclic dependencies, and produces a deterministic
topological attach order. The `ModuleHost` attaches in that order, rolls back
on failure, and detaches in reverse order.

Modules look up other modules through the formal public API:

```python
app.modules.get("pymordial.foo")
app.modules.has_module("pymordial.foo")
```

Modules must not reach into private collections (e.g. `app._modules`).

## Shared infrastructure

- **Events**: typed `Event` objects, subscribe/unsubscribe, immediate publish,
  queued publish, main-thread flush, deterministic listener order (priority then
  registration order), safe listener removal.
- **Config**: typed `CVar` values with defaults, numeric min/max validation, and
  ownership-safe change callbacks (removal tokens remove only their own
  callback).
- **Logging**: `TRACE`/`DEBUG`/`INFO`/`WARN`/`ERROR`/`FATAL`, named channels,
  console sink, optional ring buffer, configurable minimum level.
- **Time**: real time, game time, fixed simulation time; time scale; pause;
  fixed-timestep support; `Stopwatch` helper.
- **Diagnostics**: named timing scopes, counters, metric snapshots; cheap when
  disabled.

## Task ownership

`TaskSystem` runs background work on a `ThreadPoolExecutor`. A `TaskHandle`
exposes `PENDING`/`RUNNING`/`COMPLETED`/`FAILED`/`CANCELLED` states, result,
exception, and cooperative cancellation. Workers enqueue callbacks to run on the
main thread via `finalize_on_main`, drained by `finalize_main_thread` at a
deterministic frame point.

## Thread model

**MAIN THREAD:** Application lifecycle, Module callbacks, event flushing,
CVar mutation, finalization callbacks.

**WORKERS:** background-safe task bodies only.

Thread-safe operations: task submission, cancellation request, finalizer
enqueue. Future ECS/Graphics/Physics objects are NOT implied to be worker-thread
safe.

## Shutdown order

1. Stop the frame loop
2. Graphics destroys GPU resources before backend/context shutdown
3. Physics destroys simulation resources before shutdown
4. Input destroys input device resources before shutdown
5. World destroys world-owned runtime resources before shutdown
6. Audio destroys audio resources before shutdown
7. Resources stop accepting requests; pending work is cancelled/resolved per documented policy
8. Stop accepting new task submissions; cancel pending tasks; let running tasks finish (`wait=True`)
9. Drain/discard main-thread finalizers
10. Detach Modules (reverse attach order)
11. ECS cleared
12. Shut down shared services (logging, etc.)

## What is deliberately not implemented yet

No Graphics, no Physics, no Input, no World/Mapping, no Audio, no UI. Those
belong to NC-3 through NC-4. Resources/VFS and ECS are implemented in NC-2.

## Future NC stages

- NC-1 — Core Kernel: Runtime + Modules + Shared + Tasks (implemented)
- NC-2 — Data Foundation: Resources/VFS + ECS (implemented)
- NC-3 — Graphics Core: 2D + 3D + batching + rendering extension API (implemented)
- NC-4A — Physics Core: rigid bodies, colliders, queries, ECS sync (implemented)
- NC-4B — Remaining Essential Core Services: Input + Async + World + Audio (implemented)
## Future NC stages

- NC-1 — Core Kernel: Runtime + Modules + Shared + Tasks (implemented)
- NC-2 — Data Foundation: Resources/VFS + ECS (implemented)
- NC-3 — Graphics Core: 2D + 3D + batching + rendering extension API (implemented)
- NC-4A — Physics Core: rigid bodies, colliders, queries, ECS sync (implemented)
- NC-4B — Remaining Essential Core Services: Input + Async + World + Audio (implemented)
- NC-5 — Optimize + Validate + Freeze (implemented)
- NC-6 — Final Core Validation, Contract Definition & Freeze Candidate (this stage)

## CBM-1 Composition and Ownership

`Application` is the composition root for optional Core subsystems. The existing
default implementations remain in place, but each high-level subsystem accepts
an implementation through its existing Core device contract:

- `Physics` accepts `PhysicsDevice`
- `Input` accepts `InputDevice`
- `Audio` accepts `AudioDevice`
- `Graphics` accepts `GraphicsDevice`

Injection is explicit and occurs during subsystem initialization. Standard
`start_physics()`, `start_input()`, `start_audio()`, and `start_graphics()`
calls continue to use the current default implementations. This is dependency
inversion only: CBM-1 does not physically extract provider implementations.

The `Application` ECS is the authoritative entity universe. `GameWorld`
references that ECS when constructed through `Application`; standalone
`World()` instances continue to own and clear their own ECS. World shutdown
does not clear a shared Application ECS because Application performs that
cleanup during its own shutdown.

`EngineLoop` owns input frame timing but no longer polls a native event library.
The active `Input` implementation owns backend event polling and translation.
`Input.poll_events()` is the event-ingestion boundary used by the frame loop.

Provider initialization and shutdown remain owned by `Application`. Providers
are initialized once and shut down through the subsystem lifecycle. An
explicitly invalid injected implementation fails with a `TypeError`; unused
optional subsystems remain uninitialized.

## CBM-2 Provider Location

Concrete first-party implementations live under `providers/`, outside the
minimal `engine/` package. The providers depend on the corresponding Core
device contracts and do not add provider dependencies to Core modules.

- `providers/input/pygame/` implements `InputDevice`
- `providers/audio/pygame/` implements `AudioDevice`
- `providers/physics/rapier/` implements `PhysicsDevice`
- `providers/physics/reference/` implements the pure-Python `PhysicsDevice`
- `providers/graphics/opengl/` implements `GraphicsDevice`

The standard distribution bootstrap is [providers/bootstrap.py](/d:/Projects/PyMordial-Engine/providers/bootstrap.py).
It registers explicit initialization-time device factories. Core never imports
`providers.*`; providers depend on `engine.*` contracts. Advanced callers may
continue supplying a device explicitly.

The [pymordial package](/d:/Projects/PyMordial-Engine/pymordial/__init__.py) installs
the standard provider bundle and re-exports the Core API. Importing `engine`
directly remains provider-independent and may require explicit Device injection
until the standard bootstrap is installed.

## Core Invariants

These invariants define the contract future Modules, providers, and
implementations must respect when integrating with PyMordial Core.

### Lifecycle ownership

The `Application` coordinates engine lifecycle. Core subsystems (Graphics,
Physics, Input, World, Audio, Resources, Tasks) integrate through the
Application rather than inventing unrelated global ownership. Each subsystem
owns its own resources and is responsible for cleaning them up during
`Application.shutdown()`.

### ECS identity

Entity identity and ownership follow established NC-2 ECS semantics.
Providers and Modules must not invent incompatible entity identity systems
merely to integrate with Core.

### Backend isolation

Ordinary game code interacts with PyMordial concepts rather than backend
implementation objects. In particular, game code must not reach for:

- Rapier implementation objects
- pygame/pygame.mixer implementation objects
- raw Graphics backend implementation objects
- executor/thread implementation objects

### Safe async integration

Worker tasks must not arbitrarily mutate thread-sensitive engine state.
Background work returns to the main thread through the established
`finalize_on_main` / `finalize_main_thread` completion mechanism.

### Optional capabilities

A subsystem being available in Core does not mean it must perform expensive
initialization when unused. Graphics, Physics, Input, World, and Audio are all
optional and lazy: `app.start_*()` initializes them only when needed.

### Resource ownership

Ownership and shutdown responsibilities are explicit. An owner that creates a
resource is responsible for destroying it; `Application.shutdown()` destroys
subsystems in a deterministic order so that dependent resources are released
before their backend.

### Stale resources

Handles/resources fail safely after destruction. Stale handles cannot address
a resurrected resource.

### Provider transparency

Where providers are eventually supported, replacing an implementation should
not unnecessarily require ordinary game logic to change. The Core contract
governs observable engine semantics; internal implementation strategy may
differ.

### Python-facing stability

Native/accelerated implementations preserve appropriate Python-facing
semantics rather than exposing implementation complexity to normal users.

### Batched crossings

Performance-sensitive implementations prefer meaningful batched/data-oriented
crossings over thousands of tiny Python/native/backend calls where applicable.

