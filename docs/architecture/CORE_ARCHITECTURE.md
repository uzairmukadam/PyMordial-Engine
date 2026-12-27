# Core Architecture

PyMordial Core is the real-time engine foundation. It owns application
lifecycle, the frame loop, modules, shared services, ECS, Resources, Tasks,
and provider-neutral subsystem contracts.

## Responsibilities

- Application composition and deterministic shutdown
- fixed-accumulator EngineLoop
- module registration, dependency resolution and lifecycle
- events, configuration, logging, time and diagnostics
- ECS entities, components and transforms
- resource identity, VFS, loading and cleanup
- Graphics, Physics, Input and Audio contracts and built-in backends
- GameWorld lifecycle coordination

## Application ownership

Application owns configuration, clock, event bus, logging, diagnostics,
TaskSystem, ModuleHost, EngineLoop, Resources, ECS and optional subsystem
instances.

Subsystems are lazy and are initialized by `start_graphics()`,
`start_physics()`, `start_input()`, `start_audio()` or `start_world()`.

## Frame phases

1. frame-time and Input begin-frame
2. ECS-to-Physics synchronization
3. fixed module updates
4. Physics fixed step
5. Physics-to-ECS synchronization
6. variable module updates
7. main-thread Task finalization
8. event dispatch
9. Input end-frame
10. World/Audio updates
11. frame-end hook

The fixed accumulator clamps large frame deltas and module resolution is cached
at startup.

## Shutdown

Shutdown is deterministic: stop the loop, release Graphics, World physics
resources and World state, shut down Physics, Input and Audio, stop Resources,
cancel and wait for Tasks, detach Modules, clear ECS, and shut down shared
services.

World shutdown occurs while the bound Physics service is still available.

## Dependency boundaries

Core must not import Modules or Projects. Built-in backends live inside Core
behind internal Device contracts; external providers implement the same
contracts and depend on `engine`. Projects may use Core and Modules.
Game-facing APIs must never expose backend types.

## Backend composition

Core auto-registers its built-in backends during subsystem initialization
(OpenGL graphics, Rapier/reference physics, pygame input/audio). Device
implementations are resolved once during initialization and stored on the
subsystem; no lookup occurs in frame hot paths. Callers may still inject a
Device explicitly.

## Performance

Module order is resolved once. ECS, Physics and Graphics integration prefer
coarse batch operations. Provider implementations are stored directly and
called through existing contracts. No provider lookup occurs in frame hot paths.
