# Core and Module API

## Engine public surface

The `engine` package exposes the stable Core public surface. Standard
applications may use `pymordial`, which installs providers and re-exports Core.

## Major types

- Runtime: `Application`, `AppConfig`, `EngineLoop`
- Modules: `Module`, `ModuleManifest`, `ModuleDependency`,
  `ModuleRegistry`, `ModuleHost`
- ECS: `Entity`, `World`, `TransformStorage`
- Tasks: `TaskHandle`, `TaskState`, `TaskSystem`, `CancellationToken`
- Resources: `ResourceKey`, `ResourceHandle`, `ResourceManager`, `VFS`
- Shared: `EventBus`, `CVar`, `ConfigRegistry`, `Logger`, `Time`, `Diagnostics`

## Input and Audio

Input uses `InputDevice` and backend-neutral keys, mouse state and frame
transitions.

Audio uses `AudioDevice`, `Sound`, `PlaybackHandle` and `ListenerState`.

Pygame implementations live in `pymordial_input_pygame` and
`pymordial_audio_pygame` workspace packages.

## World

`World` provides activation, ECS entity ownership, physics binding and cleanup.
An Application-attached World shares `Application.ecs`.

## Provider injection

Subsystem constructors and `Application.start_*()` accept corresponding Device
implementations:

- `Physics(device=...)`
- `Input(device=...)`
- `Audio(device=...)`
- `Graphics(device=...)`

Provider resolution is initialization-time only. It is not repeated in frame hot
paths.
