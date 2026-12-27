# Extending PyMordial

Use this guide before creating a subsystem or adding functionality.

## Placement guide

| Work | Place |
|---|---|
| Fundamental engine contract or lifecycle | Core |
| GPU, Physics, Input or Audio backend | Provider |
| Reusable character, inventory or world capability | Module |
| Action mapping or rebinding policy | Module |
| Level organization or streaming policy | Module |
| Character controller | Module |
| Advanced render effect behind Graphics contracts | Module or RenderFeature |
| Asset format loader | Resource loader/Module |
| Game-specific content, UI and rules | Project/Game |
| Native acceleration behind an existing contract | Provider |

## Core

Core owns semantics shared across implementations. Before adding an API, ask:

- Would ordinary games and Modules depend on this concept?
- Does Core need to coordinate lifecycle or fixed/variable-frame behavior?
- Would moving it force duplicate ECS or resource integration?
- Can implementations share a stable vocabulary?

Do not place backend objects or provider-specific formats in public Core APIs.

## Providers

Core now ships **built-in backends** (OpenGL graphics, Rapier/reference physics,
pygame input/audio) inside `engine` behind the same Device contracts. A
**provider** here means an alternative or external backend implementing
`GraphicsDevice`, `PhysicsDevice`, `InputDevice` or `AudioDevice`. Providers
depend on Core contracts and own backend resources.

Providers must not become a frame-time lookup mechanism. Resolve and store the
Device during initialization.

## Modules

Modules implement reusable game-facing behavior and may depend on Core.
They use manifests and lifecycle hooks:

- `on_attach(app)`
- `on_fixed_update(app, dt)`
- `on_update(app, dt)`
- `on_detach(app)`

Module lookup and dependency resolution use the existing Registry/Host.

## Projects/Games

Projects own game-specific content and policy. They may use Core directly and
attach Modules. They must not be imported by Core or Providers.

## Package and dependency ownership

Substantial Modules should receive their own workspace package when they have
meaningful runtime dependencies, native/build requirements or independent
installation value. Small pure-Python helpers can remain in a reusable Module
package rather than receiving one project for every folder.

Third-party and community Modules may live outside this workspace and depend on
the stable Core package. Game projects own their own dependencies and must not
add game-specific dependencies to Core or the root workspace for convenience.
