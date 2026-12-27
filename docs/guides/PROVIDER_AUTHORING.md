# Provider Authoring

PyMordial Providers implement existing Core Device contracts. Providers are
initialization-time implementations, not runtime plugin registries.

Core's **built-in backends** now live inside Core behind these contracts
(`engine/graphics/opengl`, `engine/physics/rapier`, `engine/physics/reference`,
`engine/audio/mixer`). This guide applies to **external/alternative** providers
that plug into the same contracts.

## Available contracts

- `engine.graphics.GraphicsDevice`
- `engine.physics.PhysicsDevice`
- `engine.input.InputDevice`
- `engine.audio.AudioDevice`

External provider packages may import these contracts. Core's built-in backends
live inside Core behind the same contracts.

External providers are workspace packages with their own runtime dependencies.
Built-in backend dependencies (`moderngl`, `rapier3d`, `pygame-ce`) are declared
by Core.

Legacy provider manifests (being folded into Core) show this ownership:

- `pymordial-provider-physics-rapier`: Core, NumPy and rapier3d
- `pymordial-provider-physics-reference`: Core and NumPy
- `pymordial-provider-input-pygame`: Core and pygame-ce
- `pymordial-provider-audio-pygame`: Core, NumPy and pygame-ce
- `pymordial-provider-graphics-opengl`: Core, NumPy and ModernGL

The standard `pymordial` package depends on Core and these provider packages;
it does not duplicate their low-level dependencies.

## Responsibilities

A provider owns:

- backend initialization and shutdown
- native/backend resource objects
- opaque handle translation
- capability reporting
- provider-specific errors
- batching and native-facing execution

Core owns public semantics, lifecycle timing, ECS integration and handle types.

## Lifecycle

- Construct the provider during subsystem initialization.
- Store the resolved Device directly on the Core subsystem.
- Initialize backend resources once.
- Shut down resources exactly once.
- Preserve world-shutdown-before-Physics shutdown ordering.

Provider hot swapping during a frame is unsupported.

## Batching and threading

- Prefer coarse batch operations for native/backend crossings.
- Do not perform provider discovery in update or render hot paths.
- ECS mutation remains main-thread-owned.
- Worker tasks prepare data and use main-thread finalizers for mutation.
- Graphics and Physics should avoid repeated tiny calls where a meaningful batch
  API is available.

## Failure and handles

- Raise existing subsystem `DeviceError` types for provider failures.
- Do not silently select a reference provider for production use.
- Destroyed resources must fail safely through Core handles.
- Never expose backend objects through normal game-facing APIs.

## Tests

Provider tests should cover startup/shutdown, resource cleanup, public contract
semantics and provider-specific behavior. Core contract tests should use injected
fake or reference implementations and remain provider-independent.
