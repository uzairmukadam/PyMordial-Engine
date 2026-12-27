# PyMordial

PyMordial is a Python-first engine Core for games and interactive research,
with backend-neutral Graphics, Physics, Input, Audio, ECS, Resources, Tasks,
World ownership and Module extension points.

Python is the canonical development interface. Native libraries, GPU
implementations and custom providers can specialize or accelerate parts of the
engine behind stable Python-facing APIs.

## Architecture

```text
Project / Game
      |
      v
Modules (optional)
      |
      v
Core  (engine systems + built-in backends)
```

- **Core** — lifecycle authority, ECS, fixed/variable loop, Resources, Tasks,
  built-in Graphics/Physics/Audio/Input backends, and world/asset/async
  infrastructure.
- **Modules** — optional reusable game-facing capabilities and policy.
- **Project/Game** — game-specific logic, content and behavior.

The standard entry point is `pymordial`, which re-exports Core. The source is
organized as workspace packages:

- `packages/core/engine/` — Core (engine systems + built-in backends)
- `packages/pymordial/pymordial/` — standard entry point re-exporting Core
- `packages/providers/*/` — legacy provider packages being folded into Core

## Getting started

```bash
uv sync --all-packages
uv run pytest
```

Create and run a standard-distribution application:

```python
import pymordial

app = pymordial.Application(pymordial.AppConfig(name="my-game"))

physics = app.start_physics()
input_device = app.start_input()
audio = app.start_audio()
graphics = app.start_graphics(width=1280, height=720)

app.start()
app.step(frame_time=1.0 / 60.0)
app.shutdown()
```

Core-only development can import `engine` directly and inject implementations
through the existing `Device` contracts.

## Current capabilities

- Application lifecycle and fixed-accumulator frame loop
- Entity/component ECS and dense transform storage
- Resource identity, VFS, loaders and asynchronous CPU loading
- Background tasks with main-thread finalization
- Graphics resources, render targets, compute, RenderGraph and RenderFeature APIs
- Batched 2D/3D forward renderers, cameras, materials, lights and culling
- Rigid-body Physics, colliders, filtering, queries, sensors and ECS sync
- Held/pressed/released Input and mouse state
- Sound playback, volume, looping and listener state
- GameWorld lifecycle sharing the authoritative Application ECS
- Module manifests, dependency resolution and lifecycle hosting

## First-party gameplay modules

Wave 1 provides two optional workspace packages:

- `pymordial-module-gameplay` — semantic input actions/control schemes,
  CharacterMotor, PlayerController and CameraRig
- `pymordial-module-level` — bounded level lifecycle, spawn points, ownership
  cleanup and staged async preparation

```bash
uv sync --all-packages
uv run python -c "import pymordial_gameplay, pymordial_level"
```

Permanent module documentation is under [docs/modules/](docs/modules/).

## Repository layout

```text
packages/core/             Core workspace package (engine systems + built-in backends)
packages/pymordial/       Standard entry point workspace package
packages/providers/       Legacy provider packages (folding into Core)
packages/modules/          Optional first-party modules
tests/                    Core, provider and integration tests
docs/                     Architecture, API references, guides and roadmap
pyproject.toml            Workspace and development configuration
uv.lock                   Shared workspace lockfile
```

For workspace development:

```bash
uv sync --all-packages
uv run pytest
```

## Documentation

- [Architecture overview](docs/architecture/ARCHITECTURE.md)
- [Core Architecture](docs/architecture/CORE_ARCHITECTURE.md)
- [Application API](docs/reference/APPLICATION_API.md)
- [Graphics API](docs/reference/GRAPHICS_API.md)
- [Physics API](docs/reference/PHYSICS_API.md)
- [Core/Module/Provider API](docs/reference/CORE_API.md)
- [Feature placement guide](docs/guides/EXTENDING_PYMORDIAL.md)
- [Provider authoring](docs/guides/PROVIDER_AUTHORING.md)
- [Roadmap](docs/roadmap/README.md)

## Extension placement

- **Core:** universal contract, lifecycle mechanism, or built-in engine/backend.
- **Provider:** alternative/external backend implementation (optional).
- **Module:** optional reusable game capability or policy.
- **Project/Game:** game-specific content and behavior.

Avoid exposing native/backend objects through ordinary Python APIs.

## Development

```bash
uv sync --all-packages
uv run pytest
```

Read the architecture overview and relevant subsystem/API documentation before
broad source inspection.

## License

MIT. See [LICENSE](LICENSE).
