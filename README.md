# PyMordial Core

Python-first engine Core for 2D/3D games and interactive research. Core owns the
engine systems and built-in backend implementations behind swappable `Device`
contracts, so a game can be built from Core alone.

## Systems

- **Runtime** — `Application` lifecycle, fixed-accumulator `EngineLoop`, events,
  config, logging, diagnostics
- **ECS / World** — entities, components, dense transforms, transform
  hierarchy, scene/prefab serialization, spawn points, spatial index
- **Resources** — resource identity/VFS, async loading, glTF/GLB meshes,
  PNG/KTX textures, WAV/OGG audio, scene files, PAK + Zstandard packaging
- **Tasks** — background workers with main-thread finalization, completion
  callbacks, progress, priority and separate CPU/IO pools
- **Graphics** — OpenGL 4.3 backend, window/presenter + display scaling, deferred
  renderer (G-buffer, shadows, SSRT transparency/refraction, volumetrics), 2D overlay/UI
- **Physics** — Rapier3D solver + pure-Python reference backend; rigid bodies,
  colliders, joints, queries, contact events, ECS sync
- **Audio** — pygame mixer backend with buses, streaming music, stereo spatialization
- **Input** — pygame keyboard/mouse/gamepad backend
- **Modules / Native seam** — module manifests, dependency resolution and
  lifecycle hosting; native-module ABI placeholder

## Quick start

```python
import engine

app = engine.Application(engine.AppConfig(name="my-game", headless=False))

graphics = app.start_graphics(width=1280, height=720)
physics = app.start_physics()
input_device = app.start_input()
audio = app.start_audio()
app.start_world()

app.start()
app.step(frame_time=1.0 / 60.0)
app.shutdown()
```

Develop against an injected device by passing it to `start_*()` or the service
constructor. Built-in backends are used by default.

### Display scaling

```python
graphics.set_resolution(2560, 1440)               # window/display resolution
graphics.set_main_resolution(1920, 1080, 0.75)    # render 1440x810, present scaled
graphics.set_render_scale(1.0)                    # back to 1920x1080 internal
graphics.set_output_refresh_rate(144)
graphics.set_vsync(True)
```

## Documentation

Start at [docs/README.md](docs/README.md):

- [Developer Guide](docs/guides/DEVELOPER_GUIDE.md) — building a game with Core
- [Module Authoring](docs/guides/MODULE_AUTHORING.md) — manifests, lifecycle, native seam
- [Game Project Guide](docs/guides/GAME_PROJECT_GUIDE.md) — project structure & wiring
- [Resources & Async](docs/guides/RESOURCES_AND_ASYNC.md) — VFS, importers, tasks, loading
- [Graphics & World](docs/guides/GRAPHICS_AND_WORLD.md) — display, renderer, scenes, streaming
- [Core API Quick Reference](docs/reference/CORE_API.md)
- [Agent Guide](docs/AGENT_GUIDE.md)

## Layout

```text
packages/core/engine/   Core package (engine systems + built-in backends)
  audio/  ecs/  graphics/  input/  physics/  resources/  runtime/  shared/  tasks/  world/
tests/                  Core test suite
pyproject.toml          Workspace configuration
uv.lock                 Workspace lockfile
```

## Development

```bash
uv sync --all-packages
uv run pytest
```

Without `uv`, the prebuilt virtualenv works directly:

```bash
.venv\Scripts\python.exe -m pytest
```

## License

MIT. See [LICENSE](LICENSE).
