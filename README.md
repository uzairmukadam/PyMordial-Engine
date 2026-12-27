# PyMordial Core

Python-first engine Core for 2D/3D games and interactive research. Core owns
the engine systems and built-in backends:

- Application lifecycle, fixed/variable loop, events, diagnostics
- ECS with transform storage and hierarchy, scene/prefab serialization
- World ownership, spatial index and async chunk streaming
- Resources/VFS, glTF/PNG/KTX/WAV importers, PAK/Zstandard packaging
- Async tasks with main-thread finalization, progress, priority and IO/CPU pools
- Graphics: OpenGL 4.3 backend, window/presenter, deferred renderer, SSRT/shadows, 2D overlay
- Physics: Rapier3D solver + pure-Python reference backend (bodies, joints, queries, events)
- Audio: pygame mixer backend with buses, streaming music and stereo spatialization
- Input: pygame keyboard/mouse/gamepad backend
- Module hosting and a native-module compatibility seam

## Layout

```text
packages/core/engine/   Core package (engine systems + built-in backends)
tests/                  Core test suite
pyproject.toml          Workspace configuration
uv.lock                 Shared workspace lockfile
```

## Development

```bash
uv sync --all-packages
uv run pytest
```

## License

MIT. See [LICENSE](LICENSE).
