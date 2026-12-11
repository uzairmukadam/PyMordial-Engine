# PyMordial

A Python-first game and simulation engine.

PyMordial is a **game engine first**. It provides high-level APIs for graphics,
ECS, resources, tasks, physics, input, world/mapping, and audio — built around
a small, shallow Core with reusable Modules layered on top.

## Design goals

- **Core → Modules → Projects**: Projects may call Core directly. Modules depend
  only on Core. Core never imports Modules or Projects.
- **Python-first**: accessible, idiomatic Python with optional native
  performance Modules for performance-critical subsystems.
- **Shallow hot paths**: frame loop, fixed update, module dispatch, and
  main-thread finalization are shallow, predictable, and low-allocation.
- **Explicit lifecycle**: deterministic start, step, run, stop, and shutdown.

## Current status: NC-1 — Core Kernel (implemented)

The repository currently implements **NC-1 — Core Kernel**, the first stage of
the reconstruction. It contains a small but real engine kernel capable of:

1. starting cleanly
2. running fixed and variable update cycles
3. attaching Modules
4. resolving Module dependencies
5. dispatching lifecycle callbacks
6. processing generic events
7. managing configuration
8. logging
9. managing time
10. collecting lightweight profiling/diagnostic data
11. running background tasks
12. returning task results/failures
13. supporting cooperative cancellation
14. finalizing thread-affine work on the main thread
15. shutting down deterministically

### Current (implemented)

- Application composition root (`engine.Application`)
- Fixed-accumulator engine loop (`engine.EngineLoop`)
- Module base contract, manifest, registry, and host
- Generic event system (`EventBus`)
- Typed config/CVar system
- Structured logger (`Logger`)
- Time system (`Time`, `Stopwatch`)
- Lightweight diagnostics/profiling (`Diagnostics`)
- Background task system (`TaskSystem`) with main-thread finalization and
  cooperative cancellation

### Planned (not yet implemented)

- NC-2 — Data Foundation: Resources/VFS + ECS
- NC-3 — Graphics Core: 2D + 3D + batching + rendering extension API
- NC-4 — Game Core Services: Physics + Input + World/Mapping + Audio
- NC-5 — Optimize + Validate + Freeze

No rendering, ECS, resources, physics, input, mapping, or audio exists yet.
Those belong to later stages.

## Repository structure (after NC-1)

```
PyMordial-Engine/
├── engine/              # Core kernel (NC-1)
│   ├── __init__.py
│   ├── runtime/         # Application, loop, modules, manifest
│   ├── shared/          # Events, config, logging, time, diagnostics
│   └── tasks/           # Task system
├── tests/               # shared, runtime, tasks, integration
├── docs/                # architecture, guides, reference
├── backup/              # Reference implementation (do not restore)
├── pyproject.toml
└── README.md
```

`backup/` contains the previous PyMordial implementation and is reference-only.
It is not part of the shipped engine architecture and must not be restored.

## Development / test commands

```bash
# Create and activate a virtual environment (Python 3.11+)
python -m venv .venv
# Windows:
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

# Install in editable mode with dev tools
pip install -e .[dev]

# Run the test suite
python -m pytest tests/

# Import smoke test (side-effect free: no threads, no files, no app start)
python -c "import engine; print(engine.ENGINE_API_VERSION)"
```

## License

PyMordial is open-source software released under the [MIT License](LICENSE).