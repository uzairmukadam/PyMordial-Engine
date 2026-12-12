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

## Current status: NC-2 — Data Foundation (implemented)

The repository currently implements **NC-1 — Core Kernel** and **NC-2 — Data
Foundation**, the first two stages of the reconstruction.

### Current (implemented)

Everything in NC-1, plus:

- Resources / VFS: normalized virtual identity, directory mounts, generic
  loaders, sync + async (TaskSystem-based) loading, main-thread finalization,
  handles/states, cancellation, unload/reload, runtime-generated resources
- ECS: generational entity handles, sparse/dense allocation, generic component
  storage, queries, contiguous Transform storage with batch access
- CPU mesh and texture representations (no GPU objects)

### Planned (not yet implemented)

- NC-3 — Graphics Core: 2D + 3D + batching + rendering extension API
- NC-4 — Game Core Services: Physics + Input + World/Mapping + Audio
- NC-5 — Optimize + Validate + Freeze

No rendering, GPU objects, physics, input, mapping/world, or audio exists yet.
Those belong to later stages.

## Repository structure (after NC-1)

```
PyMordial-Engine/
├── engine/              # Core kernel (NC-1 + NC-2)
│   ├── __init__.py
│   ├── runtime/         # Application, loop, modules, manifest
│   ├── shared/          # Events, config, logging, time, diagnostics
│   ├── tasks/           # Task system
│   ├── resources/       # VFS, identity, manager, handles, CPU mesh/texture
│   └── ecs/             # Entity, components, transforms, world
├── tests/               # shared, runtime, tasks, resources, ecs, integration, benchmarks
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