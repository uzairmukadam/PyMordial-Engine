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

## Current status: NC-4A — Physics Core (implemented)

The repository currently implements **NC-1 — Core Kernel**, **NC-2 — Data
Foundation**, **NC-3 — Graphics Core**, and **NC-4A — Physics Core**, the first
four stages of the reconstruction.

### Current (implemented)

Everything in NC-1, NC-2, and NC-3, plus:

- Physics Core: backend-neutral Physics API with a pure-Python reference backend (Rapier backend pluggable later)
- Rigid bodies: static, dynamic, kinematic
- Colliders: box, sphere, capsule, convex hull, triangle mesh
- Collision filtering (layers/mask), sensors
- Collision start/stop and sensor start/stop events
- Spatial queries: raycast, point overlap, shape overlap
- Forces, impulses, velocity, damping, gravity scale, sleep/wake, CCD config
- Fixed-step integration with the NC-1 engine loop
- Batch ECS <-> Physics transform synchronization (transform ownership by body type)
- Deterministic lifecycle and shutdown

### Planned (not yet implemented)

- NC-4B — Input
- NC-4C — World
- NC-4D — Audio
- NC-5 — Optimize + Validate + Freeze

No input, world/mapping, or audio exists yet. Those belong to later stages.

## Repository structure (after NC-1)

```
PyMordial-Engine/
├── engine/              # Core kernel (NC-1 + NC-2 + NC-3 + NC-4A)
│   ├── __init__.py
│   ├── runtime/         # Application, loop, modules, manifest
│   ├── shared/          # Events, config, logging, time, diagnostics
│   ├── tasks/           # Task system
│   ├── resources/       # VFS, identity, manager, handles, CPU mesh/texture
│   ├── ecs/             # Entity, components, transforms, world
│   ├── graphics/        # Graphics Core: API, device, backend, renderers, shaders
│   └── physics/         # Physics Core: API, device, backend, ECS sync
├── tests/               # shared, runtime, tasks, resources, ecs, graphics, physics, integration, benchmarks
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