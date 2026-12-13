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

## Current status: NC-3 — Graphics Core (implemented)

The repository currently implements **NC-1 — Core Kernel**, **NC-2 — Data
Foundation**, and **NC-3 — Graphics Core**, the first three stages of the
reconstruction.

### Current (implemented)

Everything in NC-1 and NC-2, plus:

- Graphics Core: backend-neutral Graphics API with OpenGL/ModernGL backend
- GPU resource lifecycle: buffers, textures, samplers, shaders, render targets, meshes
- CPU -> GPU conversion: NC-2 CpuMesh/CpuTexture to GPU handles
- Shader system: GLSL, includes, namespace separation (Core/Module/Project), generated shaders
- Materials, cameras, lights
- Default batched forward 3D renderer and batched 2D sprite renderer
- Frustum culling, render targets, offscreen rendering, readback
- Compute shaders
- RenderGraph + RenderFeature extension API
- Resource -> GPU finalization integration (main-thread upload)

### Planned (not yet implemented)

- NC-4 — Game Core Services: Physics + Input + World/Mapping + Audio
- NC-5 — Optimize + Validate + Freeze

No physics, input, mapping/world, or audio exists yet. Those belong to later
stages.

## Repository structure (after NC-1)

```
PyMordial-Engine/
├── engine/              # Core kernel (NC-1 + NC-2 + NC-3)
│   ├── __init__.py
│   ├── runtime/         # Application, loop, modules, manifest
│   ├── shared/          # Events, config, logging, time, diagnostics
│   ├── tasks/           # Task system
│   ├── resources/       # VFS, identity, manager, handles, CPU mesh/texture
│   ├── ecs/             # Entity, components, transforms, world
│   └── graphics/        # Graphics Core: API, device, backend, renderers, shaders
├── tests/               # shared, runtime, tasks, resources, ecs, graphics, integration, benchmarks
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