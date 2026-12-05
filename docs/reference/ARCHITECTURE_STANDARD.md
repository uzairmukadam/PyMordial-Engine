# PyMordial Architecture Standard

> **Status: `DONE`** — The authoritative architecture contract for PyMordial.
> This is the single source of truth for Core / Module / Project / Entity
> ownership. It describes what is **actually implemented** today, not future
> plans. For subsystem internals see [ARCHITECTURE.md](./ARCHITECTURE.md) and
> [CORE_ARCHITECTURE.md](./CORE_ARCHITECTURE.md); for the module/project
> checklists see [../guides/MODULE_STANDARD.md](../guides/MODULE_STANDARD.md)
> and [../guides/PROJECT_STANDARD.md](../guides/PROJECT_STANDARD.md).

---

## 1. The Four Layers

PyMordial has four architectural layers. Dependencies only ever point **down**.

```text
        PROJECTS            assemble modules + project systems + data into a game
           ^
           |
        MODULES             reusable capabilities built on Core
           ^
           |
          CORE              engine mechanisms (ECS, gfx, input, world, app host)

        ENTITIES / SCENE DATA   describe instances; configure capabilities
```

Entities/scene data are **not** a layer above Projects. They are data that
declared by a Project (or Module) that describes *instances* in the world and
*configures* capabilities supplied by Core/Modules/Project systems.

---

## 2. Core Responsibility

**Core provides mechanisms.** Core is the lean, self-sufficient engine
foundation that boots and runs with **zero Modules and zero Projects**.

Core owns:

- application/runtime foundations (`engine/app`: `ProjectApp`, `ProjectConfig`,
  `ProjectModule`, module registry/host/manifest, validator)
- ECS primitives (`engine/core/ecs.py`)
- graphics/rendering foundations (`engine/gfx`)
- input infrastructure (`engine/input`)
- world representation/loading primitives (`engine/world`: `BaseWorldBuilder`,
  `engine/world/mapping` schema, sector, entity-node, prefab, trigger, script)
- camera *state* primitives (`engine/camera`: `VirtualCamera`,
  `CameraManager`) — Core can **consume/view** camera state
- low-level physics integration (`engine/physics`)
- configuration/service infrastructure, events, logging, time, audio, UI, debug

**Core must NOT contain gameplay behavior.** Fly-camera movement, player
controllers, atmosphere behavior, water, combat, inventory, abilities, and game
rules are **not** Core, even if every project uses them.

> **REQUIRED:** Core must never import `modules/` or `projects/`.
> Enforced by `tests/core/test_module_standard.py`.

---

## 3. Module Responsibility

**Modules provide reusable capabilities built on Core.** A Module is a
self-contained, portable capability package.

A Module may own: Python code, native code/bindings, shaders, internal data,
module-local assets, configuration/schema, tests, and documentation. It does
**not** need to contain every category — keep small modules small.

A Module:

- consumes **public Core APIs only**
- may depend on another Module's **public API** when declared in its manifest
- never depends on a Project
- owns its implementation, configuration, shaders, resources, native code,
  tests, and documentation

The Module directory is the portability unit. See
[MODULE_STANDARD.md](../guides/MODULE_STANDARD.md) for the full contract.

---

## 4. Project Responsibility

**Projects assemble modules, project-specific systems, configuration, assets,
scenes, and game logic into a game/application.** A Project is the highest
ownership layer.

A Project may contain: entry/bootstrap code, project configuration,
scenes/maps/entity data, project assets, game-specific code, game-specific
systems, module selection/configuration, project-specific extensions, and tests.

A Project:

- owns application composition
- owns game-specific code and content
- owns Module selection and Module configuration **values**
- owns world/map data and Project assets
- never requires modifying Core to implement ordinary game behavior
- never duplicates reusable Module implementation

See [PROJECT_STANDARD.md](../guides/PROJECT_STANDARD.md) for the full contract.

---

## 5. Capability vs Instance (the key distinction)

**Do not treat "module" and "entity" as mutually exclusive.** They operate at
different levels.

| Concept | Meaning | Example |
|---|---|---|
| **Capability** | reusable behavior/integration supplied by a Module or Project system | the camera *module* (fly-camera behavior) |
| **Instance** | a particular thing existing in a scene | a camera *entity* in the scene |

The entity does **not** own or implement the reusable subsystem. Instead:

```text
scene/entity data  declares WHAT exists and its configuration
module/project runtime  supplies HOW that capability behaves
```

This distinction is preserved everywhere. High-level reusable behavior is
**never** pushed back into Core to satisfy an entity.

---

## 6. Module Public API Conventions

The Module package root is the normal Python public API. Consumers prefer:

```python
from modules.camera import FlyCamera, FlyCameraConfig, MODULE_MANIFEST
```

**NOT** private internal paths:

```python
from modules.camera.module import FlyCamera   # forbidden in projects
```

Each Module package declares `__all__` in its `__init__.py` to communicate its
supported exports.

> **REQUIRED:** Projects must not import module internals
> (`modules.<name>.<internal>`). Enforced by
> `tests/core/test_module_standard.py`.

Do **not** build a second dynamic service API for ordinary Python consumption.
`ModuleHost` manages lifecycle/compatibility; Python imports provide normal
source-level API consumption.

---

## 7. Module-to-Module Dependency Rules

Modules may consume another Module through its **public package API** when the
dependency is intentional and declared in the manifest:

```python
from modules.actors import Actor
```

A required dependency must **also** be declared in the manifest
(`ModuleDependency`). Missing required dependencies fail clearly during
validation/load. No hidden dependencies.

Allowed: `Module -> Module (declared dependency)`.
Forbidden: `Module -> Project`.

Do **not** build a sophisticated dependency solver. The existing
`ModuleRegistry`/`ModuleHost` already provides deterministic ordering,
cycle/missing-dependency diagnostics, and clean rollback — reuse it.

---

## 8. Project-Local Systems / Modules

General rule:

- reusable across unrelated games → engine reusable module ecosystem (`modules/`)
- specific to one game → that Project (`projects/<name>/game/`)

Project-specific functionality may follow the same conceptual module/API
conventions where useful, but it lives in **project space**, not the global
`modules/` directory. Do **not** force every project system into `modules/`
merely for consistent imports, and do **not** invent a separate architecture
for project systems.

One conceptual module contract, different ownership:

```text
reusable module            -> modules/<id>/
game-specific module/system -> projects/<name>/game/
```

---

## 9. Scene / ECS Integration (entity-backed capabilities)

Scene data can express things whose behavior comes from modules **without**
putting the implementation in the scene file or Core.

The integration pattern uses the **existing** ECS/mapping infrastructure:

```text
scene data (JSON)
    |
    v
EntityDef + properties (existing engine.world.mapping.schema)
    |
    v
capability handler (registered by Project or Module)
    |
    v
module/project implementation
```

An entity declares a capability via a `properties.capability` tag. The Project
(or a Module) resolves that tag to a handler and lets the handler configure the
runtime from the entity's data.

```json
{
  "id": "main_camera",
  "transform": { "position": [0, 3, 8] },
  "properties": { "capability": "camera", "camera_name": "main", "fov": 60.0 }
}
```

> **REQUIRED:** Use the existing `engine.world.mapping` schema/loader. Do **not**
> create a second scene format, a parallel ECS, or a universal abstraction layer.

---

## 10. Lifecycle / Registration Rules (as implemented)

- **Module registration:** `ModuleRegistry.register(id, factory, manifest=...)`.
- **Module attach:** `ProjectApp.load_modules(registry)` → `ModuleHost.attach_all`
  attaches in dependency order and rolls back cleanly on failure.
- **Module lifecycle hooks** (`engine.app.module.ProjectModule`):
  `on_attach`, `on_fixed_update`, `on_update`, `on_ui`, `on_event`, `on_detach`.
- **Manifest:** `engine.app.module_manifest.ModuleManifest` (side-effect free;
  validated before any GPU/window allocation).
- **Scene activation:** `SectorInstance.activate(app)` instantiates entities via
  `MapEntityNode.spawn` into ECS + Rapier; `MapManager.register_sector` wires
  triggers/scripts/streaming.

These are the mechanisms that **actually exist**. Do not document or invent
lifecycle systems that are not implemented.

---

## 11. Asset / Resource Ownership

- Module-owned resources resolve relative to **Module ownership** (never caller
  CWD, Project root, or repo-root hacks).
- Project-owned resources resolve via the Project's declared root
  (`ProjectConfig.project_root` + `ProjectApp.resolve_project_path`).
- Reuse existing explicit path mechanisms (`engine.gfx.shader_utils.load_shader`,
  `ProjectApp.resolve_project_path`). Do **not** introduce a new URI/VFS
  architecture unless implementation proves it is needed.

---

## 12. Native-Module Compatibility

The architecture does **not** assume every module is Python. A Module may
contain `native/` (C/C++/Rust + bindings). Python remains the convenient
integration/API layer.

- Native implementation belongs inside Module ownership (`modules/<id>/native/`).
- Expensive work crosses the Python/native boundary coarsely.
- Implementation language is normally private to the Module.
- Projects consume the Module public API, not native internals.

Do **not** design a universal C ABI speculatively. The first genuinely
native-demanding Module will drive concrete native Core interface requirements.

---

## 13. Dependency Direction (enforced)

```text
Core
  ^
  |
Modules
  ^
  |
Projects
```

| Rule | Status |
|---|---|
| Core must never depend on a Project | REQUIRED (tested) |
| Core should not depend on optional high-level Modules | REQUIRED (tested) |
| Module may depend on documented Core APIs | allowed |
| Module may depend on another Module's public API when necessary | allowed (declared) |
| Project may use Core and Modules | allowed |
| Project-specific code must not leak into Core/Module implementations | REQUIRED |
| Scene/entity data may reference capability identifiers/config, not engine internals | REQUIRED |

---

## 14. Minimal Recommended Module Structure

```text
modules/<id>/
    __init__.py        # public API exports via __all__
    module.py          # Module class (ProjectModule subclass or role contract)
    manifest.py        # MODULE_MANIFEST (a ModuleManifest)
    <implementation>.py
    config.py          OPTIONAL  # module-owned config schema
    shaders/           OPTIONAL
    assets/            OPTIONAL
    native/            OPTIONAL
    tests/
    README.md
```

Do **not** create optional directories when unused.

---

## 15. Minimal Recommended Project Structure

```text
projects/<name>/
    main.py            # tiny launcher only
    project.py         # composition / application setup
    config.py          # project-owned configuration values
    game/              # project-specific behavior / logic
    worlds/            # world / map / scene data
    assets/            # content (models, textures, audio)
    shaders/           # project-specific rendering (optional)
    tests/
    README.md
```

Launch with `python -m projects.<name>.main` (package-relative imports resolve
correctly). `python -m engine.tools.project run --project <name>` does this for
you.

---

## 16. Reference Implementation: the Camera

The camera demonstrates the full architecture:

| Layer | Camera responsibility |
|---|---|
| **Core** | `VirtualCamera` + `CameraManager` (camera *state* primitives); the renderer consumes camera state |
| **Camera Module** (`modules/camera/`) | reusable fly-camera *behavior* (input bindings, movement, mouse look) |
| **Project** (`projects/minimal/`) | decides it wants a camera; maps the `camera` capability to a `VirtualCamera`; configures the module |
| **Scene data** (`worlds/minimal_scene.json`) | declares the camera *instance* (`properties.capability = "camera"`) |

The camera implementation does **not** migrate back into Core simply because the
renderer needs camera state. Core's ability to *consume* camera state is
distinct from a module/project deciding how a camera *entity* behaves.

---

## 17. Required vs Optional

**REQUIRED (enforced by tests):**

- Core never imports `modules/` or `projects/`
- Modules never import `projects/`
- Module packages declare `__all__`
- Projects do not import module internals
- Scene entities can carry a `properties.capability` tag (entity/module pattern)

**OPTIONAL CONVENTION:**

- exact internal file names within a module (`module.py`, `manifest.py`)
- optional module subdirectories (`shaders/`, `assets/`, `native/`)
- project `shaders/` directory
- capability handler naming/registration style (Projects choose their own map)
