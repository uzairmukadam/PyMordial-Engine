# Module Standard v1

> **Status: `DONE`** — Defines the portable, reusable capability package contract for PyMordial Modules.
> Implemented against frozen Core API v1 (`CORE_API_VERSION = 1`).
>
> **Authoritative architecture:** [../reference/ARCHITECTURE_STANDARD.md](../reference/ARCHITECTURE_STANDARD.md).
> This document is the detailed Module checklist; the standard doc defines the
> overall Core/Module/Project/Entity contract.

---

## 1. Ownership Model

```
Module  -> Engine        (allowed: consumes public Core APIs)
Module  -> Module        (allowed: declared dependency on another Module)
Engine  -> Module        (FORBIDDEN)
Engine  -> Project       (FORBIDDEN)
Module  -> Project       (FORBIDDEN)
```

A Module is a **self-contained, portable, reusable capability package**. It:

- consumes public Core APIs only
- may depend explicitly on other Modules
- never depends on a Project
- owns its implementation, configuration, shaders, resources, native code, tests, and documentation

The Module directory is the portability unit.

---

## 2. Language-Neutral Implementation Policy

A Module may internally use Python, C, C++, Rust, GLSL/GPU compute, or combinations of these.

Do **NOT** define `Module == Python implementation`. The consumer should not normally care whether the implementation is Python or native:

```python
from modules.camera import FlyCamera
# A future native-backed Module should remain similarly consumable:
# from modules.ragdoll import Ragdoll
```

Python remains the preferred orchestration/public-facing interface for ordinary PyMordial Projects.

### Native Module Principles

- Native implementation belongs inside Module ownership (`modules/<id>/native/`).
- Expensive work crosses Python/native boundaries coarsely; prefer bulk data/handles over per-object chatter.
- Python orchestrates; it does not drive native inner loops.
- Implementation language is normally private to the Module.
- Projects consume the Module public API, not native internals.

Do **NOT** design a universal C ABI or expose internal Engine pointers speculatively. The first genuinely native-demanding Module will later drive concrete native Core interface requirements.

---

## 3. Canonical Module Structure

```
modules/<id>/
    __init__.py
    module.py
    manifest.py
    <implementation>.py

    config.py          OPTIONAL
    shaders/           OPTIONAL
    assets/            OPTIONAL
    native/            OPTIONAL
    tests/
    README.md
```

Do **NOT** create optional directories when unused. Keep simple Modules simple.

| File | Purpose |
|---|---|
| `__init__.py` | Package root; public API exports via `__all__` |
| `module.py` | Module class (subclass of `engine.app.module.ProjectModule` or a role contract) |
| `manifest.py` | Declares `MODULE_MANIFEST` (a `ModuleManifest`) |
| `<implementation>.py` | Module implementation |
| `config.py` | Module-owned configuration schema (optional) |
| `shaders/` | Module-owned GLSL shaders (optional) |
| `assets/` | Module-owned resources (optional) |
| `native/` | Module-owned native code (optional) |
| `tests/` | Module tests |
| `README.md` | Module documentation |

---

## 4. Public Module API

The Module package root is the normal Python public API. Consumers should prefer:

```python
from modules.camera import FlyCamera
```

NOT:

```python
from modules.camera.fly_camera.internal.foo import FlyCamera
```

Use `__init__.py` and `__all__` to communicate supported exports where useful.

Do **NOT** build a second dynamic service API for ordinary Python consumption. `ModuleHost` manages lifecycle/compatibility; Python imports provide normal source-level API consumption.

---

## 5. Manifest / Compatibility Rules

Reuse the existing `engine.app.module_manifest.ModuleManifest`. Do **NOT** build another manifest system.

A manifest must represent:

| Concept | Manifest field | Notes |
|---|---|---|
| Stable module ID | `id` | Lowercase dotted segments, e.g. `pymordial.atmosphere` |
| Version | `version` | `MAJOR.MINOR.PATCH` |
| Core API compatibility | `api_version` | Defaults to `MODULE_API_VERSION`; major must match engine |
| Role/type | `role` | `GAMEPLAY`, `RENDER_FEATURE`, or `TOOL` |
| Entry point | `entry` | `module.path:ClassName` |
| Required Module dependencies | `dependencies` | Declared `ModuleDependency` entries |
| Capabilities | `capabilities` | Free-form capability tags |
| Config schema | `config_schema` | Declarative description of tunables |

Do **NOT** introduce elaborate semantic dependency solving. If compatibility support needs a minimal addition to `ModuleManifest`, make only that addition.

Validation is side-effect free: `validate_manifest()` never imports or executes module code.

---

## 6. Module-to-Module Dependencies

Modules may consume another Module through its public package API:

```python
from modules.actors import Actor
```

A required dependency must **also** be declared in the manifest:

- Manifest: lifecycle / dependency validation
- Python import: actual public API consumption

Missing required dependencies fail clearly during Module validation/load. No hidden dependencies.

Allowed:

```
Module -> Module (declared dependency)
```

Forbidden:

```
Module -> Project
```

---

## 7. Resource Ownership

Module-owned directories (`shaders/`, `assets/`, `native/`, data/config) must resolve relative to Module ownership.

Do **NOT** rely on:

- caller CWD
- Project root
- repository root hacks
- another Module's private path

Reuse existing explicit external shader/resource path mechanisms (`engine.gfx.shader_utils.load_shader` / `expand_includes`). Do **NOT** introduce a new URI/VFS architecture unless implementation proves it is needed.

---

## 8. Configuration Ownership

Module owns the configuration schema; Project owns the chosen values.

Example concept:

```python
# Module:
class FlyCameraConfig: ...

# Project:
FlyCameraConfig(speed=..., sensitivity=...)
```

Do **NOT** add Module-specific fields to `ProjectConfig`, `RenderConfig`, or `EngineTweaks`.

---

## 9. Native-Capable Module Policy

A Module may contain `native/`. The first genuinely native-demanding Module will later drive concrete native Core interface requirements. Until then, no native ABI is defined.

---

## 10. Portability Rule

A Module should be portable as one coherent directory/package:

- Pure Python: copy module → compatible Core → works
- Native-backed: copy module → source/build metadata and/or compatible binary included → documented prerequisites → works after declared setup/build requirements

Never require:

- copy Module + manually copy native files elsewhere + manually copy shaders elsewhere + edit Core

---

## 11. Core Change Rule

CORE API v1 is frozen by default. If implementation appears to require a Core change:

1. STOP before editing Core.
2. Identify the missing capability.
3. Express it without Module/Project-specific terminology.
4. Determine if it is genuinely generic.
5. Verify existing Core APIs do not already provide it.
6. Only then add the smallest generic capability.
7. Add Core-level tests.
8. Document any public API impact.

Never add feature-specific convenience APIs to Core.

---

## 12. Test Ownership

Module tests live under:

```
modules/<id>/tests/
```

Core tests should not absorb Module behavior tests. Module tests should not require a particular Project unless specifically integration-tested by a Project.

---

## 13. Zero-Module Operation

Core operates correctly with zero production Modules loaded. `CORE_API_VERSION = 1` remains valid with no Modules present.
