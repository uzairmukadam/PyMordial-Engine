# Project Standard v1

> **Status: `DONE`** — Defines the application/game composition contract for PyMordial Projects.
> Implemented against frozen Core API v1 (`CORE_API_VERSION = 1`).
>
> **Authoritative architecture:** [../reference/ARCHITECTURE_STANDARD.md](../reference/ARCHITECTURE_STANDARD.md).
> This document is the detailed Project checklist; the standard doc defines the
> overall Core/Module/Project/Entity contract.

---

## 1. Ownership Model

```
Project -> Engine        (allowed)
Project -> Module        (allowed)
Module  -> Engine        (allowed)
Engine  -> Module        (FORBIDDEN)
Engine  -> Project       (FORBIDDEN)
Module  -> Project       (FORBIDDEN)
```

A Project is a **game/application** that composes Core + Modules and owns game-specific logic and content. It is the highest ownership layer.

A Project:

- owns application composition
- owns game-specific code
- owns Module selection and Module configuration values
- owns world/map data
- owns Project-specific assets
- owns Project-specific shaders
- owns Project tests
- owns Project documentation

---

## 2. Provisional Project Structure

```
projects/<name>/
    main.py
    project.py
    config.py

    game/
    worlds/
    assets/
    shaders/
    tests/

    README.md
```

Do **NOT** create unused directories blindly. The minimal Project determines the true minimum.

| Directory | Purpose |
|---|---|
| `main.py` | Tiny launcher only |
| `project.py` | Project composition / application setup |
| `config.py` | Project-owned configuration values |
| `game/` | Project-specific behavior / logic |
| `worlds/` | World / map data |
| `assets/` | Content (models, textures, audio) |
| `shaders/` | Project-specific rendering |
| `tests/` | Project tests |
| `README.md` | Project documentation |

Keep the Project root uncluttered.

---

## 3. Project Entrypoint Responsibility

### `main.py`

Tiny launcher only. Parses CLI args, loads `config.py`, constructs `ProjectApp`, and runs.

### `project.py`

Project composition / application setup. Instantiates `ProjectApp`, registers Modules, sets the world builder. Do **NOT** let `project.py` become the entire game.

### `config.py`

Project-owned configuration values. Declares `get_project_config() -> ProjectConfig`.

### `game/`

Project-specific behavior. Reusable behavior belongs in a Module; game-specific behavior stays in the Project.

---

## 4. Project Specialization Rule

Projects may configure, compose, or extend Modules. Game-specific behavior remains in the Project.

| Concern | Location |
|---|---|
| Reusable Player behavior | `modules/player/` |
| Game-specific Player | `projects/my_game/game/player.py` |

Do **NOT** modify a reusable Module merely because one game needs specialized behavior. Inheritance/composition choice remains implementation-specific.

---

## 5. Asset / Code / World Isolation

Project code and content must be clearly separated.

Prefer:

```
game/enemy.py
assets/models/...
assets/textures/...
assets/audio/...
```

Do **NOT** encourage:

```
game/enemy.py
game/enemy.png
game/enemy.obj
```

Do not mandate deep asset categorization beyond actual need.

---

## 6. World Ownership

World/map data lives under:

```
worlds/
```

rather than being mixed into general code. Use existing Core world/mapping infrastructure (`engine.world.base.BaseWorldBuilder`, `engine.world.mapping`). Do **NOT** redesign world format during E0.

---

## 7. Configuration Ownership

Module owns the configuration schema; Project owns the chosen values. Do **NOT** add Project-specific or Module-specific fields to `ProjectConfig`, `RenderConfig`, or `EngineTweaks`.

---

## 8. Test Ownership

Preserve the three-tier philosophy:

| Tier | Location |
|---|---|
| Core | `tests/core/` |
| Module | `modules/<id>/tests/` |
| Project | `projects/<name>/tests/` |

Core tests should not absorb Module behavior tests. Module tests should not require a particular Project unless specifically integration-tested by a Project. Project tests validate composition/game-specific behavior.

---

## 9. Project Git Policy

`projects/` is developer-owned / gitignored. Do **NOT** begin committing large real Projects into the Engine repository.

For automated architecture testing, use minimal test fixtures under the test ownership hierarchy when necessary. Do **NOT** create a second production project repository system.

---

## 10. Project Tooling

`engine/tools/project.py` provides `validate`, `run`, and `create` commands against Project Standard v1. Do **NOT** build the final elaborate project generator yet. Make only changes required so Project tooling does not encode obsolete old structure. The real minimal E0 Project will inform final scaffolding.

---

## 11. Documentation

This document (`docs/guides/PROJECT_STANDARD.md`) and `docs/guides/MODULE_STANDARD.md` together define the Module + Project standards. Keep both concise and developer-oriented.
