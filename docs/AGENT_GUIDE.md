# Agent Guide — Working on PyMordial Core

Short operating rules for AI coding agents and contributors.

## Read first

1. `README.md`
2. The relevant subsystem under `packages/core/engine/`
3. The relevant guide in `docs/guides/`

Inspect only the source needed for the task. Stop once you have sufficient
evidence.

## Architecture rules (non-negotiable)

- `engine` Core contains the contracts **and** built-in backends behind
  `Device` seams. Game-facing APIs must never expose backend types.
- Keep backend objects private to their module (`engine/graphics/opengl`,
  `engine/physics/rapier`, `engine/physics/reference`, `engine/audio/mixer`,
  `engine/input/pygame`, `engine/graphics/window`).
- Do not add cross-subsystem imports casually:
  - Resources/ECS must not import Graphics/Physics.
  - Core must not import Modules or Projects.
  - Application wires subsystems together.
- Follow existing Device contracts; never invent parallel abstractions.
- Resolve backend implementations at initialization/composition time. Never
  perform provider/registry lookup in per-frame hot paths.
- ECS, GPU and other thread-affine state is main-thread owned. Workers prepare
  data and use `TaskSystem.finalize_on_main` / `on_complete` for mutation.

## Performance rules

- Keep Python orchestration shallow; batch native/GPU/ECS crossings.
- No per-frame allocation in `on_fixed_update` / `on_update` / render hooks:
  preallocate arrays, reuse scratch containers, use NumPy `out=`.
- Module hooks are cached by `ModuleHost` (`fixed_hooks` / `update_hooks`);
  don't reintroduce per-tick `getattr` probing.
- Event bus, task submission and finalization have explicit thread/queue rules;
  preserve them.

## Packaging / dependencies

- Runtime dependencies belong to `packages/core/pyproject.toml`.
  Current direct deps: `numpy`, `zstandard`, `moderngl`, `pygame-ce`, `rapier3d`.
- Do not add dependencies to the root workspace for convenience.
- New substantial features should respect the subsystem boundaries above.

## Validation

- Run the smallest focused test covering the change, then the full suite.
- `pytest` is the gate; add/update tests for new Core contracts and behavior
  (not trivial implementation details).
- Do not benchmark or optimize unless requested.

```bash
.venv\Scripts\python.exe -m pytest
```

## Where things live

| Area | Location |
|---|---|
| Application / loop / modules / loading | `engine/runtime/` |
| ECS / hierarchy | `engine/ecs/` |
| Resources / VFS / importers / PAK | `engine/resources/` |
| Tasks | `engine/tasks/` |
| Shared services | `engine/shared/` |
| Graphics contract + renderer + backends + window | `engine/graphics/` (`opengl/`, `renderer/`, `window/`) |
| Physics | `engine/physics/` (`rapier/`, `reference/`) |
| Audio | `engine/audio/` (`mixer/`) |
| Input | `engine/input/` (`pygame/`) |
| World / scenes / streaming / spatial | `engine/world/` |

## Common pitfalls

- Do not mutate live ECS/GPU state from worker threads.
- Do not expose `moderngl`, `rapier3d`, `pygame` objects or handles outside their
  backend modules.
- Handles (body/collider/joint/buffer/texture/etc.) fail safely after
  destruction; never resurrect them.
- Preserve deterministic frame phases: input poll → ECS→Physics → fixed module
  updates → Physics step → Physics→ECS → variable module updates → task
  finalization → events → input end → world/audio → `on_render` → `on_frame_end`.
- Keep shutdown deterministic (graphics before backends; world before physics;
  resources before tasks; modules detached last).
