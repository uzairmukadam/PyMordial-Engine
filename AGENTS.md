# Agent instructions for PyMordial Engine

## Read current docs first

Before making changes, read `docs/architecture/CORE_KERNEL.md`, `docs/guides/`,
and `docs/reference/NC1_PUBLIC_API.md`. Code and docs must agree.

## Layer boundaries (never violate)

- **Core → no Module/Project dependencies.** `engine/` must never import
  `modules/`, `projects/`, or `backup/`.
- **Modules → Core only.**
- **Projects → Modules/Core.**

## NC-2 scope

Resources owns CPU resource lifetime; Graphics will later own GPU objects. ECS
owns generic entity/component/transform data — no render/physics/world state.
Use TaskSystem for background work; never mutate live ECS from workers.
Resources and ECS are main-thread-owned for mutation; workers prepare data and
main-thread finalizers install it.

## NC-1 scope

Do not implement future NC stages opportunistically: no ECS, Resources/VFS,
Graphics, Physics, Input, World/Mapping, or Audio. If a change seems to require
one of these, stop and explain why the kernel cannot be built independently.

## Hot paths

Keep the frame loop, fixed update, module dispatch, and main-thread
finalization shallow, predictable, and low-allocation. Resolve Module order
once at startup; cache module references; avoid per-frame reflection.

## Tests

Add tests with every new Core capability. Tests must not require graphics,
SDL, audio, Rapier, game assets, Projects, or backup Modules.

## Backup

`backup/` is reference-only. Never copy backup files wholesale or restore old
APIs merely for compatibility.

## Commits

No automatic Git commits.
