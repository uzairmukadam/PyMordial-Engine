# Agent instructions for PyMordial Engine

## Read current docs first

Before making changes, read `docs/architecture/CORE_KERNEL.md`, `docs/guides/`,
and `docs/reference/NC1_PUBLIC_API.md`. Code and docs must agree.

## Layer boundaries (never violate)

- **Core → no Module/Project dependencies.** `engine/` must never import
  `modules/`, `projects/`, or `backup/`.
- **Modules → Core only.**
- **Projects → Modules/Core.**

## NC-4A scope

Physics Core adds a backend-neutral rigid-body physics API with a pure-Python
reference backend (Rapier backend pluggable later). It provides bodies
(static/dynamic/kinematic), colliders (box/sphere/capsule/convex/trimesh),
collision filtering, sensors, collision/sensor events, spatial queries
(raycast/overlap), forces/impulses, fixed-step integration with the NC-1
engine loop, and batch ECS <-> Physics transform synchronization.

Physics owns the simulation world. Core Resources/ECS must not import Physics.
Application owns both and wires physics into the fixed-step lifecycle.

## NC-3 scope

Graphics Core adds a backend-neutral Graphics API with an OpenGL/ModernGL
backend, GPU resource lifecycle, shader system, default 2D/3D renderers,
batching, culling, render targets, offscreen/readback, compute, RenderGraph,
and RenderFeature extension API.

Graphics owns GPU objects. Resources owns CPU resource lifetime. ECS owns
generic entity/component/transform data — no render/physics/world state.
Use TaskSystem for background work; never mutate live ECS from workers.
Resources and ECS are main-thread-owned for mutation; workers prepare data and
main-thread finalizers install it.

Graphics must not import optional Modules. Core must never import Projects.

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
