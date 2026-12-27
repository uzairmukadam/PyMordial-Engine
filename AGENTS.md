# Coding-Agent Operating Guide

## Required reading order

Before broad source inspection, read:

1. [README](README.md)
2. [Agent Guide](docs/AGENT_GUIDE.md)
3. The relevant guide under `docs/guides/` (or the API quick reference)
4. The relevant package under `packages/core/engine/`

Inspect only the source files needed for the current task. Stop after sufficient
evidence is available.

## Feature placement

- Core: fundamental contract, lifecycle authority, universal mechanism, or a
  built-in engine/backend implementation.
- Provider: alternative/external backend behind an established Device contract.
- Module: optional reusable game-facing capability or policy.
- Project/Game: game-specific content and behavior.

Keep backend types private behind Device contracts; never expose them through
game-facing APIs. Keep game-specific policy out of Core.

## Dependency boundaries

- External providers implement Core Device contracts and depend on `engine`.
- Core houses built-in backends behind internal Device contracts and
  auto-registers them.
- Core must not import Modules or Projects.
- Modules depend on Core and declared Modules, never on Projects.
- Projects may use Core and Modules.
- Game-facing APIs must never expose backend types; backends stay swappable.

## Implementation rules

- Use existing Device contracts; do not invent parallel abstractions.
- Add imports' direct runtime dependencies to the owning workspace package.
- Built-in backend runtime dependencies are declared by Core; optional Module/Project dependencies stay with their own package.
- Check the relevant pyproject.toml under `packages/` before changing dependencies.
- Resolve provider implementations during initialization/composition.
- Do not perform provider or registry lookup in frame/update hot paths.
- Preserve batching and data-oriented ECS/Physics/Graphics crossings.
- Preserve the authoritative Application ECS and shared Application/GameWorld ECS.
- Preserve TaskSystem worker/main-thread handoff.
- Use main-thread finalization for live ECS, GPU and other thread-affine state.
- Preserve forward 2D/3D, PAK/Zstandard and provider compatibility unless the
  task explicitly requires changing them.

## Validation

- Run the smallest focused test covering the change.
- Then run subsystem/integration tests when relevant.
- Run the complete suite at task completion.
- Add tests for new Core contracts or behavior, not trivial implementation
  details.
- Do not benchmark or optimize unless the task explicitly requests it.

For packaging changes, use the owning package pyproject under `packages/`.
Run `uv lock`, `uv sync --all-packages`, and focused package/import validation
before the complete suite.

Before adding a dependency:

1. Identify the workspace package that directly imports or uses it.
2. Inspect that member's `pyproject.toml`.
3. Add it to the owning package.
4. Do not promote it to Core or the root workspace solely for convenience.
5. Keep direct and transitive dependencies distinct.
6. Consider a workspace package for a substantial first-party Module with an
   independent runtime, native/build or distribution boundary.
7. Do not create a package for trivial organization or a tiny helper.
8. Keep built-in backend types private behind Device contracts; external
   providers depend on `engine`, and Core must not depend on external provider
   packages.

## Investigation and scope

- Read the relevant architecture/API docs before source.
- Do not begin repository-wide audits for focused tasks.
- Do not repeatedly search the same concept after evidence is sufficient.
- Do not perform speculative cleanup outside the requested scope.
- Stop when requirements are satisfied.
- Do not create git commits unless explicitly requested.

## Where to start

Use the `packages/core/engine/` package layout: subsystem contracts and built-in
implementations live together under each subsystem (e.g. `graphics/`, `physics/`,
`audio/`, `input/`, `resources/`, `world/`, `runtime/`, `ecs/`, `tasks/`).
