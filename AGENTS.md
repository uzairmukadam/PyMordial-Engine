# AGENTS.md: Antigravity & AI Pair Programming Rules for PyMordial Engine

This repository contains **PyMordial Engine**, a high-performance 3D engine in Python, ModernGL, Rapier, and PyGame-CE, along with independent game projects in `projects/`.

## Key Architectural Principles

1. **Engine vs. Game Project Separation**:
   - `engine/`: Core engine systems only (Graphics, Physics, ECS, Audio, VFS, Tools, App host). Do NOT write game-specific features or scripts here.
   - `engine/modules/<module_name>/`: Official reusable engine capabilities (e.g. `engine/modules/atmosphere/`). Each declares a `MODULE_MANIFEST` and is toggled from `ProjectConfig`, never by editing `pipeline.py`.
   - `projects/<project_name>/`: Self-contained game projects (e.g. `projects/reference_game/`).
   - `projects/<project_name>/modules/<module_name>/`: Portable, reusable gameplay modules implementing `ProjectModule`.
2. **Zero-Allocation Inner Loop**:
   - Never allocate lists, dicts, sets, or NumPy arrays inside `on_fixed_update`, `on_update`, or `on_render`.
   - Pre-allocate scratch vectors and matrices during initialization; use NumPy `out=` parameters.
3. **Physics / Tick Decoupling**:
   - Physics and kinematic movements occur strictly in `on_fixed_update(app, dt)` at constant dt.
   - Interpolation alpha is used for smooth rendering in `on_render(alpha)`.
4. **Dual-Target Packaging**:
   - `python -m engine.tools.packager --project <name> --target [pyinstaller|nuitka] --release`
   - Release builds strip `debug_overlay` and tree-shake unused modules into zero-copy `game.pak`.
5. **Engine Lightness & Sacred Debug Subsystem**:
   - The engine is intentionally kept light to provide only core foundational primitives without interfering with game design.
   - Game projects must **NEVER** override, intercept, or swallow reserved engine debug hotkeys (`F1`: System Monitor/Profiler, `F2`: Engine Graphics & G-Buffer Tweaks, `F3`: Game Tweaks).
   - Game-specific camera toggles, gameplay abilities, or HUD actions must use standard gameplay keys (`V`, `C`, `Tab`, `F10`) and never capture `F1-F3`.
   - The central debug subsystem (`DebugMenu`, `DebugDraw`, `SystemMonitor`, `EngineTweaks`) must always remain functional in developer builds, being stripped only in final release packaging (`--release`).
6. **Responsive UI Canvas Scaling ($1280 \times 720$)**:
   - All UI screens (`UIScreen`), cards, widgets, and layouts are authored strictly in the reference coordinate system ($1280 \times 720$).
   - Never hardcode physical window pixel positions into widget layouts. The engine `UIManager` and `UIRenderer` scale and letterbox proportionally with 100% pixel-accurate hit-testing across any resolution ($720\text{p}, 900\text{p}, 1080\text{p}, 1440\text{p}, 4\text{K}$).

For the complete technical specification and rules, see:
- [docs/README.md](docs/README.md) — Documentation hub and navigation
- [docs/reference/LLM_INSTRUCTIONS.md](docs/reference/LLM_INSTRUCTIONS.md) — Hard rules for AI agents
- [docs/reference/ARCHITECTURE.md](docs/reference/ARCHITECTURE.md) — Layer boundaries, frame flow, pass order, invariants
- [docs/reference/ENGINE_FEATURES.md](docs/reference/ENGINE_FEATURES.md) — Subsystem capability spec
- [docs/reference/TESTING.md](docs/reference/TESTING.md) — Test layout and conventions
- [docs/guides/DEVELOPER_GUIDE.md](docs/guides/DEVELOPER_GUIDE.md) — Building projects, modules, and worlds
- [docs/guides/MODULES.md](docs/guides/MODULES.md) — Module metadata, host, render features, engine modules
- [docs/guides/UI_AND_STATE_MANAGEMENT.md](docs/guides/UI_AND_STATE_MANAGEMENT.md) — Native UI and state machine
- [docs/roadmap/](docs/roadmap/) — Future plans (not descriptions of current behaviour)

<<<<<<< Updated upstream
=======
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

Use [Feature placement](docs/guides/EXTENDING_PYMORDIAL.md) for placement
questions and [Provider authoring](docs/guides/PROVIDER_AUTHORING.md) for
backend implementation work.
>>>>>>> Stashed changes
