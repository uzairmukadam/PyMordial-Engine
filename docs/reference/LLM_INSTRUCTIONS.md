# PyMordial Engine: AI Agent & LLM Coding Guidelines (v0.1.0 Alpha)

This document defines strict architectural, memory, and coding constraints for AI coding agents (Antigravity, Gemini, Copilot, etc.) working on PyMordial Engine and PyMordial game projects.

> **Read first**: [ARCHITECTURE.md](./ARCHITECTURE.md) for the mental model, and [TESTING.md](./TESTING.md) for how to verify your work. This document is the rulebook; those are the maps.

---

## Rule 0: Documentation Placement

The `docs/` tree has exactly three categories. Put every document in the right one.

| Directory | Contains | Test |
|---|---|---|
| `docs/guides/` | How to **build a game** with the engine | "Would a game developer read this to ship something?" |
| `docs/reference/` | How the engine **works today** | "Does this describe current code behaviour?" |
| `docs/roadmap/` | What is **not built yet** | "Is this about the future?" |

1. **Never put a roadmap document in `guides/` or `reference/`.** Future intent must never be mistaken for current behaviour.
2. **Every roadmap document opens with a status banner** (`DONE`, `IN PROGRESS`, `PROPOSAL`, `DESIGN`, `ANALYSIS`, `STRATEGY`) immediately after the title.
3. **`docs/roadmap/MASTER_FUTURE_PLAN.md` is the single source of truth for status.** If another document disagrees, the master plan wins — fix the other document.
4. **When you change code, update the matching reference doc in the same change.** A stale reference doc is a bug.
5. **Link new documents from [`docs/README.md`](../README.md) or [`docs/roadmap/README.md`](../roadmap/README.md).** No orphans.
6. **Use relative links** (`./sibling.md`, `../guides/other.md`) so the tree stays portable.

---

## Rule 1: Engine Purity & Directory Boundaries

1. **Strict Core vs. Game Separation**:
   - **`engine/`**: Core engine systems only (Rendering, Physics, ECS, Audio, VFS, UI, Tools, App Host). **NEVER** write game-specific gameplay logic, character states, quest scripts, or weapons inside `engine/`.
   - **`engine/modules/<module_name>/`**: Official reusable engine capabilities (e.g. `engine/modules/atmosphere/`). Each declares a `MODULE_MANIFEST` and is enabled/configured/disabled from `ProjectConfig`, never by editing `pipeline.py`.
   - **`projects/<project_name>/`**: Self-contained game projects (e.g. `projects/my_game/`).
   - **`projects/<project_name>/modules/<module_name>/`**: Modular, reusable gameplay packages implementing `ProjectModule`.
   - **`examples/`**: Minimal, self-contained standalone reference demonstrations.
2. **Decoupled Module Contracts**:
   - When writing a feature intended to be reused across projects, ensure it implements the `ProjectModule` protocol (`on_attach`, `on_fixed_update`, `on_update`, `on_ui`, `on_event`, `on_detach`) and does not import directly from another sibling module unless guarded with `has_module` checks.
   - Declare module metadata with `MODULE_MANIFEST = build_manifest(...)` (`engine.app.module_manifest`). Validation is side-effect free and runs before any GPU/physics context is allocated.
   - Load module graphs through `ModuleRegistry` + `ProjectApp.load_modules()` so dependency order and rollback are enforced. Do not hand-append modules that declare dependencies.
   - Render features must go through `RenderFeature` / `RenderServices` and `RenderPipeline.register_feature()`. Never reach into `RenderPipeline` internals or claim a reserved texture unit.
   - The renderer consumes the `EnvironmentProvider` contract (`engine.gfx.environment`). Do not read `pipeline.atmosphere.config` from new code; use the provider surface.
   - See [guides/MODULES.md](../guides/MODULES.md) for the full contract reference.

---

## Rule 2: Zero-Allocation Inner Loop Rule

Python's garbage collector pauses cause severe frame drops and stutter. Adhere strictly to these zero-allocation constraints inside `on_fixed_update`, `on_update`, `on_render`, `draw_rect`, `draw_text`, and mathematical helper routines:

1. **NO Heap Allocations Per Frame**:
   - Do **NOT** instantiate `list`, `dict`, or `set` objects in per-frame tick methods.
   - Do **NOT** instantiate new `np.ndarray` objects per tick. Pre-allocate buffer arrays (`scratch_vec`, `scratch_mat`, vertex arrays) during module `__init__` or `on_attach`.
   - Use NumPy's `out=` parameter for matrix multiplication and vector operations:
     ```python
     # BAD (creates temporary heap array)
     vp = proj @ view
     # GOOD (zero allocation)
     mat4_mul(proj, view, out=self._vp_mat)
     ```
2. **Pre-allocate Tuples & Scalar Structs**:
   - Where tuples are required by C-libraries (e.g. Rapier vectors `(x, y, z)`), reuse pre-allocated tuples or unpack directly without intermediate object allocations.

---

## Rule 3: Coordinate Systems & Conventions

- **Coordinate System**: Right-handed, Y-up.
  - `+X` = Right
  - `+Y` = Up
  - `+Z` = Backward (towards the camera)
  - `-Z` = Forward (into the screen)
- **Reversed-Z Depth**:
  - Near plane = `1.0`, Far plane / Infinity = `0.0`.
  - Depth test function is `GL_GREATER`.
- **Rotations & Angles**:
  - Internal trig functions expect radians (`math.radians`, `np.radians`).
  - Configuration files, cameras, and inspector UI display angles in degrees.
- **Camera Look**:
  - `FollowCamera.handle_mouse_orbit(rel_x, rel_y)` applies camera yaw and pitch. Passing `-rel_x, -rel_y` inverts horizontal and vertical mouse look.
  - `FreeFlyCamera.handle_mouse_look(rel_x, rel_y)` uses the same sign convention: `yaw -= rel_x * sensitivity`, `pitch += rel_y * sensitivity`.
  - **Default (non-inverted) feel**: callers pass the negated device delta, i.e. `handle_mouse_look(-rel_x, -rel_y)`. `examples/_common.py::FlyCameraControls` does this, so a rightward/downward mouse move turns the view right/down. This is the current default; do not flip the signs inside the camera classes.

---

## Rule 4: Physics & Simulation Decoupling

1. **Fixed Step Only (Authoritative Physics)**:
   - Rigid body forces, kinematic impulses, character motor translations, and collision queries MUST be executed in `on_fixed_update(app, dt)` where `dt` is constant (default `1/60.0` s).
   - **NEVER** step physics or apply character velocities inside `on_update(app, dt)`.
2. **Visual Smoothing (Variable Presentation)**:
   - Render passes receive `alpha` (the accumulator fraction `0.0 <= alpha <= 1.0` between the previous and next fixed physics states) to smoothly interpolate transforms for jitter-free rendering.

---

## Rule 5: Native ModernGL UI Subsystem & Canvas Scaling

1. **Virtual Reference Canvas ($1280 \times 720$)**:
   - All UI screens (`UIScreen`), panels, buttons, cards, and labels are designed in a standard reference coordinate system ($1280 \times 720$).
   - `UIManager` automatically computes uniform canvas scaling and centering offsets:
     $$\text{ui\_scale} = \min\left(\frac{\text{width}}{1280.0}, \frac{\text{height}}{720.0}\right)$$
   - **NEVER** hardcode physical window pixel positions into widget layouts. Always author positions and dimensions in the $1280 \times 720$ reference canvas space.
2. **Input Coordinate Translation**:
   - `UIManager.handle_event` automatically translates physical mouse events from window space into virtual reference coordinates before dispatching to widgets:
     $$\text{vx} = \frac{\text{pos.x} - \text{offset\_x}}{\text{ui\_scale}}, \quad \text{vy} = \frac{\text{pos.y} - \text{offset\_y}}{\text{ui\_scale}}$$
   - Hit-testing (`hit_test`) on all UI widgets uses virtual reference coordinates and remains 100% accurate across any screen resolution.
3. **High-DPI Font Rasterization**:
   - `UIRenderer.draw_text` scales font sizes dynamically to physical screen resolution ($\text{scaled\_size} = \max(8, \text{round}(\text{font\_size} \cdot \text{ui\_scale}))$) for razor-sharp text glyph rendering, returning virtual dimensions for exact layout centering.

---

## Rule 6: Correct Imports & API Surface

Avoid common hallucinated imports:
- **Application & Host**: `from engine.app.project_app import ProjectApp` and `from engine.app.config import ProjectConfig`.
- **Quality Presets & SSRT Features**: `from engine.gfx.quality_presets import GraphicsQuality, RenderConfig, get_quality_preset` (NOT `engine.config`). SSRT features are toggles: `ssrt_gi_enabled`, `ssrt_ao_enabled`, `ssrt_reflections_enabled`. `GIMode` still exists but only for persisted-config migration.
- **SSRT Passes**: `from engine.gfx.passes.ssrt_gi_pass import SSRTGIPass`, `from engine.gfx.passes.ssrt_ao_pass import SSRTAOPass`, `from engine.gfx.passes.ssrt_reflections_pass import SSRTReflectionsPass`.
- **Render Context & Window**: `from engine.gfx.context import RenderContext` and `from engine.window.window import WindowMode, VSyncMode`.
- **Material Flags & Displacement**: `from engine.gfx.texture_atlas import DisplacementMode, encode_mat_flags, decode_material_folder`.
- **Cameras**: `from engine.camera.follow_camera import FollowCamera, FollowCameraConfig` and `from engine.camera.free_camera import FreeFlyCamera`.
- **Character Controller**: `from engine.physics.character_motor import CharacterMotor, CharacterMotorConfig`.
- **Audio Cues**: `from engine.audio.sound import SoundCue` and `from engine.audio import get_audio_engine`.
- **State Management**: `from engine.core.state import GameState, GameStateManager`.
- **Native UI**: `from engine.ui import UIManager, UIScreen, UIPanel, UILabel, UIButton, UISlider, UISegmentGroup, UIImage, UIStyle`.

---

## Rule 7: Headless Testing & Verification

1. Every new feature or project must be runnable in headless mode:
   ```bash
   python projects/<project_name>/main.py --headless --frames 60
   ```
2. Automated unit tests must be added to `tests/` verifying functionality without requiring an interactive window or display server.
3. Keep test execution times under 1 second per test by using low resolution (e.g. `320x240`) and headless ModernGL context.

---

## Rule 8: Release Readiness & Standalone Packaging

1. Projects must support release builds where `enable_debug = False`.
2. Release builds strip `debug_overlay` and tree-shake unused modules into a consolidated `game.pak`. Ensure your game scripts do not hard-depend on debug overlay classes.
3. Use `python -m engine.tools.packager --project <name> --target [pyinstaller|nuitka] --release` for distribution bundling.

---

## Rule 9: Engine Lightness & Sacred Debug Subsystem (F1, F2, F3)

1. **Light Engine Philosophy**:
   - The engine is intentionally kept light to provide only core foundational systems without imposing game-specific assumptions.
2. **Never Override Engine Debug Hotkeys**:
   - Game modules must **NEVER** capture, intercept, or return `consumed = True` on reserved engine hotkeys:
     * **`F1`**: System Performance Monitor with frame-time percentiles and hitches, CPU stage timing, asynchronous GPU render timing, scene/draw statistics, and partial GPU resource estimates.
     * **`F2`**: Live graphics controls for SSRT-GI/SSRT-AO/SSRT-Reflections, shadows, water entity rendering, atmosphere, post-processing, and debug visualizers.
     * **`F3`**: Game Tweaks Developer Inspector.
   - Gameplay camera toggles, abilities, or menus must strictly use standard gameplay keys (`V`, `C`, `Tab`, `F10`) and never capture `F1`-`F3`.
3. **Decoupled Debug Stripping**:
   - The engine debug subsystem is designed to be completely stripped in release packaging without leaving dangling references or breaking game logic. Game code must never mutate or bypass this decoupling.

---

## Rule 10: SSRT-First Rendering Architecture

1. **SSRT Features are Toggles, Not Backends**:
   - The engine is SSRT-first. There is exactly one GI implementation (SSRT-GI) and one AO implementation (SSRT-AO). They are enabled with `RenderConfig.ssrt_gi_enabled` / `RenderConfig.ssrt_ao_enabled`; there is no `gi_mode` / `ao_mode` backend selector.
   - SSRT-Reflections is enabled with `RenderConfig.ssrt_reflections_enabled`.
   - Legacy `gi_mode` / `ao_mode` values are mapped onto these toggles by `migrate_legacy_gi_ao_config()` at the persisted-config boundary only.
2. **Shared SSRT Diffuse Transport**:
   - `ssrt_diffuse_trace.comp` is owned by the SSRT diffuse transport, not by SSRT-GI. It publishes `ssrt_diffuse_radiance`, `ssrt_diffuse_visibility`, `ssrt_diffuse_support` and `ssrt_diffuse_direction`, and both SSRT-GI and SSRT-AO consume it. Never rename a shared resource to `ssrt_gi_*` merely because SSRT-GI is one consumer.
   - SSRT-AO must work with SSRT-GI disabled; it must never require SSRT-GI reconstruction.
   - SSRT-AO has **no dedicated spatial denoiser**. The shared diffuse visibility is stabilized temporally by the shared diffuse SSRT transport (`ssrt_diffuse_temporal.frag`, publishing `ssrt_diffuse_visibility`), which SSRT-AO consumes. SSRT-AO must never consume the SSRT-GI denoiser (`ssrt_gi_denoise.comp`) or the SSRT-GI radiance output, and the shared diffuse temporal stage must never touch SSRT-GI temporal state.
3. **SSRT-GI Texture Binding**:
   - The SSRT-GI radiance texture is bound at texture location **15** in `deferred_resolve.frag`. Do not reassign this binding slot.
4. **EngineTweaks SSRT Parameters**:
   - SSRT tuning parameters (`ssrt_gi_*`, `ssrt_reflections_*`, `ssrt_ao_enabled`, `ssrt_gi_enabled`) are registered in `EngineTweaks.__slots__` and serialized. Any new SSRT parameter must follow this pattern.
