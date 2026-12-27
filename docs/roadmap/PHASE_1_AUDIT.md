# Phase 1 — Audit the Current State

**Status:** 🟢 Complete
**Depends on:** —
**Feeds:** Phases 2–7

## Goal

Establish an accurate baseline and a concrete move/refactor map before touching
engine code. Produce the target layout and update the architecture policy docs
so they no longer contradict the Core-only direction.

## Findings

### Test baseline (run 2026-12-26)

Command: `.venv\Scripts\python.exe -m pytest -q` (note: `uv` was not on PATH in
this environment).

Result: **5 failed, 559 passed, 15 warnings** (~44s).

Failures are **order-dependent** — running
`tests/modules/test_wave1_character_camera.py` + `tests/renderer/test_presentation.py`
in isolation yields `1 failed, 76 passed`:
- `tests/modules/test_wave1_character_camera.py::test_player_controller_camera_relative_and_diagonal_normalized`
- `tests/modules/test_wave1_character_camera.py::test_extreme_pitch_and_analog_magnitude_preserved`
- `tests/renderer/test_presentation.py::test_presenter_resize_window_calls_set_mode`
- `tests/renderer/test_presentation.py::test_presenter_apply_display_config_returns_metrics`
- `tests/renderer/test_presentation.py::test_presenter_window_modes_adaptive_vsync_and_skip_redundant_set_mode`

Action: treat as pre-existing / shared-state flakiness; fix when touching these
areas. Do not mask them.

Test distribution (`test_*.py` count per directory):
integration 12 · renderer 10 · modules 9 · graphics 8 · shared 5 · tasks 3 ·
resources 3 · playability_testbed 3 · ecs 3 · runtime 2 · physics 2 · input 2 ·
world 1 · kit_sandbox 1 · benchmarks 1 · audio 1.

### Ownership / package map

- Core: `packages/core/engine/**` — contracts + minimal bindings, backend-neutral.
- Providers: `packages/providers/{graphics-opengl, physics-rapier, physics-reference, input-pygame, audio-pygame}`.
- Standard bootstrap: `packages/pymordial/pymordial/__init__.py` calls
  `set_default_device_factory` for physics/input/audio/graphics.
- Composition seam: `packages/core/engine/runtime/composition.py`.
- Advanced rendering lives in `packages/modules/renderer/pymordial_renderer/**`.

### Composition / dependency findings

- Default devices resolve via `engine.runtime.composition.create_default_device`;
  Core-only import cannot resolve a provider without the `pymordial` bootstrap.
- Core does **not** import provider packages today (confirmed).
- `PygameWindowPresenter` lives in the input provider
  (`packages/providers/input-pygame/pymordial_input_pygame/device.py`) — window
  ownership is in the wrong layer for the Core-only goal.

### Advanced renderer code inventory (candidates to promote)

`packages/modules/renderer/pymordial_renderer/`:
- SSRT: `ssrt.py`, `ssrt_passes.py`, `ssrt_shaders.py`, `ssrt_effects.py`
- Shadows: `shadows.py`
- Volumetrics: `volumetric_system.py`, `volumetric_passes.py`, `volumetric_shaders.py`, `froxel.py`
- Post/visibility: `hiz.py`, `geaa.py`, `visibility.py`, `displacement.py`
- Particles: `particle_system.py`
- Materials/overlay/UI: `materials.py`, `overlay.py`, `ui.py`, `presentation.py`, `scene.py`, `triangle_viz.py`, `debug_views.py`, `debug_overlay.py`, `graph.py`
- Main renderer: `renderer.py`

Classification (to confirm in Phase 2): promote deferred pipeline + SSRT +
shadows + 2D overlay; keep genuinely module-level effects/features module-only.

### GL capability audit (baseline 4.3)

Deferred + SSRT needs: multiple render targets, compute shaders, storage
buffers/textures, float color/depth targets, instancing. All are available in
**OpenGL 4.3**; 4.5's main addition (direct state access) is a convenience, not a
requirement. Current provider requests `require=450` and silently falls back —
replace with a 4.3 minimum + capability validation.

### Target layout

```
packages/core/engine/
  graphics/{core,deferred,opengl,window}/
  physics/{core,rapier,reference}/
  audio/{core,mixer}/
```

## Tasks

- [x] Inventory Core vs providers vs modules; build promote/backend/delete/stay map
- [x] Map advanced renderer-module code to promote/keep-module classification
- [x] Record baseline test results and per-suite distribution
- [x] Snapshot composition/dependency wiring (`composition.py`, `pymordial` bootstrap)
- [x] Define target package layout
- [x] Complete GL 4.3 capability audit
- [x] Create the phase tracking documents (`docs/roadmap/`)
- [x] Update policy docs to the new Core-owned-backends model:
  - [x] `docs/architecture/ARCHITECTURE.md`
  - [x] `AGENTS.md`
  - [x] `docs/architecture/CORE_ARCHITECTURE.md`
  - [x] `docs/guides/PROVIDER_AUTHORING.md`
  - [x] `docs/guides/EXTENDING_PYMORDIAL.md`
  - [x] `README.md`
- [x] Decide provider-package disposition: **fold into Core** (no shims retained;
      packages/providers/* removed in Phase 6 after Phase 2–4 promote the backends)
- [x] Resolve the 5 baseline test failures (see Resolutions below)

## Resolutions (baseline failures)

- **4 order-dependent failures** (character-camera + presenter tests): caused by
  `tests/kit_sandbox/test_kit_smoke.py` replacing `sys.modules["pygame"]` with a
  fake and then `pop`-ing it, leaving the real pygame half-initialized for later
  tests. Fixed to use `monkeypatch.setitem(sys.modules, ...)` so the original is
  restored.
- **1 isolation failure** (`test_presenter_apply_display_config_returns_metrics`):
  `PygameWindowPresenter._current_window_and_drawable_size` preferred the live
  SDL window size over a surface that already matched the requested config.
  Fixed to trust the matched surface.
- **Final baseline:** `564 passed, 25 warnings`.

## Exit criteria

- [x] Approved move map + target layout recorded
- [x] Policy docs describe the Core-owned-backends model
- [x] Baseline test results recorded
- [x] GL 4.3 feature checklist recorded
- [x] Provider-package disposition decided (fold into Core)
