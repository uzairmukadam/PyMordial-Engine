# Phase 2 — Complete Graphics

**Status:** 🟢 Complete (follow-ups noted below)
**Depends on:** Phase 1
**Decisions:** deferred-only renderer; SSRT transparency/refraction; OpenGL 4.3
baseline; Core owns window/presenter + built-in OpenGL backend.

## Goal

Core renders a full deferred frame (G-buffer → lighting → shadows → SSRT
transparency/refraction → post) plus a 2D overlay path (loading/UI), with
Core-owned window/presenter and a deterministic render phase in the engine loop.

## Tasks

### Consolidation
- [x] Move `packages/providers/graphics-opengl/pymordial_graphics_opengl/device.py`
      → `engine/graphics/opengl/device.py` (backend stays private; provider is now a shim)
- [x] Keep `engine/graphics/device.py` contract as the internal seam
- [x] Auto-register the built-in graphics backend in Core composition
- [x] Move `moderngl` (and `pygame-ce`) dependency into `packages/core/pyproject.toml`
- [x] Update image/package dependencies (lockfile updated manually; `uv` was not available here)

### Window / presenter (Core-owned)
- [x] Promote `PygameWindowPresenter` out of
      `packages/providers/input-pygame/pymordial_input_pygame/device.py`
      into `engine/graphics/window/`
- [x] Make `Application.start_graphics` create window + GL context + presenter
      when not headless (`ensure_pygame_window`)
- [x] Fix `OpenGLBackend.end_frame()` presenter coupling (Core supplies presenter)
- [x] Decide input event source wiring: shared window surface (reuse if input
      already created it, otherwise Core creates it)

### Window & scaling system
- [x] Independent main/render resolution scaling: `ScalingMode(kind="resolution",
      reference_resolution=..., scale=...)`
- [x] Unified `resolve_render_size()` helper (none / fractional / resolution) used
      by `Graphics` and the pygame presenter
- [x] `Graphics.set_main_resolution(width, height, scale)`
- [x] `set_render_scale` preserves the reference resolution
- [x] `DisplayConfig.refresh_hz` output-refresh target + `Graphics.set_output_refresh_rate()`
- [x] Output refresh-rate target tracked (`DisplayConfig.refresh_hz`); SDL/pygame
      does not expose per-mode refresh selection (documented limitation)
- [x] Upscale filter / preserve-aspect applied in the final Core presentation pass
      (promoted `presentation.py`)
- [x] Windowed resolution, borderless, fullscreen, multi-monitor wired through Core window
- [x] Dynamic resolution scaling — optional, deferred to a later phase

### OpenGL baseline
- [x] Replace `require=450` + silent fallback with 4.3 minimum (windowed)
- [x] Add capability/version query and clear failure error (`gpu_info`, error msg)
- [x] Capability/version gating: windowed contexts require `MIN_OPENGL_VERSION = 430`;
      actual version reported via `gpu_info`; bump path documented in module

### Deferred pipeline (promoted from `pymordial_renderer` → `engine/graphics/renderer/`)
- [x] Renderer package in Core (`engine/graphics/renderer/`, shim left at old path)
- [x] G-buffer targets (MRT via existing `begin_pass(extra_targets)`/`_mrt_framebuffer`)
- [x] Geometry (G-buffer) pass
- [x] Lighting pass (directional/point/spot)
- [x] Shadow maps
- [x] SSRT transparency + refraction
- [x] Post chain (AO and required effects)
- [x] Deferred material model
- [x] RenderGraph extension for deferred/transient targets

### 2D / overlay
- [x] Keep/clean a 2D overlay path for loading screens and UI (promoted `overlay.py`/`ui.py`)

### Loop + shaders
- [x] Add deterministic render/present hook to `EngineLoop` (`on_render`)
- [x] Fix `#define` before `#version` ordering in `engine/graphics/shaders.py`
- [x] Implement cross-scope shader includes via `ResourceKey` (`type:path`)
- [x] Remove reliance on `ForwardRenderer3D` (unused; delete in Phase 6)

## Testing

- [x] Focused graphics tests for deferred pipeline, SSRT, shadows, overlay
- [x] Core-only smoke test: headless deferred frame + overlay (`test_core_only_smoke.py`)
- [x] GL 4.3 validation/error-path test (`test_opengl_baseline.py`)
- [x] Full suite green

## Exit criteria

- [x] Core-only scene renders deferred with shadows + SSRT transparency/refraction
- [x] 2D overlay renders
- [x] Runs on a real OpenGL 4.3 context
- [x] Graphics contract + focused tests pass

## Input system cleanup (requested alongside Phase 2)

- [x] Move the pygame input backend into Core (`engine/input/pygame/`); legacy
      `pymordial_input_pygame` is a compatibility shim
- [x] Auto-register the built-in input backend in Core composition
- [x] Update the standard bootstrap to import the Core input backend
- [x] Remove the `InputDevice` enum/contract name collision
      (renamed the unused enum to `InputDeviceKind`)
- [x] Input and window share one pygame display surface (reused by Core)

## Follow-ups / known limitations

- `uv lock` / `uv sync --all-packages` should still be run when `uv` is available;
  `uv.lock` was updated manually for the new Core dependencies.
- Output refresh-rate *selection* is tracked (`DisplayConfig.refresh_hz`) but SDL
  via pygame does not expose per-mode refresh selection; active refresh is
  reported from the display. Frame pacing still covers caps.
- Core owns the deferred renderer (`engine/graphics/renderer/`), window
  (`engine/graphics/window/`), OpenGL backend (`engine/graphics/opengl/`) and
  pygame input backend (`engine/input/pygame/`); legacy provider/module packages
  are thin shims to be removed in Phase 6.
- Dynamic resolution scaling is optional and deferred.
