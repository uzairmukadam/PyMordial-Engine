# Phase 2 — Complete Graphics

**Status:** ⬜ Planned
**Depends on:** Phase 1
**Decisions:** deferred-only renderer; SSRT transparency/refraction; OpenGL 4.3
baseline; Core owns window/presenter + built-in OpenGL backend.

## Goal

Core renders a full deferred frame (G-buffer → lighting → shadows → SSRT
transparency/refraction → post) plus a 2D overlay path (loading/UI), with
Core-owned window/presenter and a deterministic render phase in the engine loop.

## Tasks

### Consolidation
- [ ] Move `packages/providers/graphics-opengl/pymordial_graphics_opengl/device.py`
      → `engine/graphics/opengl/device.py` (backend stays private)
- [ ] Keep `engine/graphics/device.py` contract as the internal seam
- [ ] Auto-register the built-in graphics backend in Core composition
- [ ] Move `moderngl` dependency into `packages/core/pyproject.toml`
- [ ] Update image/package dependencies (`uv lock`, `uv sync --all-packages`)

### Window / presenter (Core-owned)
- [ ] Promote `PygameWindowPresenter` out of
      `packages/providers/input-pygame/pymordial_input_pygame/device.py`
      into `engine/graphics/window/`
- [ ] Make `Application.start_graphics` create window + GL context + presenter
      when not headless
- [ ] Fix `OpenGLBackend.end_frame()` presenter coupling
- [ ] Decide input event source wiring (shared window/event ownership)

### OpenGL baseline
- [ ] Replace `require=450` + silent fallback with 4.3 minimum + version validation
- [ ] Add capability/version query and clear failure error
- [ ] Capability-gate optional features (record bump path)

### Deferred pipeline
- [ ] Create `engine/graphics/deferred/` package
- [ ] G-buffer targets (MRT via existing `begin_pass(extra_targets)`/`_mrt_framebuffer`)
- [ ] Geometry (G-buffer) pass
- [ ] Lighting pass (directional/point/spot)
- [ ] Shadow maps (promote `shadows.py`)
- [ ] SSRT transparency + refraction (promote `ssrt*.py`)
- [ ] Post chain (AO and required effects)
- [ ] Deferred material model (albedo/normal/roughness/metallic/emissive + textures);
      port `materials.py`
- [ ] Extend RenderGraph for deferred/transient targets

### 2D / overlay
- [ ] Keep/clean a 2D overlay path for loading screens and UI
      (fold `ForwardRenderer2D` into overlay path if appropriate)

### Loop + shaders
- [ ] Add deterministic render/present phase to `EngineLoop` (or core renderer service)
- [ ] Fix `#define` before `#version` ordering in `engine/graphics/shaders.py`
- [ ] Implement cross-scope shader includes via `ResourceKey`
- [ ] Remove reliance on `ForwardRenderer3D` (delete in Phase 6)

## Testing

- [ ] Focused graphics tests for deferred pipeline, SSRT, shadows, overlay
- [ ] Core-only smoke test: window + deferred frame + overlay
- [ ] GL 4.3 validation/error-path test
- [ ] Full suite green

## Exit criteria

- [x] Core-only scene renders deferred with shadows + SSRT transparency/refraction
- [x] 2D overlay renders
- [x] Runs on a real OpenGL 4.3 context
- [x] Graphics contract + focused tests pass
