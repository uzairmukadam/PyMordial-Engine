# GPA2 Pipeline Diagnostic Report

## 1. Baseline commit
`28bca69a81689ebb583ce4640877751d4cea9e5e` (branch: Restructuring)

## 2. Working-tree status
GPA2-FIX-1 and GPA2-FIX-2 changes are present and uncommitted:
- `packages/core/engine/graphics/device.py` (WindowPresenter protocol)
- `packages/core/engine/graphics/graphics.py` (presenter param)
- `packages/core/engine/runtime/app.py` (presenter param)
- `packages/modules/renderer/pymordial_renderer/renderer.py` (GPA2-001/003 fixes)
- `packages/providers/graphics-opengl/pymordial_graphics_opengl/device.py` (GPA2-002 fix)
- `packages/providers/input-pygame/pymordial_input_pygame/device.py` (PygameWindowPresenter)
- `packages/pymordial/pymordial/__init__.py` (factory wiring)
- `projects/playability-testbed/playability_testbed/game.py` (presenter wiring)
- `tests/renderer/test_w3_5_presentation.py` (regression tests)
- `projects/playability-testbed/playability_testbed/diagnostics/gpa2_framebuffer_probe.py` (GPA2-FIX-2)
- `projects/playability-testbed/playability_testbed/diagnostics/gpa2_pipeline_probe.py` (this diagnostic)
- `projects/playability-testbed/playability_testbed/diagnostics/__init__.py` (package init)

No Git commits were created.

## 3. Diagnostic execution command
```
uv run -m playability_testbed.diagnostics.gpa2_pipeline_probe
```
Run from `D:\Projects\PyMordial-Engine\projects\playability-testbed`.

## 4. Exact frame number captured
Frames 0 and 1 were captured. Both produced identical results. Frame 0 is the first fully initialized frame (scene is active, level loaded, player spawned).

## 5. Scene readiness
- Level A is active
- Player entity spawned
- Camera active
- 12 visible instances, 12 submitted instances, 12 batches
- Scene is fully ready for rendering

## 6. Actual rendering execution order
Per frame, the observed `begin_pass` target sequence (target handle indices):

1. index=3 — shadow/depth target
2. index=4 — surface data target
3. index=5 — surface data target
4. index=6 — surface data target
5. index=7 — surface data target
6. index=8 — surface data target
7. index=2 — **HDR target (scene geometry pass)**
8. index=10 through 19 — SSRT/volumetric intermediate targets
9. index=9 — GEAA/resolve target
10. None — screen (presentation pass, `output_target=None`)
11. None — screen (UI pass)
12. None — screen (UI pass)
13. None — screen (UI pass)
14. None — screen (UI pass)
15. index=26 — debug overlay target
16. index=2 — HDR target (debug view write)
17. index=2 — HDR target (debug view write)

Then `end_frame()` → `WindowPresenter.present()` → `pygame.display.flip()`.

**VERIFIED**: `begin_frame()` executes once per frame. The default framebuffer (screen) is bound for presentation and UI passes. No operation clears the default framebuffer after presentation within the observed hooks.

## 7. Scene submission counters (VERIFIED)
| Metric | Frame 0 | Frame 1 |
|--------|---------|---------|
| draw_submissions | 14 | 14 |
| visible_instances | 12 | 12 |
| submitted_instances | 12 | 12 |
| batches | 12 | 12 |
| viewport | (0, 0, 1280, 720) | (0, 0, 1280, 720) |

Geometry IS being submitted. 12 mesh instances are visible and submitted across 12 batches with 14 draw calls.

## 8. HDR scene output samples (Checkpoint B)
**VERIFIED**: Immediately after the scene geometry pass (HDR target bound, index=2), all five spatial samples are black:

| Sample | RGBA |
|--------|------|
| center (640,360) | [0, 0, 0, 0] |
| top_left (0,0) | [0, 0, 0, 0] |
| top_right (1279,0) | [0, 0, 0, 0] |
| bottom_left (0,719) | [0, 0, 0, 0] |
| bottom_right (1279,719) | [0, 0, 0, 0] |

- min: [0, 0, 0, 0]
- max: [0, 0, 0, 0]
- has_non_black: False

The HDR target is 1280x720, RGBA8_UNORM color attachment with DEPTH32_FLOAT depth attachment.

## 9. Pre-presentation HDR samples (Checkpoint C)
**VERIFIED**: Immediately before `PresentationPipeline.present()`, the HDR target is still completely black — identical to Checkpoint B. No intermediate stage (SSRT, volumetric, GEAA) introduces non-black data into the HDR target.

## 10. Presentation configuration (Checkpoint D)
**VERIFIED**:
- mode: `PresentationMode.HDR_INPUT`
- output_target: `None` (default framebuffer/screen)
- exposure: 1.0
- tone_mapping_enabled: True
- gamma_correction: True
- Source texture: `_hdr_target.color_texture` (bound to unit 0)

## 11. Post-composition framebuffer samples (Checkpoint E)
**LIMITATION**: `device.readback(None, ...)` returned 2,764,800 bytes instead of the expected 3,686,400 (1280×720×4). This indicates `ctx.screen.read()` with `dtype="f1"` returns 3 components (RGB) per pixel for the default framebuffer, not 4 (RGBA). The readback could not be interpreted as RGBA samples. This is a readback format limitation, not evidence of missing framebuffer content.

## 12. Pre-swap framebuffer samples (Checkpoint F)
**LIMITATION**: Same readback format issue as Checkpoint E. Could not capture RGBA samples from the default framebuffer before swap.

## 13. OpenGL error observations
No OpenGL exceptions were raised during any stage of the pipeline. All `begin_pass`, `end_pass`, `draw_indexed`, and `present` calls completed without error.

## 14. Diagnostic classification
**CASE B**: Geometry is submitted but HDR output is black.

**Conclusion (VERIFIED)**: The problem is within scene rendering or HDR target writes. 12 mesh instances are submitted with 14 draw calls, but the HDR color attachment is completely black ([0, 0, 0, 0] at all sampled locations) immediately after the scene pass. The clear color (0.04, 0.06, 0.10, 1.0) is also not observed in the readback — the target is pure black, not the clear color.

**Next investigation targets (INFERRED)**:
1. Mesh pipeline — vertex data may not be reaching the GPU correctly
2. Shaders — PBR/unlit programs may not be producing output
3. Camera transforms — view/projection matrices may clip all geometry
4. Depth testing — depth test may be rejecting all fragments
5. Framebuffer configuration — HDR target color attachment may not be properly attached or writable

## 15. Earliest verified failure
**VERIFIED**: HDR scene output is black immediately after the scene geometry pass (Checkpoint B), despite 12 mesh instances being submitted with 14 draw calls. This is the earliest point where valid image data is absent.

**Relevant file and function**: `packages/modules/renderer/pymordial_renderer/renderer.py`, `render_frame()` → HDR surface pass (the `begin_pass(self._hdr_target, clear=True)` block followed by per-instance `draw_indexed` calls).

## 16. Recommended smallest next fix
Investigate why the scene geometry pass produces a black HDR target despite submitting draw calls. Focus on:
1. Whether the PBR/unlit shader programs compile and link successfully
2. Whether vertex data (positions, normals, UVs) is correctly uploaded to the GPU
3. Whether the camera view/projection matrix places geometry within the view frustum
4. Whether depth testing or culling rejects all fragments
5. Whether the HDR target color attachment is properly bound as a draw target

Manual visual confirmation is required to confirm whether any geometry is visible at all.

---

### Evidence key
- **VERIFIED**: Observed directly via diagnostic execution.
- **INFERRED**: Reasoned from verified facts, not directly observed.
- **UNKNOWN**: Not determined by this diagnostic.

### GPA2-FIX-1 status
INTACT — all changes remain present and uncommitted. No speculative fixes were introduced. No Git commit was created.
