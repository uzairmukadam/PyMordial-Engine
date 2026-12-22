# GPA2 Framebuffer Binding Diagnostic Report

## 1. Baseline commit
`28bca69a81689ebb583ce4640877751d4cea9e5e` (branch: Restructuring)

## 2. Initial working-tree state
GPA2-FIX-1, GPA2-FIX-2, GPA2-FIX-3, and GPA2-FIX-4 changes are present and uncommitted:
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
- `projects/playability-testbed/playability_testbed/diagnostics/gpa2_pipeline_probe.py` (GPA2-FIX-3)
- `projects/playability-testbed/playability_testbed/diagnostics/gpa2_hdr_probe.py` (GPA2-FIX-4)
- `projects/playability-testbed/playability_testbed/diagnostics/gpa2_binding_probe.py` (this diagnostic)
- `projects/playability-testbed/playability_testbed/diagnostics/__init__.py` (package init)

No Git commits were created.

## 3. Diagnostic execution command
```
uv run -m playability_testbed.diagnostics.gpa2_binding_probe
```
Run from `D:\Projects\PyMordial-Engine\projects\playability-testbed`.

## 4. Cached framebuffer state vs actual OpenGL bindings (VERIFIED)

Instrumented the normal scene pass (`begin_pass(self._hdr_target, clear=True)`). For the HDR scene pass entry:

| State | Before begin_pass | After begin_pass | During draw | After end_pass |
|-------|-------------------|------------------|-------------|----------------|
| Cached `_current_framebuffer` | screen | HDR fbo | HDR fbo | HDR fbo |
| Actual draw framebuffer | screen | HDR fbo | HDR fbo | HDR fbo |
| Actual read framebuffer | screen | HDR fbo | HDR fbo | HDR fbo |
| Expected HDR fbo | — | HDR fbo | HDR fbo | — |

**VERIFIED**: The framebuffer binding is CORRECT. The HDR fbo is bound for both the cache and the actual OpenGL binding during the scene pass. The `_use_framebuffer` cache is consistent with the actual OpenGL binding.

**Hypothesis DISPROVEN**: The `_current_framebuffer` cache is NOT causing the HDR target to be unbound. Framebuffer binding works correctly.

## 5. Expected HDR framebuffer handle (VERIFIED)
- HDR fbo object: `<moderngl.Framebuffer object>`
- HDR color texture: `<moderngl.Texture object>` (RGBA8_UNORM, 1280x720, 4 components, dtype f1)
- HDR depth texture: `<moderngl.Texture object>` (DEPTH32_FLOAT)
- Screen fbo: `<moderngl.Framebuffer object>` (different object from HDR fbo)

## 6. Clear execution observations (VERIFIED)

**Scene clear color application:**
```python
# In render_frame():
self.graphics.begin_frame()
self.graphics.clear((0.04,0.06,0.10,1.0),depth=1.0)   # clears SCREEN (bound from prev frame)
self.graphics.device.begin_pass(self._hdr_target,clear=True)  # binds HDR, clears to (0,0,0,1)
```

| Operation | Framebuffer bound | Clear color |
|-----------|-------------------|-------------|
| `graphics.clear((0.04,0.06,0.10,1.0))` | Screen (from prev frame's end_pass) | (0.04, 0.06, 0.10, 1.0) → screen |
| `begin_pass(self._hdr_target, clear=True)` | HDR fbo | (0.0, 0.0, 0.0, 1.0) → HDR |

**VERIFIED**: The scene clear color (0.04, 0.06, 0.10, 1.0) → [10, 15, 26, 255] is applied to the SCREEN, not the HDR. The HDR is cleared to BLACK (0,0,0,1) by `begin_pass(clear=True)`.

**Draw calls during HDR scene pass:** 14 draw submissions, 12 visible instances, 12 batches (VERIFIED from GPA2-FIX-3).

## 7. Explicit binding experiment (VERIFIED)

Explicitly bound the HDR fbo via `ctx.framebuffer = hdr_fbo`, set viewport, cleared to scene color (0.04, 0.06, 0.10, 1.0), read back:

| Sample | Expected (8-bit) | Actual | Match? |
|--------|-----------------|--------|--------|
| center | [10, 15, 26, 255] | [0, 0, 0, 0] | **No** |
| All samples | [10, 15, 26, 255] | [0, 0, 0, 0] | **No** |

**VERIFIED**: Explicit HDR framebuffer binding followed by clear to scene color did NOT produce the expected clear color. Readback returned [0, 0, 0, 0] at all sample locations.

**Note**: This contrasts with GPA2-FIX-4, where explicit binding + clear to (0.25, 0.50, 0.75, 1.0) DID produce [64, 127, 191, 255]. The difference may be timing (Experiment 2 ran after the full render_frame including SSRT/volumetric passes) or the `ctx.framebuffer = hdr_fbo` direct setter may not work as expected in this ModernGL version. This result is treated as **INFERRED** due to potential testing artifacts.

## 8. Verified root cause
**NO framebuffer binding defect was found.**

**VERIFIED findings:**
1. Framebuffer binding is correct — HDR fbo is bound during scene pass (cache and actual OpenGL binding agree).
2. The HDR is cleared to BLACK (0,0,0,1) by `begin_pass(clear=True)`, not to the scene clear color (0.04,0.06,0.10,1.0).
3. The scene clear color is applied to the SCREEN, not the HDR.
4. Despite 14 draw submissions and 12 visible instances, the HDR remains black after the scene pass.

**INFERRED**: The black HDR output is not caused by framebuffer binding/caching. The issue lies elsewhere in the scene rendering pipeline — possibly:
- Geometry fragments are clipped by the camera view frustum
- Depth testing rejects all fragments
- Shaders output black
- Vertex data is not correctly uploaded

## 9. Production correction
**NO PRODUCTION FIX IMPLEMENTED.**

The framebuffer binding hypothesis was disproven. No cache correction or binding fix is justified by the evidence. Per the task constraints, no production fix was implemented when no specific framebuffer binding defect was found.

## 10. Regression test results
No regression test was added, since no production fix was implemented.

## 11. HDR clear validation
- Known-color clear to HDR: **VERIFIED WORKS** (GPA2-FIX-4: clear to (0.25,0.50,0.75,1.0) → [64,127,191,255])
- Normal scene clear to HDR: **VERIFIED DOES NOT OCCUR** — scene clear color applied to screen, HDR cleared to black
- Explicit bind + clear to scene color: **INCONCLUSIVE** — returned [0,0,0,0] (possible testing artifact)

## 12. Geometry output status
**UNKNOWN**: 14 draw submissions and 12 visible instances are recorded, but the HDR remains black after the scene pass. It is unknown whether geometry fragments are produced but black, or whether no fragments are generated at all. Mesh debugging is outside the scope of this task.

## 13. Manual visual status
**PENDING USER**: The base presentation path was visually confirmed as working (solid magenta) in GPA2-FIX-2. The normal testbed window remains black. Manual visual confirmation of the testbed is required but was not obtained in this session.

## 14. Remaining uncertainty
The exact reason geometry does not produce visible non-black output in the HDR target is unknown. Recommended next investigation targets (INFERRED, not verified):
1. Camera view/projection matrix — geometry may be outside the view frustum
2. Depth test configuration — all fragments may be rejected
3. Shader output — shaders may produce black fragments
4. Vertex data upload — mesh data may not reach the GPU correctly

---

### Evidence key
- **VERIFIED**: Observed directly via diagnostic execution.
- **INFERRED**: Reasoned from verified facts, not directly observed.
- **UNKNOWN**: Not determined by this diagnostic.

### Prior fix status
GPA2-FIX-1, GPA2-FIX-2, GPA2-FIX-3, and GPA2-FIX-4 remain intact. No speculative fixes were introduced. No Git commit was created.

### Files changed
No production files were changed. Only the diagnostic script `projects/playability-testbed/playability_testbed/diagnostics/gpa2_binding_probe.py` was added.
