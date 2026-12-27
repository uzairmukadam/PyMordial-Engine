# GPA2 HDR Framebuffer Diagnostic Report

## 1. Baseline commit
`28bca69a81689ebb583ce4640877751d4cea9e5e` (branch: Restructuring)

## 2. Working-tree status
GPA2-FIX-1, GPA2-FIX-2, and GPA2-FIX-3 changes are present and uncommitted:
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
- `projects/playability-testbed/playability_testbed/diagnostics/gpa2_hdr_probe.py` (this diagnostic)
- `projects/playability-testbed/playability_testbed/diagnostics/__init__.py` (package init)

No Git commits were created.

## 3. Diagnostic execution command
```
uv run -m playability_testbed.diagnostics.gpa2_hdr_probe
```
Run from `D:\Projects\PyMordial-Engine\projects\playability-testbed`.

## 4. HDR attachment configuration (VERIFIED)
| Property | Value |
|----------|-------|
| HDR framebuffer | `<moderngl.Framebuffer object>` |
| HDR color texture | `<moderngl.Texture object>` |
| HDR depth texture | `<moderngl.Texture object>` |
| Dimensions | 1280x720 |
| Color components | 4 |
| Color dtype | f1 (normalized 8-bit, 0-255) |
| Viewport | (0, 0, 1280, 720) |
| Screen | 1280x720 |

The HDR target is created with `TextureFormat.RGBA8_UNORM` color and `TextureFormat.DEPTH32_FLOAT` depth in `FirstPartyRenderer.initialize()`.

## 5. Framebuffer completeness
**LIMITATION**: ModernGL does not expose a direct framebuffer completeness query (`glCheckFramebufferStatus`) through the public API in this version. Completeness is inferred from successful allocation and successful clear/readback operations.

## 6. Known-color clear results (VERIFIED)
**Test**: Bound the HDR framebuffer, cleared to RGBA (0.25, 0.50, 0.75, 1.00), read back via backend `readback()` (components=4, dtype="f1").

| Sample | Expected (8-bit) | Actual | Match? |
|--------|-----------------|--------|--------|
| center | [64, 128, 192, 255] | [64, 127, 191, 255] | Yes (within rounding) |
| top_left | [64, 128, 192, 255] | [64, 127, 191, 255] | Yes |
| top_right | [64, 128, 192, 255] | [64, 127, 191, 255] | Yes |
| bottom_left | [64, 128, 192, 255] | [64, 127, 191, 255] | Yes |
| bottom_right | [64, 128, 192, 255] | [64, 127, 191, 255] | Yes |

- min: [64, 127, 191, 255]
- max: [64, 127, 191, 255]
- has_non_black: True
- byte_count: 3,686,400 (matches expected 1280×720×4)
- OpenGL errors: None

**Conclusion**: The HDR framebuffer binding, clearing, attachment, and backend readback all function correctly. A known-color clear is observable through the backend readback path.

**Direct ModernGL `Texture.read()` limitation**: `Texture.read()` does not accept a `viewport` keyword argument in this ModernGL version, so direct texture readback was not available. The backend `readback()` method (which binds the fbo then calls `fbo.read()`) was used instead and works correctly.

## 7. Readback format verification (VERIFIED)
- Backend readback uses `components=4, dtype="f1"` → returns 0–255 byte values for RGBA8_UNORM
- Byte count: 3,686,400 = 1280 × 720 × 4 ✓ matches expected
- Reads the HDR color attachment (not depth, not default framebuffer) ✓
- All five spatial samples are uniform [64, 127, 191, 255] ✓ confirms full-frame clear

## 8. Normal scene-clear results (VERIFIED)
After running one normal testbed frame, the HDR target was read back immediately after the scene geometry pass (`end_pass` hook):

| Sample | Expected scene clear (8-bit) | Actual | Match? |
|--------|-----------------------------|--------|--------|
| center | [10, 15, 26, 255] | [64, 127, 191, 255] | **No** |
| All samples | [10, 15, 26, 255] | [64, 127, 191, 255] | **No** |

The HDR target retains the **known-color clear** [64, 127, 191, 255] from the diagnostic's pre-clear test, not the scene pass clear color (0.04, 0.06, 0.10, 1.0) → [10, 15, 26, 255].

**Draw submissions**: 14 (VERIFIED)
**Visible instances**: 12 (VERIFIED)

## 9. Post-geometry HDR results (VERIFIED)
The HDR target after the scene geometry pass contains [64, 127, 191, 255] — the pre-clear color, not rendered geometry output and not the scene clear color. The scene pass's `begin_pass(self._hdr_target, clear=True)` followed by 14 draw calls did not modify the HDR color attachment.

## 10. OpenGL errors
No OpenGL exceptions were raised during any operation (VERIFIED).

## 11. Diagnostic classification
**CASE B**: Known-color clear succeeds, but the normal scene pass does not modify the HDR target.

**Conclusion (VERIFIED)**: The HDR framebuffer itself is functional — it can be cleared and read back correctly. However, the normal scene geometry pass (`begin_pass(self._hdr_target, clear=True)` + per-instance `draw_indexed` calls) does not write to the HDR color attachment. The HDR retains whatever was there before the scene pass (the diagnostic's pre-clear color in this run; black [0,0,0,0] in GPA2-FIX-3 where no pre-clear occurred).

This reconciles the GPA2-FIX-3 observation (black HDR) with GPA2-FIX-4 (known-color HDR): both show that the scene pass does not write to the HDR target. The difference is only the initial state.

**Relevant file and function**: `packages/modules/renderer/pymordial_renderer/renderer.py`, `render_frame()` → HDR surface pass:
```python
self.graphics.device.begin_pass(self._hdr_target, clear=True)
# ... per-instance draw_indexed calls ...
self.graphics.device.end_pass()
```

## 12. Earliest verified discrepancy
**VERIFIED**: The HDR color attachment is not modified by the scene geometry pass. Despite 12 visible instances and 14 draw submissions, the HDR target retains its pre-pass contents (clear color from diagnostic pre-clear, or black from default initialization in GPA2-FIX-3).

The scene pass clear color (0.04, 0.06, 0.10, 1.0) → [10, 15, 26, 255] is never observed in the HDR target.

## 13. Recommended smallest next investigation
Investigate why `begin_pass(self._hdr_target, clear=True)` followed by draw calls does not write to the HDR color attachment. Focus on:

1. **Framebuffer binding in `begin_pass`**: Verify that `_use_framebuffer(self._hdr_target)` actually binds the HDR fbo for the clear and draw operations. The `_current_framebuffer` cache may skip rebinding if it incorrectly believes the HDR fbo is already bound.

2. **Clear execution**: Verify that `self._ctx.clear()` inside `begin_pass` clears the bound HDR fbo (not the screen or another framebuffer).

3. **Draw target**: Verify that `draw_indexed` calls during the scene pass render to the currently bound HDR fbo.

The most likely suspect is the `_current_framebuffer` state cache in `_use_framebuffer`, which may cause the HDR fbo to not be (re)bound when expected.

---

### Evidence key
- **VERIFIED**: Observed directly via diagnostic execution.
- **INFERRED**: Reasoned from verified facts, not directly observed.
- **UNKNOWN**: Not determined by this diagnostic.

### Prior fix status
GPA2-FIX-1, GPA2-FIX-2, and GPA2-FIX-3 remain intact. No speculative fixes were introduced. No Git commit was created.
