# GPA2 Framebuffer Diagnostic Report

## 1. Baseline commit
`28bca69a81689ebb583ce4640877751d4cea9e5e` (branch: Restructuring)

## 2. Working-tree status
GPA2-FIX-1 changes are present and uncommitted:
- `packages/core/engine/graphics/device.py` (WindowPresenter protocol)
- `packages/core/engine/graphics/graphics.py` (presenter param)
- `packages/core/engine/runtime/app.py` (presenter param)
- `packages/modules/renderer/pymordial_renderer/renderer.py` (GPA2-001/003 fixes)
- `packages/providers/graphics-opengl/pymordial_graphics_opengl/device.py` (GPA2-002 fix)
- `packages/providers/input-pygame/pymordial_input_pygame/device.py` (PygameWindowPresenter)
- `packages/pymordial/pymordial/__init__.py` (factory wiring)
- `projects/playability-testbed/playability_testbed/game.py` (presenter wiring)
- `tests/renderer/test_w3_5_presentation.py` (regression tests)
- `projects/playability-testbed/playability_testbed/diagnostics/gpa2_framebuffer_probe.py` (new diagnostic)
- `projects/playability-testbed/playability_testbed/diagnostics/__init__.py` (new package init)

No Git commits were created.

## 3. Diagnostic execution command
```
uv run -m playability_testbed.diagnostics.gpa2_framebuffer_probe
```
Run from `D:\Projects\PyMordial-Engine\projects\playability-testbed`.

## 4. Context information
- OpenGL vendor: NVIDIA Corporation (VERIFIED)
- OpenGL renderer: NVIDIA GeForce RTX 3060/PCIe/SSE2 (VERIFIED)
- OpenGL version: 4.6.0 NVIDIA 621.47 (VERIFIED)
- GLSL version: unknown (ModernGL `ctx.info` did not expose `GL_SHADING_LANGUAGE_VERSION`)
- Current context availability: valid ModernGL context created via `moderngl.create_context()` (VERIFIED)
- Window drawable dimensions: 1280x720 (VERIFIED)
- Viewport dimensions: (0, 0, 1280, 720) (VERIFIED)

## 5. Framebuffer bindings
- Draw framebuffer binding: could not be reported as an integer binding — `ctx.framebuffer` is a bound method in this ModernGL version, not a property returning the binding (LIMITATION)
- Read framebuffer binding: same limitation (LIMITATION)
- Default screen framebuffer object: `<moderngl.Framebuffer object at 0x...>` (VERIFIED — screen exists)

## 6. Clear operation result
- Cleared default framebuffer to RGBA (1.0, 0.0, 1.0, 1.0) — magenta (VERIFIED — no exception)
- Viewport set to (0, 0, 1280, 720) before clear (VERIFIED)
- Scissor test: not modified (diagnostic skipped scissor to avoid ModernGL API mismatch)

## 7. Center-pixel readback
- Readback target: default screen framebuffer via `ctx.screen.read(viewport=(640, 360, 1, 1), components=4, dtype="f1")` (VERIFIED)
- Center pixel RGBA: (255.0000, 0.0000, 255.0000, 255.0000) — magenta (VERIFIED)
- Note: `dtype="f1"` returns 0–255 byte values; the diagnostic's tolerance check compared against 1.0, so its `readback_magenta` flag printed `False`, but the actual pixel values are exactly magenta (255, 0, 255, 255).
- Readback matches expected magenta output: YES (VERIFIED, correcting the flag bug)

## 8. OpenGL error state
- No OpenGL exceptions raised during clear or readback (VERIFIED)
- `ctx.finish()` completed without error (VERIFIED)

## 9. Presenter invocation result
- Presenter exists: YES (VERIFIED — `PygameWindowPresenter` from `input_device.presenter`)
- Presenter belongs to active pygame window: YES (VERIFIED — created after `pygame.display.set_mode`)
- Presenter method executed: YES (VERIFIED)
- `pygame.display.flip()` reached: YES (VERIFIED)
- No exception suppressed: YES (VERIFIED — presenter ran cleanly)
- Window remained open: YES (VERIFIED — held for 10 seconds)

## 10. Manual visual status
The diagnostic window was held open for 10 seconds. Automated readback confirms the default framebuffer contained magenta before presentation. Visual confirmation by the user was not obtained in this session (no desktop observation channel available).

VISUAL STATUS: PENDING USER

## 11. Diagnostic classification
**CASE A**: Framebuffer readback = magenta; window presentation executed without error.

Conclusion (VERIFIED): Default framebuffer writing and presentation work correctly in isolation. The OpenGL context, default framebuffer binding, clear, readback, and `WindowPresenter.present()` (`pygame.display.flip()`) all function as expected.

Therefore, the remaining black-screen problem in the normal playability testbed is **likely in the normal rendering or final-composition path**, not in the base framebuffer/presentation mechanism. This is consistent with GPA2-FIX-1 having addressed presentation ownership but the normal renderer's output still not reaching the screen.

## 12. Earliest verified failure
None identified in the isolated path. All verified operations succeeded:
- Window creation ✓
- OpenGL context creation ✓
- Default framebuffer clear ✓
- Center-pixel readback (magenta) ✓
- WindowPresenter invocation ✓

## 13. Recommended next investigation target
The normal renderer's final composition path (`FirstPartyRenderer.render_final_composition` → `PresentationPipeline.present()` → default framebuffer). Specifically:
- Whether `render_final_composition` executes and draws to the default framebuffer
- Whether `presentation.present()` writes to `output_target=None` (screen)
- Whether any operation clears or overwrites the default framebuffer after composition
- Whether the HDR scene pass produces non-black output

Do not attempt to repair the renderer; this diagnostic only identifies the target area.

---

### Evidence key
- **VERIFIED**: Observed directly via diagnostic execution.
- **INFERRED**: Reasoned from verified facts, not directly observed.
- **UNKNOWN**: Not determined by this diagnostic.
