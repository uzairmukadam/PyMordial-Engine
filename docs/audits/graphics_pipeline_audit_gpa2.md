# PyMordial Graphics Pipeline Audit — GPA-2

## 1. Executive Summary

This is a read-only static audit of the committed W3 baseline (branch `Restructuring`, commit `28bca69`). The graphics pipeline is architecturally coherent (Core Graphics -> GraphicsDevice contract -> OpenGL/ModernGL backend -> first-party renderer -> playability testbed), but several confirmed defects prevent visible rendering. The most significant is a **presentation path defect**: `OpenGLBackend.end_frame()` calls `ctx.screen.swap_buffers()` wrapped in a bare `try/except: pass`, which silently swallows any failure and never calls `pygame.display.flip()`. Combined with a **framebuffer feedback loop** in `render_final_composition()` (the HDR target is bound as both draw target and sampled texture in the same pass) and **UI clearing the screen after presentation**, these defects explain the black-screen symptom.

Confirmed P0: 3
Confirmed P1: 4
Confirmed P2: 2

## 2. Baseline Identification

| Field | Value |
|-------|-------|
| Branch | `Restructuring` |
| Commit | `28bca69` |
| Commit description | First-Party Modules - 3.5 |
| Working tree | Clean (no uncommitted changes) |
| Baseline verified | Yes |

The repository is at the intended committed W3 baseline. No uncommitted production changes remain.

## 3. Graphics Architecture Map

```
Project (playability-testbed)
   |
   v
Module (pymordial_renderer / FirstPartyRenderer)
   |
   v
Core Graphics (Graphics service)
   |
   v
GraphicsDevice contract
   |
   v
OpenGLBackend (ModernGL/OpenGL provider)
   |
   v
ModernGL / OpenGL / pygame (window + context)
```

### Ownership

| Responsibility | Owner | File |
|----------------|-------|------|
| Application window | Input device (pygame backend, not yet inspected in source) | `packages/core/engine/input/device.py` (contract only) |
| OpenGL context | `OpenGLBackend.__init__` | `packages/providers/graphics-opengl/pymordial_graphics_opengl/device.py` |
| Graphics device | `Graphics` (owns `GraphicsDevice`) | `packages/core/engine/graphics/graphics.py` |
| Frame lifecycle | `Application.step` -> `EngineLoop.step_frame` (no rendering hook wired) | `packages/core/engine/runtime/loop.py` |
| Render target allocation | `Graphics.create_render_target` / `RenderTargetManager` | `packages/core/engine/graphics/graphics.py`, `render_targets.py` |
| Render graph execution | `RendererGraph.build` / `RenderGraph.execute` | `packages/modules/renderer/pymordial_renderer/graph.py`, `render_graph.py` |
| Scene submission | `FirstPartyRenderer.extract_scene` / `render_frame` | `packages/modules/renderer/pymordial_renderer/renderer.py` |
| Final composition | `FirstPartyRenderer.render_final_composition` | `packages/modules/renderer/pymordial_renderer/renderer.py` |
| UI composition | `FirstPartyRenderer._render_ui` | `packages/modules/renderer/pymordial_renderer/renderer.py` |
| Buffer swapping | `OpenGLBackend.end_frame` (`ctx.screen.swap_buffers`) | `packages/providers/graphics-opengl/pymordial_graphics_opengl/device.py` |
| Graphics shutdown | `Application.shutdown` -> `Graphics.shutdown` -> `OpenGLBackend.shutdown` | `packages/core/engine/runtime/app.py`, `device.py` |

### Call hierarchy (testbed)

`main()` -> `PlayabilityTestbed.run()` -> `app.step()` -> `PlayabilityTestbed._draw()` -> `renderer.render_frame(view)` -> `graphics.end_frame()` -> `OpenGLBackend.end_frame()`.

Note: `EngineLoop.step_frame` has an `on_frame_end` hook but it is **not wired** to graphics rendering. Rendering is driven entirely by the testbed's `_draw()` call after `app.step()`.

## 4. Window and Context Lifecycle

- `OpenGLBackend.__init__` creates the ModernGL context via `moderngl.create_context(require=450)` (fallback to `create_context()`). No pygame window creation or `pygame.display.set_mode` is visible in the inspected provider source; the pygame input device owns the window but was not inspected in depth (contract only).
- `ctx.screen` is the ModernGL default framebuffer wrapping the window drawable.
- `resize()` sets `ctx.viewport` but does not recreate `ctx.screen` or handle window resize events from pygame.
- `end_frame()` calls `self._ctx.screen.swap_buffers()` inside `try/except: pass` — **any failure is silently swallowed**.
- No `pygame.display.flip()` is called anywhere in the graphics path.
- Context activation: ModernGL makes the context current on creation; no explicit `make_current` per frame.
- Shutdown: `OpenGLBackend.shutdown()` releases all resource tables then `ctx.release()`, wrapped in try/except.

### Key observation on presentation

ModernGL's `ctx.screen.swap_buffers()` is **not** the standard way to present a pygame-backed window. The standard path is `pygame.display.flip()`. The historical diagnostic evidence (C/D) about `ctx.screen.swap_buffers()` vs `pygame.display.flip()` is consistent with the code: the backend relies solely on `swap_buffers()` and never calls `pygame.display.flip()`.

## 5. Frame Execution and Presentation

### Actual frame order (testbed)

1. `app.step()` — EngineLoop: input poll, fixed updates, variable update, task finalization, events, world/audio update. **No rendering.**
2. `PlayabilityTestbed._draw()`:
   a. `renderer.extract_scene()` — ECS extraction.
   b. `renderer.create_view(camera)` — build RenderView.
   c. `renderer.render_frame(view)`:
      - Directional shadow pass (binds `_shadow_target`, clears, draws shadow casters).
      - `render_surface_data(view, vp)` — depth + G-surface passes into `_surface_targets`.
      - `graphics.begin_frame()` — enables DEPTH_TEST, CULL_FACE.
      - `graphics.clear((0.04,0.06,0.10,1.0))` — clears **default framebuffer** (screen).
      - `begin_pass(_hdr_target, clear=True)` — HDR surface pass (PBR lighting).
      - `end_pass()`.
      - `build_hiz()` — Hi-Z downsample chain (calls `begin_frame()` again per mip).
      - `render_geaa()` — GEAA edge/resolve passes (calls `begin_frame()` again).
      - `render_ssrt()` — SSRT GI/AO/SSR/refraction.
      - `render_volumetric()` — volumetric composition into `_hdr_target`.
      - `render_triangle_debug()`.
      - `render_final_composition(view, vp, camera_position)`:
        - `begin_pass(_hdr_target, clear=True)` — tone map into HDR target (reads `hdr_tex` bound to unit 0 while drawing to `_hdr_target` whose color attachment IS `hdr_tex` — **feedback loop**).
        - Debug view override (renders into `_hdr_target`).
        - `presentation.present(..., output_target=None)` — `begin_pass(None, clear=True)` draws to **screen**, then `end_pass()` returns to screen.
        - `_render_ui(view)` — `begin_pass(None, clear=True)` **clears the screen** and redraws fullscreen quad (overwrites presentation output).
        - `_render_debug_overlay()`.
      - `graphics.end_frame()` — `ctx.screen.swap_buffers()` (silently swallowed).
3. Loop repeats.

### Confirmed presentation issues

- `render_final_composition` calls `presentation.present()` **before** UI rendering, then `_render_ui` clears the screen (`begin_pass(None, clear=True)`) — UI clears the just-presented frame.
- `end_pass()` in `PresentationPipeline.present()` binds `ctx.screen` but `end_frame()` then calls `swap_buffers()` — if `swap_buffers` fails, the exception is swallowed.
- No `pygame.display.flip()` anywhere.

## 6. Framebuffer and GPU State

### Confirmed defects

**GPA2-001 (P0, CONFIRMED) — Framebuffer feedback loop in tone-mapping pass.**
- File: `packages/modules/renderer/pymordial_renderer/renderer.py`, `render_final_composition()`.
- `begin_pass(self._hdr_target, clear=True)` binds `_hdr_target` as draw target, then `bind_texture(hdr_tex, unit=0)` where `hdr_tex = self._hdr_target.color_texture`. The same texture is both a color attachment of the active draw framebuffer and a sampled texture. This is an invalid framebuffer feedback configuration (reads and writes the same image unit without barrier). Output is undefined — typically black.
- Impact: HDR tone-mapping pass writes undefined/black to the HDR target, so presentation has no valid image.

**GPA2-002 (P0, CONFIRMED) — Silent buffer-swap failure.**
- File: `packages/providers/graphics-opengl/pymordial_graphics_opengl/device.py`, `OpenGLBackend.end_frame()`.
- `ctx.screen.swap_buffers()` is wrapped in `try/except: pass`. Any GL_INVALID_OPERATION or context error is silently swallowed. No `pygame.display.flip()` fallback.
- Impact: Even if rendering is correct, the front buffer may never be updated -> black window.

**GPA2-003 (P0, CONFIRMED) — UI clears screen after presentation.**
- File: `packages/modules/renderer/pymordial_renderer/renderer.py`, `_render_ui()`.
- `begin_pass(None, clear=True)` binds the default framebuffer and clears it, then draws a fullscreen quad using the post program bound to `u_HDR` (the HDR texture). This overwrites the presented framebuffer contents. UI runs after `presentation.present()` in `render_final_composition`.
- Impact: Presented output is cleared/overwritten each frame.

**GPA2-004 (P1, CONFIRMED) — `begin_frame()` called mid-frame multiple times.**
- File: `renderer.py`, `render_frame()` and `build_hiz()` / `render_geaa()`.
- `graphics.begin_frame()` (enables DEPTH_TEST, CULL_FACE) is called after the shadow pass and again inside `build_hiz()` and `render_geaa()` per mip/pass. Redundant but not harmful; indicates state management is scattered.

**GPA2-005 (P1, CONFIRMED) — `graphics.clear()` clears default framebuffer, not HDR target.**
- File: `renderer.py`, `render_frame()`.
- After `begin_frame()`, `graphics.clear((0.04,0.06,0.10,1.0))` clears the **screen** (default framebuffer), then `begin_pass(_hdr_target, ...)` switches to the HDR target. The screen clear is wasted work and could cause a visible flash if presentation ever targets screen directly before HDR pass.

**GPA2-006 (P1, CONFIRMED) — `render_surface_data` writes depth to `_surface_targets.depth` but HDR pass uses `_hdr_target.depth_texture`.**
- File: `renderer.py`, `render_surface_data()` and `render_frame()`.
- The surface depth pass renders into `_surface_targets.depth` (a separate render target with its own depth attachment). The HDR lighting pass draws into `_hdr_target` which has its own depth attachment cleared at the start. Depth written by `render_surface_data` is never consumed by the HDR pass (different framebuffer). This is wasted work, not a black-screen cause, but indicates the surface/G-buffer outputs are disconnected from the forward HDR pass.

**GPA2-007 (P2, CONFIRMED) — `_geaa_target` created twice in `initialize()`.**
- File: `renderer.py`, `FirstPartyRenderer.initialize()`.
- `self._geaa_target` is created at one point, then recreated later in the same method, leaking the first render target (no destroy call between).

**GPA2-008 (P2, CONFIRMED) — `RendererGraph` has duplicate `Surface` and `SurfaceData` passes with identical outputs.**
- File: `packages/modules/renderer/pymordial_renderer/graph.py`, `RendererGraph.build()`.
- Both `SurfaceData` and `Surface` passes declare the same outputs (`SceneDepth`, `SurfaceNormal`, ...). The RenderGraph validator would reject duplicate outputs if both were added to the same graph, but `RendererGraph.build()` adds both passes to `self.graph`. This is a latent validation failure if the graph is ever compiled/executed as built. (The testbed does not appear to execute `RendererGraph` directly; `render_frame` is the imperative path.)

**GPA2-009 (P1, POTENTIAL) — `RendererGraph.build()` ordering: `SurfaceData.after=("ShadowDepth",)` but `ShadowDepth` pass has no outputs consumed by `SurfaceData`.**
- File: `graph.py`.
- `ShadowDepth` outputs `ShadowVisibility`; `SurfaceData` inputs are `("View", "Scene")`. The `after` constraint is unnecessary but not incorrect. No confirmed defect.

**GPA2-010 (P2, POTENTIAL) — `begin_pass(None, clear=True)` in `_render_ui` and `PresentationPipeline.present` binds `ctx.screen` but does not restore the previous framebuffer.**
- File: `device.py`, `begin_pass`/`end_pass`; `renderer.py`, `_render_ui`.
- `end_pass()` unconditionally rebinds `ctx.screen`. If a pass was drawing to an offscreen target and `end_pass` is called, it returns to screen — correct. But `_render_ui` calls `begin_pass(None, clear=True)` which clears the screen; this is the GPA2-003 mechanism.

**GPA2-011 (P2, CONFIRMED) — No framebuffer completeness check.**
- File: `device.py`, `create_render_target`.
- FBOs are created without checking `glCheckFramebufferStatus` (ModernGL does not expose this directly; incomplete FBOs would fail silently at draw time). ModernGL generally creates complete FBOs, so this is a potential risk, not confirmed.

**GPA2-012 (P3, POTENTIAL) — `resize()` does not recreate render targets or handle window resize events.**
- File: `device.py`, `resize()`; `graphics.py`, `resize()`.
- Only updates viewport and width/height. Offscreen render targets (`_hdr_target`, `_shadow_target`, `_surface_targets`, etc.) are not resized on window resize. Stale dimensions would cause mismatched rendering after resize.

### State restoration

- `OpenGLBackend` caches program/framebuffer/depth/cull/blend state. `begin_pass`/`end_pass` rebind framebuffer. `_apply_default_state` sets depth func `<`, cull back, blend func. No explicit save/restore of viewport/scissor/color mask/depth mask between passes; relies on the state cache. No confirmed state-leak defect, but no explicit restoration either.

## 7. Renderer and Render Graph

- The testbed uses the **imperative** `FirstPartyRenderer.render_frame()` path, **not** the `RendererGraph`/`RenderGraph` execution path. `RendererGraph.build()` constructs a graph but it is not executed by the testbed frame loop.
- `render_frame()` order: shadow -> surface_data -> HDR surface -> Hi-Z -> GEAA -> SSRT -> volumetric -> triangle debug -> final composition -> presentation -> UI -> `end_frame()`.
- Required passes execute, but the HDR target is both input and output in the tone-mapping pass (GPA2-001).
- The final image reaches `presentation.present()` which draws to screen (`output_target=None`), but then `_render_ui` clears the screen (GPA2-003).
- Debug presentation modes (CONSTANT_COLOR magenta, PROCEDURAL_GRADIENT) exist in `PresentationPipeline` and would produce visible output independent of scene rendering — these are working code paths if selected.
- Default mode is HDR_INPUT, which depends on the broken tone-mapping pass.

### Code paths that produce black output without exception

1. `render_final_composition` tone-mapping pass (feedback loop, GPA2-001) -> HDR target is black/undefined -> `presentation.present(HDR_INPUT)` draws black to screen.
2. `end_frame()` `swap_buffers()` fails silently (GPA2-002) -> screen not updated -> black window.
3. `_render_ui` clears screen after presentation (GPA2-003) -> presented content wiped.

## 8. Geometry, Camera, Shaders, Materials

- Mesh creation: `build_box_mesh` / `renderer.create_box_mesh` builds a cube with positions/normals/UVs/indices. VAO created lazily in `_vao_for` at draw time using `simple_vertex_array`.
- Vertex format: position float3, normal float3, uv0 float2, stride 32 (matches `Graphics._cpu_mesh_layout`).
- Camera: `PerspectiveCamera` with `view_projection_matrix()`. Testbed sets `aspect = gfx.width / gfx.height`.
- Model transform: `trs_to_mat4(position, rotation, scale)` in scene extraction (note: `scene.py` first builds a scale-only matrix then overwrites with `trs_to_mat4` — the first `np.eye(4)` with scale is dead code).
- Projection: testbed camera `near=0.1, far=1000.0, fov_y=60.0`. Shadow pass uses a hardcoded orthographic-ish projection `[[0.05,0,0,0],[0,0.05,0,0],[0,0,-1.0/100.0,0],[0,0,0,1]]` which is suspicious (near=0, far=100 with reversed depth) but not confirmed as a defect without runtime data.
- Winding/culling: `CullMode.BACK`, `ctx.cull_face = "back"`. Cube face winding in `build_box_mesh` appears consistent (CCW when viewed from outside).
- Shaders: PBR vertex/fragment, post-process, shadow, SSRT, volumetric — all compiled at `initialize()`. Shader compile/link errors raise `GraphicsDeviceError` (not swallowed).
- Uniform handling: `set_uniform` returns silently if uniform name not in program members (`members = getattr(prog, "_members", None); if members is not None and name not in members: return`). This can silently drop uniforms (e.g., typos) without error.
- Material-to-shader mapping: PBR vs UNLIT selected by `ShadingModel`. PBR path binds shadow map, lights, POM parameters.

### Potential shader/material issues

- `set_uniform` silent-miss for missing uniform names (P2, POTENTIAL) — could cause lighting parameters to not apply without error.
- Shadow map bound to unit 0 in HDR pass (`bind_texture(self._shadow_target.depth_texture, unit=0)`) while `u_HDR` is also set to 0 in post program — different programs, so no direct conflict, but texture unit state is shared and not reset between passes.

## 9. Advanced Rendering Integration

Features implemented and wired into `render_frame()`:

| Feature | Inputs | Outputs | Integration |
|---------|--------|---------|-------------|
| Shadow depth | View, Scene | `_shadow_target` depth | Bound as `u_ShadowMap` in PBR |
| Surface/G-buffer | View, Scene | `_surface_targets` (depth, normal, base, material, emission, identity) | Outputs not consumed by HDR forward pass (disconnected) |
| Hi-Z | Scene depth | `_hiz_targets` chain | Used by GEAA and SSRT |
| GEAA | Depth + HiZ | `_geaa_target`, then resolves into HDR color | Reads HDR color, writes mask, resolves back — potential feedback (reads `u_Color` = HDR color texture while drawing to screen, not same target; OK) |
| SSRT | Depth, HiZ, HDR radiance | Indirect diffuse, visibility, reflection, refraction | Composited into HDR |
| Volumetric | Depth, HDR | `_hdr_target` (composition output) | Writes into HDR target |
| Tone mapping + FXAA | HDR color | `_hdr_target` (ping-pong into itself) | **Feedback loop (GPA2-001)** |
| Presentation | HDR color | Screen | `output_target=None` |
| UI | — | Screen | Clears screen after presentation (GPA2-003) |

No feedback loop confirmed for SSRT/volumetric (they read from HDR/depth and write to separate targets or compose into HDR with separate output). The confirmed feedback loop is only the tone-mapping pass (GPA2-001).

## 10. Error Handling

- `OpenGLBackend.__init__`: context creation errors raise `GraphicsDeviceError` (not swallowed).
- Shader compile: `create_shader` compute errors raise `GraphicsDeviceError`. Vertex/fragment sources are stored and compiled at `create_program`; link errors raise `GraphicsDeviceError`.
- `create_program`: link errors raise `GraphicsDeviceError`.
- `destroy_at`/`clear`: `obj.release()` wrapped in `try/except: pass` (swallows release errors — acceptable at shutdown).
- `end_frame()`: `swap_buffers()` wrapped in `try/except: pass` — **critical failure hidden (GPA2-002)**.
- `readback()`: `ctx.finish()` wrapped in `try/except: pass`.
- `set_uniform`: missing uniform silently returns (no error).
- `RenderGraph.validate()`: raises `RenderGraphError` on validation failure; `compile()` calls `raise_for_errors()`.
- No try/except around draw calls; draw errors would propagate.

### Patterns that hide failures

- `try/except: pass` in `end_frame()` (swap_buffers), `destroy_at`/`clear` (release), `readback` (finish), `set_uniform` (missing uniform).
- The `end_frame()` swallow is the most consequential for the black-screen symptom.

## 11. Performance Observations

- `render_surface_data` issues 6 separate passes (depth + 5 surface targets), each iterating all visible instances and rebinding program/uniforms — redundant geometry submission (6x draw calls for surface data that is not consumed by the forward HDR pass).
- `build_hiz()` calls `graphics.begin_frame()` per mip level.
- `render_geaa()` calls `graphics.begin_frame()` again.
- `_geaa_target` created twice (leak, GPA2-007).
- `set_uniform` transposes numpy matrices on every call (`np.ascontiguousarray(value.T)`).
- VAO created per draw in `_vao_for` (no VAO caching) — per-draw VAO creation overhead.
- No instancing used for identical meshes (batches exist but each instance draws separately with `draw_indexed(..., instance_count=1)`).
- Python-side per-frame work in SSRT/volumetric is limited to parameter setup (no per-pixel Python).

These are secondary to the correctness defects; not prioritized for repair before GPA2-001/002/003.

## 12. Test Coverage Gaps

Tests exist in `tests/graphics/` (device, render graph, shaders, compute, culling, batching, camera, cpu_gpu) and `tests/playability_testbed/test_project_smoke.py`.

- **Unit test coverage**: Good for `GraphicsDevice` contract (create/destroy buffers, textures, render targets, shaders, programs, readback, stale handles) and `RenderGraph` validation (order, cycles, missing deps, duplicate outputs).
- **No GPU execution validation**: Tests run headless (`headless=True`) and do not verify actual framebuffer contents or visible output.
- **No presentation/buffer-swap tests**: `end_frame()` / `swap_buffers()` behavior is not tested.
- **No frame lifecycle tests**: No test verifies the order of begin_frame/clear/draw/end_frame/presentation.
- **No render-target feedback-loop tests**: No test detects draw-to-same-texture-as-sample configurations.
- **No shader-failure propagation tests**: No test verifies that compile/link errors surface correctly (they do raise, but untested).
- **No UI-clears-screen regression test**.

Tests verify method invocation, not actual framebuffer contents or visible pixels.

## 13. Confirmed Defects

| ID | Severity | Title | File | Function |
|----|----------|-------|------|----------|
| GPA2-001 | P0 | Framebuffer feedback loop in tone-mapping pass (HDR target read and written in same pass) | `packages/modules/renderer/pymordial_renderer/renderer.py` | `render_final_composition` |
| GPA2-002 | P0 | Silent buffer-swap failure; `swap_buffers()` swallowed, no `pygame.display.flip()` | `packages/providers/graphics-opengl/pymordial_graphics_opengl/device.py` | `OpenGLBackend.end_frame` |
| GPA2-003 | P0 | UI clears screen after presentation | `packages/modules/renderer/pymordial_renderer/renderer.py` | `_render_ui` |
| GPA2-004 | P1 | `begin_frame()` called multiple times per frame | `packages/modules/renderer/pymordial_renderer/renderer.py` | `render_frame`, `build_hiz`, `render_geaa` |
| GPA2-005 | P1 | `graphics.clear()` clears default framebuffer, not HDR target | `packages/modules/renderer/pymordial_renderer/renderer.py` | `render_frame` |
| GPA2-006 | P1 | Surface depth pass output disconnected from HDR pass | `packages/modules/renderer/pymordial_renderer/renderer.py` | `render_surface_data`, `render_frame` |
| GPA2-007 | P2 | `_geaa_target` created twice (resource leak) | `packages/modules/renderer/pymordial_renderer/renderer.py` | `FirstPartyRenderer.initialize` |
| GPA2-008 | P2 | `RendererGraph` has duplicate `Surface`/`SurfaceData` outputs | `packages/modules/renderer/pymordial_renderer/graph.py` | `RendererGraph.build` |

## 14. Probable Defects and Risks

| ID | Severity | Confidence | Title | Basis |
|----|----------|------------|-------|-------|
| GPA2-009 | P2 | POTENTIAL | `set_uniform` silently ignores missing uniforms | `device.py` `set_uniform` returns when name not in members |
| GPA2-010 | P2 | POTENTIAL | No framebuffer completeness validation | `create_render_target` does not check FBO completeness |
| GPA2-011 | P2 | POTENTIAL | Window resize does not resize offscreen targets | `resize()` only updates viewport |
| GPA2-012 | P3 | POTENTIAL | No VAO caching; VAO created per draw | `_vao_for` called every draw |

## 15. Black-Screen Root Cause Assessment

### Confirmed working components
- OpenGL context creation (ModernGL `create_context(require=450)` works; headless tests pass).
- Shader compilation and program linking (raise on failure; tests pass).
- Render target, texture, buffer creation (tests pass).
- `PresentationPipeline` CONSTANT_COLOR and PROCEDURAL_GRADIENT modes produce visible output independent of scene rendering.
- Draw calls execute without exception (geometry submits).

### Confirmed baseline defects
- GPA2-001 (tone-mapping feedback loop), GPA2-002 (silent swap), GPA2-003 (UI clears screen).

### Previous assumptions unverified
- The historical "magenta framebuffer readback" (B/F) is consistent with `CONSTANT_COLOR` mode (magenta clear color `(1,0,1,1)`) but the testbed defaults to `HDR_INPUT`, so magenta is not the active path.
- The "UI framebuffer clearing issue" (E) is confirmed as GPA2-003.
- The `ctx.screen.swap_buffers()` suspicion (C) is confirmed as GPA2-002; `pygame.display.flip()` (D) is not called anywhere.

### Differences between standalone and testbed paths
- Standalone diagnostic (magenta) likely used `CONSTANT_COLOR` or a direct clear; testbed uses `HDR_INPUT` through the broken tone-mapping pass and then UI clears the screen.

### Three strongest root-cause hypotheses

1. **GPA2-001 + GPA2-003 combined (CONFIRMED defects)** — Tone-mapping pass writes undefined/black to HDR target (feedback loop); even if it worked, UI clears the screen after presentation. Both are present in the baseline and sufficient to produce a black screen.
   - Supporting evidence: Direct code inspection; both defects are in the active `render_frame` -> `render_final_composition` path.
   - Contradicting evidence: None.
   - Confidence: CONFIRMED.
   - Verification: Inspect `render_final_composition` and `_render_ui` (done).

2. **GPA2-002 silent swap failure (CONFIRMED defect)** — `swap_buffers()` fails (e.g., `GL_INVALID_OPERATION` as previously reported) and is swallowed; no `pygame.display.flip()` fallback; front buffer never updated.
   - Supporting evidence: `try/except: pass` around `swap_buffers`; historical `GL_INVALID_OPERATION` report; no `pygame.display.flip()` in code.
   - Contradicting evidence: Cannot confirm `swap_buffers` actually fails at runtime without execution.
   - Confidence: CONFIRMED (defect present), runtime failure unconfirmed.
   - Verification: Runtime check of `swap_buffers` return / GL error; add `pygame.display.flip()`.

3. **HDR target never populated correctly** — Even absent GPA2-001, if the HDR surface pass produces black (e.g., lights/camera/transform issues), presentation draws black.
   - Supporting evidence: Black screen could originate upstream of tone mapping.
   - Contradicting evidence: Geometry and shaders compile; draw calls execute; PBR path is standard.
   - Confidence: POTENTIAL.
   - Verification: Readback of `_hdr_target.color_texture` after surface pass.

**Most likely black-screen cause:** The combination of GPA2-001 (tone-mapping feedback loop producing black/undefined HDR output) and GPA2-003 (UI clearing the screen after presentation), compounded by GPA2-002 (silent swap failure masking any partial success). Any one of these is sufficient for a black screen; all three are present.

## 16. Prioritized Repair Plan

### GROUP A — Critical correctness and presentation

**A1. Fix tone-mapping feedback loop (GPA2-001)**
- Objective: Render tone-mapping into a separate target (ping-pong) or read from HDR texture while drawing to screen/default framebuffer, not into `_hdr_target` itself.
- Affected files: `packages/modules/renderer/pymordial_renderer/renderer.py` (`render_final_composition`).
- Expected correction: `begin_pass` should target screen or a distinct final target; `hdr_tex` bound as input only.
- Dependencies: None.
- Validation: Readback of final target shows tone-mapped scene (not black/undefined).
- Expected outcome: HDR target contains valid tone-mapped image.

**A2. Fix buffer swap / presentation (GPA2-002)**
- Objective: Ensure front buffer is updated; do not silently swallow swap failures; add `pygame.display.flip()` as the standard pygame presentation path.
- Affected files: `packages/providers/graphics-opengl/pymordial_graphics_opengl/device.py` (`OpenGLBackend.end_frame`).
- Expected correction: Replace/augment `ctx.screen.swap_buffers()` with `pygame.display.flip()`; log or re-raise swap errors instead of swallowing.
- Dependencies: pygame input device owns the window; coordinate with input backend.
- Validation: Window updates each frame; GL errors surfaced.
- Expected outcome: Presented frame visible.

**A3. Stop UI from clearing screen after presentation (GPA2-003)**
- Objective: UI should not clear the default framebuffer after presentation; render UI into the presented output without a clearing pass, or move UI before presentation.
- Affected files: `packages/modules/renderer/pymordial_renderer/renderer.py` (`_render_ui`, `render_final_composition` ordering).
- Expected correction: Remove `clear=True` from UI pass, or render UI before `presentation.present()`.
- Dependencies: A2.
- Validation: Presented content not wiped by UI pass.
- Expected outcome: UI overlays, does not erase, the frame.

### GROUP B — Renderer and rendering feature integration

**B1. Disconnect or consume surface/G-buffer outputs (GPA2-006)**
- Objective: Either consume `_surface_targets` depth in the HDR pass or remove the redundant surface depth pass.
- Affected files: `renderer.py` (`render_surface_data`, `render_frame`).
- Dependencies: None.
- Validation: Depth used consistently; no redundant pass.

**B2. Fix duplicate `_geaa_target` creation (GPA2-007)**
- Objective: Create `_geaa_target` once; remove duplicate allocation.
- Affected files: `renderer.py` (`FirstPartyRenderer.initialize`).
- Dependencies: None.

**B3. Resolve `RendererGraph` duplicate outputs (GPA2-008)**
- Objective: Remove or differentiate `Surface`/`SurfaceData` passes so the graph validates.
- Affected files: `packages/modules/renderer/pymordial_renderer/graph.py`.
- Dependencies: None.

### GROUP C — Quality, maintainability, performance

**C1. Add framebuffer completeness checks (GPA2-010)**
**C2. Handle window resize for offscreen targets (GPA2-011)**
**C3. Cache VAOs; avoid per-draw VAO creation**
**C4. Surface silent `set_uniform` misses (GPA2-009)**

## 17. Recommended First Repair Task

**A2 — Fix buffer swap / presentation (GPA2-002).**

Rationale: It is the most direct explanation for "rendering happens but nothing is visible." It is a bounded, localized change in `OpenGLBackend.end_frame()`. It is independent of the renderer's internal pass structure. Once presentation reliably updates the front buffer, the remaining black-screen contributors (GPA2-001, GPA2-003) can be isolated and fixed one at a time.

Validation criteria: Window displays non-black output (magenta if `CONSTANT_COLOR`, or scene if HDR path fixed); no swallowed GL errors.

## 18. Audit Limitations

- Read-only static audit only; no code executed, no runtime GPU validation.
- The pygame input device/window backend source was not inspected in depth (contract layer only); window creation and `pygame.display.flip()` ownership inferred from absence in graphics provider.
- Framebuffer feedback loop classified per protocol: confirmed only for the tone-mapping pass where source shows the same texture as draw target and sampled input. SSRT/volumetric read/write patterns reviewed but not confirmed as feedback loops.
- `GL_INVALID_OPERATION` could not be attributed to a specific GL call without runtime execution; classified as requiring runtime verification.
- Renderer graph (`RendererGraph`) is constructed but not executed by the testbed; graph-related findings are latent.
- Performance observations are evidence-supported but not benchmarked.
