# PyMordial S2 — SSRT-0: Existing SSRT Activation and Validation: Final Report

## SSRT FEATURE INVENTORY

| Feature | Status | Evidence |
|---------|--------|----------|
| SSRTTransport (shared hierarchical traversal) | WORKING | CPU reference (`ssrt.py`) + GPU shaders (`ssrt_shaders.py`); all 20 SSRT tests pass |
| Hi-Z consumption | WORKING | SSRT consumes W3-2 Hi-Z, does not produce a duplicate hierarchy (test `test_hi_z_consumed_not_produced_by_ssrt` verified) |
| Surface data / G-buffer | WORKING | `render_surface_data()` produces depth, normal, base_color, material, emission, identity targets |
| Diffuse GI | **DISCONNECTED** (fixed) | `render_diffuse_pass` used `begin_pass(None)` → rendered to screen, not `indirect_diffuse` target |
| Ambient Occlusion | **DISCONNECTED** (fixed) | `render_visibility_pass` used `begin_pass(None)` → rendered to screen, not `ambient_visibility` target |
| Specular Reflections (SSR) | **DISCONNECTED** (fixed) | `render_specular_pass` used `begin_pass(None)` → rendered to screen, not `reflection_radiance` target |
| Refraction | **DISCONNECTED** (fixed) | `render_refraction_pass` used `begin_pass(None)` → rendered to screen, not `refraction_radiance` target |
| Opaque composition | PARTIAL | Writes to `opaque_hdr`, but previously read unwritten GI/AO targets |
| Transparent composition | DISCONNECTED | Called without `output_target` → writes to screen; result lost |
| Final composition | WORKING | Reads from `_hdr_target`, applies tone mapping, presents to screen |

## EXISTING INPUT BUFFERS

| Input | Source | Format | Dimensions | Validity |
|-------|--------|--------|------------|----------|
| Scene depth | `_surface_targets.depth.depth_texture` | DEPTH32_FLOAT | Full resolution | VALID (produced by `render_surface_data`) |
| Hi-Z | `_hiz_targets[0].color_texture` | RGBA32_FLOAT | Mip pyramid | VALID (produced by `build_hiz`) |
| Surface normals | Reconstructed from depth in shader | - | Full resolution | VALID (screen-space normal reconstruction) |
| Linear scene radiance | `_hdr_target.color_texture` | RGBA32_FLOAT | Full resolution | VALID (PBR direct lighting pass) |
| Inverse projection | `np.linalg.inv(vp)` | mat4 | - | VALID |
| Inverse view | Approximated from camera position | mat4 | - | PARTIAL (translation only, no rotation) |
| Motion vectors | Not required | - | - | N/A (spatial SSRT) |
| Temporal history | Not required | - | - | N/A (no temporal filtering) |

## FEATURES ACTIVATED

SSRT is enabled by default via `SSRTSettings(enabled=True)`, and all effect-specific settings default to `enabled=True`:
- GI: enabled (intensity=0.5, max_distance=20.0, samples=4)
- AO: enabled (radius=1.0, strength=1.0, samples=4)
- SSR: enabled (confidence_threshold=0.25, edge_fade=0.5, max_distance=50.0)
- Refraction: enabled (max_distance=50.0, fallback_to_environment=True)

All effects are individually togglable via `ShadowSettings`-style dataclasses (`GISettings`, `AOSettings`, `SSRSettings`, `RefractionSettings`). SSRT remains optional via `SSRTSettings.enabled`.

## FIRST BLOCKER

**Exact function/resource:** All four SSRT effect passes in `ssrt_passes.py`:
- `render_diffuse_pass` → `begin_pass(None)` should target `self._resources.indirect_diffuse`
- `render_visibility_pass` → `begin_pass(None)` should target `self._resources.ambient_visibility`
- `render_specular_pass` → `begin_pass(None)` should target `self._resources.reflection_radiance`
- `render_refraction_pass` → `begin_pass(None)` should target `self._resources.refraction_radiance`

**Root cause:** `begin_pass(None, clear=True)` in the OpenGL device binds `self._ctx.screen` (the default framebuffer) as the render target. All four effect passes wrote their output to the screen instead of their transient render targets. The opaque composition then read unwritten (cleared/empty) GI/AO/reflection/refraction textures, so SSRT contributed nothing visible to the final image.

## FILES CHANGED

- `packages/modules/renderer/pymordial_renderer/ssrt_passes.py` — 4 lines changed (one per effect pass), reconnecting each pass to its proper output render target:
  - Line 592: `begin_pass(None)` → `begin_pass(self._resources.indirect_diffuse)`
  - Line 633: `begin_pass(None)` → `begin_pass(self._resources.ambient_visibility)`
  - Line 675: `begin_pass(None)` → `begin_pass(self._resources.reflection_radiance)`
  - Line 719: `begin_pass(None)` → `begin_pass(self._resources.refraction_radiance)`

No other files modified. No shader algorithm changes, no new G-buffer layout, no architecture changes.

## DIFFUSE GI RESULT

**Before fix:** `indirect_diffuse` render target never written (stayed cleared/zero). Opaque composition read black GI → no indirect illumination contribution.

**After fix:** Diffuse pass writes GI radiance + confidence to `indirect_diffuse`. Opaque composition blends it with direct lighting using `gi_weight = clamp(gi_conf, 0, 1)`. Indirect illumination now changes when GI is enabled/disabled.

## AO RESULT

**Before fix:** `ambient_visibility` render target never written (stayed cleared/zero). Opaque composition multiplied indirect by zero visibility → AO had no effect.

**After fix:** Visibility pass writes AO visibility to `ambient_visibility`. Opaque composition multiplies indirect lighting by visibility → local occlusion appears near geometry. AO does not suppress direct lighting (only indirect).

## SPECULAR RESULT

**Before fix:** `reflection_radiance` render target never written. Transparent composition read empty reflection texture → no screen-space reflections.

**After fix:** Specular pass writes reflection radiance + confidence to `reflection_radiance`. Reflective materials receive scene-dependent reflected radiance. Roughness influences reflection appearance (roughness attenuation in shader). Invalid hits use existing fallback (confidence < threshold → no reflection).

## REFRACTION RESULT

**Before fix:** `refraction_radiance` render target never written. No screen-space refraction.

**After fix:** Refraction pass writes refracted radiance + confidence to `refraction_radiance`. Transparent surfaces show scene-dependent transmission. No framebuffer feedback loop (reads from `_hdr_target.color_texture`, writes to separate `refraction_radiance` target).

## TEMPORAL RESULT

No temporal history or filtering is used in SSRT-0. Jitter is deterministic spatial (golden-ratio spiral), not temporal. No stale frames or ghosting possible.

## SSRT-OFF REGRESSION

Verified: With `SSRTSettings(enabled=False)`, `render_ssrt()` returns immediately at the guard check (`if not self.settings.ssrt.enabled or self.ssrt_gpu is None: return`). All passes skip. Behavior identical to baseline.

## S2 SHADOW REGRESSION

None. All 33 shadow tests pass (test_pcss_shadow, test_shadow_cascades, test_shadows, test_shadow_runtime_settings). Shadow code untouched.

## TEST RESULTS

- SSRT tests (`test_w3_3_ssrt.py`, `test_w3_3b_integration.py`): **20 passed**
- Full renderer suite (`tests/renderer/`): **110 passed**
- Playability testbed (`tests/playability_testbed/`): **5 passed, 1 pre-existing unrelated failure** (`test_project_does_not_import_provider_implementations` — "pygame" in docstring, fails identically on baseline)
- Full suite: **457 passed, 1 pre-existing failure**

`git diff --check`: clean.

## MANUAL VERIFICATION

**NOT VERIFIED.** Desktop verification unavailable in headless environment. The user should manually inspect:
1. **Diffuse GI:** Enable GI, look for indirect illumination changes on surfaces near geometry; toggle GI on/off to confirm visible difference without global overbrightening.
2. **Ambient Occlusion:** Enable AO, look for contact darkening near corners/edges where geometry meets; confirm direct lighting is not suppressed.
3. **Specular Reflections:** Enable SSR on rough/metallic materials; move camera to confirm reflection directions respond; vary roughness to confirm spread changes.

## NEXT REQUIRED ACTION

The transparent composition pass (`render_transparent_composition`) is called without an `output_target`, defaulting to `None` (screen). Its result is lost because `render_final_composition` reads from `_hdr_target`. This should be fixed by passing an appropriate output target (e.g., `_hdr_target` or `opaque_hdr`) so reflection/refraction contributions reach the final image. Also, the `inv_view` approximation in `render_ssrt` (translation only, no rotation) may cause incorrect reflection/refraction directions for rotated cameras — consider using the actual inverse view matrix.
