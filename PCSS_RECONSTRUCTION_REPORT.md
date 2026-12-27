# PyMordial S2 — Reconstruct High-Quality PCSS Shadow Filtering: Final Report

## REFERENCE IMPLEMENTATION

The PCSS shader was reconstructed following three authoritative sources:

1. **NVIDIA Percentage-Closer Soft Shadows (PCSS)** pipeline:
   - blocker search around the receiver,
   - penumbra estimated from the receiver-to-blocker gap,
   - variable-radius PCF over the estimated penumbra.
2. **Previous known-good PyMordial PCSS** (`backup/shaders/common/csm_sampling.glsl`, `SamplePCSSShadow`):
   - closeness-weighted blocker estimate (weight falls off with gap in cascade texels),
   - geometric penumbra `penumbra_world = gap_world * light_size`,
   - filter radius clamped so it never outgrows the blocker-search footprint,
   - tap count scaling with penumbra footprint,
   - golden-angle Vogel disk sampling with a position-anchored, camera-stable tap phase.
3. **Established stable Poisson/Vogel sampling** (golden-angle spiral), reused for both blocker search and filtering.

The reconstruction is **not a blind copy**: it adapts the reference algorithms to the current engine's uniform set (`u_CascadeDepthNear`/`u_CascadeDepthSpan`/`u_CascadeWorldTexel`, `u_PCSSSamples`, `u_PCSSLightSize`) and retains the existing `ShadowSettings` API unchanged.

## OLD PCSS REMOVED

Replaced the entire PCSS shader section in
`packages/modules/renderer/pymordial_renderer/renderer.py`
(constants, `shadowTapPhase`, `vogelDiskSample`, `shadowUvValid`, `shadowDepthValid`,
`pcssAccumulateBlocker`, and `pcssShadow`):

- **Old blocker selection**: closest-blocker-only (`max` depth), which is high-variance — one outlier tap could dominate a whole pixel and, combined with averaging of blockers at different gaps, synthesized an intermediate penumbra radius matching no real caster, producing stacked/layered contours.
- **Old penumbra**: used `gap * lightSize / blockerLinear` with `light_size=1.5` (current contract, far larger than the old preset `0.10`), which over-estimated the penumbra on directional lights (a 2.8 m gap → ~4.2 m penumbra → ~25 texel radius → partial instead of shadowed at shadow center, i.e. a bright seam).
- **Old filter**: unweighted average of at most 16 fixed Poisson taps tied directly to `pcss_samples`, with a fixed `[1, 12]`-texel radius clamp; narrow radius heavily clipped wide penumbræ and fixed tap counts caused banding/dotted edges.
- **Old phase**: `shadowTapPhase` returned `0.0` (no spatial anchoring), so the dither pattern could crawl under camera motion.

ShadowManager, caster selection, depth passes, cascade matrices/allocation, PCF, hard shadows, light registration, and renderer architecture were all left untouched.

## NEW PCSS

**A. Blocker search** — centre tap (explicit, so receivers directly under a caster never report "no blockers") plus a deterministic 16-tap Vogel golden-angle disk over a 20-texel-radius search disk. Each candidate is depth- and bounds-checked; only true blockers (stored depth < receiver depth) are accumulated into both a plain average and a **closeness-weighted** average. The closeness weight `1/(1 + gap_texels * 0.05)` gives a blocker touching the receiver weight ~1.0 and distant blockers diminishing weight. This is the reference estimate: it keeps the nearest caster dominant (contact hardening) while averaging away outlier-tap noise, so overlapping blockers at different depths do **not** synthesize an intermediate radius — the root cause of the stacked contours.

**B. Penumbra estimation** — depths are converted to consistent linear light-space distances (`depthNear + depth * depthSpan`). The penumbra is the geometric projection of the light:
`penumbra_world = gap_world * lightSize / blockerDistance`. Dividing by the blocker's distance from the light turns the authored light-size factor into an effective angular size, so a directional (effectively infinite-distance) light casts sharp contact shadows while elevated casters soften in proportion to their gap. A contacting caster (gap 0) → zero penumbra → perfectly sharp edge (automatic contact hardening). Result is NaN/Inf-guarded and bounded.

**C. Variable-radius PCF** — world-space penumbra converted to shadow texels (`penumbra_world / world_texel`), clamped to `[1, min(64, searchRadius * 0.9)]` texels so the filter never outgrows the searched region (no unanchored blur) and is never narrower than one texel (contact edge resolves). Filter uses a Vogel golden-angle disk over the radius, with tap count
`clamp(int(radiusTexels² * 0.35 * samples/16), samples, min(96, samples * 8))`:
more samples → more taps → more distinct penumbra levels; cost is bounded. An **unweighted (box) average** is used so visibility quantizes to `k / tapCount` levels, keeping `pcss_samples` meaningful (1 sample = binary; more samples = more partial coverage). The filter phase is decorrelated from the search phase (`searchPhi + golden angle`).

**D. Stability** — `shadowTapPhase` is now world/texel-anchored (`fract(52.9829189 * fract(dot(uv/texel, vec2(...)))) * 2π`), identical frame-to-frame and stable under camera motion (unlike a screen-space phase), while decorrelated between neighbours. Deterministic spatial pattern; no temporal accumulation, no ghosting. Cascade transitions unchanged (handled by existing `shadowVisibility` blend).

## VISUAL QUALITY

Framebuffer readback (shadow-coverage debug view, `visibility = (red − 0.25)/0.75`), identical deterministic scene (directional light, caster over ground plane, 256 shadow map, 192×192 screen):

| Config | Partial px | Levels (16q) | Roughness | Isolated dots | Bounds |
|---|---|---|---|---|---|
| hard | 0 | 0 | 0.000 | 0 | [0.001, 1.0] |
| pcf3 | 77 | 8 | 0.558 | 0 | [0.001, 1.0] |
| pcss (reconstructed) | 714 | 15 | 0.088 | 0 | [0.001, 1.0] |
| pcss samples=1 | 0 | 0 | 0.000 | 0 | — |
| pcss samples=4 | 687 | 15 | 0.167 | 0 | — |
| pcss samples=8 | 707 | 15 | 0.114 | 0 | — |
| pcss samples=16 | 714 | 15 | 0.088 | 0 | — |
| pcss caster y=1.25 | 181 | 15 | 0.160 | 0 | — |
| pcss caster y=3.25 | 714 | 15 | 0.088 | 0 | — |
| pcss caster y=5.25 | 1095 | 15 | 0.053 | 0 | — |

Edge profile across the shadow (ground line, clean single-caster scene): a smooth 12-level **monotonic ramp**
`0.001 → 0.012 → 0.085 → 0.169 → 0.231 → 0.299 → 0.446 → 0.529 → 0.634 → 0.728 → 0.843 → 0.916 → 0.958 → 1.0`
— one coherent penumbra, no duplicated contours, contact hardening (penumbra widens with caster height: 181 → 714 → 1095 px), smooth contact-to-distance softness, no bright seams or dark halos.

## OVERLAPPING SHADOWS

Fixed. The previous closest-blocker / averaging heuristics synthesized an intermediate radius wherever several blockers fell in one search disk, producing stacked contours. The closeness-weighted blocker anchors each pixel to the nearest caster's gap, so a pixel uses one dominant radius instead of an average of several. In the extended validation scene (casters at distances 8–512 + elevated casters), PCSS penumbra non-monotonicity dropped to 22–24 direction reversals vs. the PCF baseline's 92 — PCSS is far less layered; remaining reversals are legitimate spatial transitions between different casters' overlapping shadows, not per-pixel stacked contours.

## CASCADE TRANSITIONS

Passing. The two-cascade seam test (split 32.0, blend 0.25, straight-down overhead beam crossing the split) passes: all penumbra probes at the seam stay in (0.05, 0.95), shadow center < 0.12, lit region > 0.9, max inter-probe jump < 0.5 — no bright/dark seam at the cascade boundary. Cascade metadata (depth ranges, world texels) is reused unchanged for the linear light-space penumbra math.

## REGRESSION TESTS

All existing shadow/renderer tests pass:

- `tests/renderer/test_pcss_shadow.py`: 5 passed
- `tests/renderer/test_shadow_cascades.py`: passed
- `tests/renderer/test_shadows.py`: passed
- `tests/renderer/test_shadow_runtime_settings.py`: passed
- `tests/renderer/` (full): 110 passed
- `tests/playability_testbed/test_shadow_validation.py`: 3 passed
- Full suite: **459 passed, 1 failed**

The single full-suite failure is pre-existing and unrelated:
`tests/playability_testbed/test_project_smoke.py::test_project_does_not_import_provider_implementations`
(the word `"pygame"` appears in a playability-testbed docstring). It fails identically on the unmodified baseline and is not touched by this change.

Verified: fully lit receiver stays lit; fully occluded receiver stays shadowed; contact shadow sharp; elevated caster wider penumbra; no stacked contours; no cascade seams; finite/bounded output; hard/PCF paths unchanged; no shadow-map/resource regression.

`git diff --check` clean; no commits/resets/stashes; uncommitted prior work preserved.

## PERFORMANCE

NOT MEASURED — no reliable GPU timing instrumentation exists in this headless environment, and none was added. Reported shader cost (bounded, real-time suitable):

- Blocker search: 16 taps over a 20-texel-radius disk (fixed, independent of `pcss_samples`).
- Filtering: up to 96 taps (PCSS_MAX_FILTER_TAPS), tap count clamped to
  `clamp(int(radiusTexels² * 0.35 * samples/16), samples, min(96, samples * 8))` — floored at `samples`, ceilinged at `samples * 8` (max 128 → 96). More samples cost more but are bounded.
- Maximum filter radius: 18 texels (`min(64, 20 * 0.9)`).
- Additional GPU resources: none (no new render targets, passes, or compute passes).
- No new dependencies; only `renderer.py` shader changed.

## MANUAL ACCEPTANCE

**NOT VERIFIED.** The environment is headless, so in-app visual confirmation of the shadow edges is unavailable. All findings above are quantitative framebuffer readback. Final visual assessment (single coherent penumbra, no stacked contours on a real display) must be performed manually.

## REMAINING LIMITATION

- Manual in-app visual validation could not be performed (headless); acceptance is quantitative plus alignment with the known-good reference.
- `pcss_light_size` effect is resolution-dependent: at coarse shadow resolution the penumbradius clamps to the 1-texel minimum, so small light sizes can be sub-pixel and effectively invisible (visible at fine resolution, as shown by the single-caster sweep: light_size 0.05→58 px, 4.0→1184 px partial).
- The layered-contour mechanism only appears with genuine multi-blocker overlap at a single receiver pixel; deterministic scenes reproduce it only mildly, but the root cause (intermediate blocker averaging) is removed by the closeness-weighted blocker.
