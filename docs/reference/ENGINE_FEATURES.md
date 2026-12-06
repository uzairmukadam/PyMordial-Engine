# PyMordial Engine: Technical Feature Specification & Architecture Reference

PyMordial Engine is a high-performance, modular 3D game engine built in Python 3.11+ using ModernGL (OpenGL 4.5 Core Profile), NumPy, Rapier physics, and PyGame-CE. Designed from the ground up for AAA-grade visual fidelity, zero-allocation runtime performance, and clean isolation between core engine infrastructure and project-specific gameplay logic.

---

## 1. Engine Core & Architecture

### 1.1 Fixed-Timestep Game Loop (`engine.core.loop.EngineLoop`)
- **Semi-implicit Euler integration** with decoupled simulation (`fixed_update`) and variable presentation (`update`, `render`).
- **Configurable fixed simulation tick rate** (default 60 Hz).
- **Accumulator clamp & max frame step caps** to prevent spiral-of-death under CPU stalls.
- **Interpolation alpha (`0.0 <= alpha <= 1.0`)** passed to rendering passes for jitter-free visual smoothing between physics ticks.

### 1.2 Cache-Aligned High-Throughput ECS (`engine.core.ecs.EntityManager`)
- **Contiguous NumPy structured arrays** acting as Structure-of-Arrays (SoA) for transforms and PBR material flags.
- **Direct GPU SSBO DMA transfers**: Transform matrices (`mat4x4`, 64 bytes) and material indices/tiling flags (`uvec4`, 16 bytes) are written directly from memory views to OpenGL Shader Storage Buffer Objects without intermediate Python object instantiation.
- **Zero-allocation entity spawning and despawning** via free-list recycling index pools.

### 1.3 Event Bus (`engine.events`)
- Fast, type-safe synchronous publisher-subscriber event dispatcher.
- Built-in event types for window resize, focus changes, input actions, and custom project triggers.

### 1.4 Semantic Input Actions (`engine.input.action_map`)
- Layers device-agnostic semantic actions on top of the raw `InputManager` backend, which remains the authoritative source of physical device state.
- Action types: `BUTTON` (`pressed`/`held`/`released`), `AXIS_1D` (scalar), `AXIS_2D` (vector).
- Bindings reference normalized control identifiers (`keyboard.w`, `mouse.delta_x`, `gamepad.left_stick_x`, `gamepad.button_south`, …). One action may have many bindings across device classes; there is a single `move` action, never `keyboard_move`/`gamepad_move`.
- `DevicePolicy` enables/disables the `KEYBOARD_MOUSE` and `GAMEPAD` device classes without deleting bindings.
- `InputActions.update()` evaluates every action once per frame from a single raw snapshot (mouse delta captured once), so `pressed`/`released` edges stay frame-correct and delta is not consumed twice. Queries never re-poll the backend.
- Action definitions are supplied by projects/modules; nothing game-specific lives in Core.

#### Value processors (`engine.input.processors`)
- Bindings carry an ordered, immutable processor pipeline that transforms the raw contribution before aggregation: `Scale`, `Invert`, `DeadZone`, `Sensitivity`, `Clamp`. Processors execute in declaration order and never poll devices.
- `Invert` supports independent X/Y inversion for `AXIS_2D`; `DeadZone` supports radial (stick) or per-axis modes; `Sensitivity` scales look-style values. Legacy inline binding parameters (`invert`, `deadzone`, `scale`) are rationalized into this single pipeline.

#### Semantic contexts (`ActionContext` / `ActionContextStack`)
- Actions belong to a named `ActionContext` with an `enabled` flag and an integer `priority`. `ActionContextStack` evaluates active contexts highest-priority first.
- An action declared with `consume=True` claims the physical controls it uses while active, so lower-priority contexts cannot also trigger from them. Disabled contexts contribute nothing and reset their cached values.
- These are distinct from the raw `InputContext`/`InputContextStack` (which layer raw bindings for debug/gameplay suppression).

#### Runtime ownership
- `ProjectApp` owns a single `InputActions` instance (`app.input_actions`) and calls `update()` exactly once per frame, after `InputManager.poll_events()` and before `step_frame()`. Consumers read the evaluated state and never trigger re-evaluation.

#### Camera consumption
- `FlyCamera` and `ThirdPersonCamera` consume semantic actions (`move`, `look`, `look_rate`, `move_up`, `boost`, `release_mouse`, `recapture_mouse`) and never interpret physical devices. Input feel (sensitivity, inversion, dead zone, device policy) lives in the action layer, not the camera config. Mouse-Y is corrected by the mouse `look` binding's `Invert` processor, so inverted-Y remains a configuration choice.

#### Data-driven configuration (`engine.input.config`)
- Projects describe their input in JSON and load it with `load_input_config(dict)` / `load_input_config_file(path)`. The loader builds the existing `ActionContextStack` → `ActionContext` → `ActionMap` → `Action` → `Binding` → `Processor` objects; it contains no evaluation logic.
- The minimal project ships `projects/minimal/input_config.json` and assigns the result to `app.input_actions.contexts`.
- Developer-facing `invert_y` is intuitive: `false` = normal look (mouse/stick up → look up), `true` = deliberately inverted. The raw screen-space / SDL Y correction is applied internally by the loader and never leaks into the config. Mouse and gamepad inversion are independent.
- Validation (`InputConfigError`) rejects unknown action types, malformed controls, unsupported processors, invalid processor arguments, duplicate actions/contexts, and invalid device-policy values, naming the offending context/action/binding/processor.

```json
{
  "device_policy": { "keyboard_mouse": true, "gamepad": true },
  "contexts": [
    {
      "name": "camera",
      "priority": 0,
      "actions": [
        {
          "name": "look",
          "type": "axis_2d",
          "bindings": [
            { "kind": "mouse_delta", "invert_y": false,
              "processors": [{ "type": "sensitivity", "sensitivity": 0.002 }] }
          ]
        }
      ]
    }
  ]
}
```

#### Runtime rebinding & user overrides (`engine.input.overrides`)
- `BindingOverrides` changes an existing binding slot at runtime without mutating project defaults: `overrides.rebind(actions, context="camera", action="boost", control="keyboard.f")`. The original default control is remembered.
- Overrides serialize to a small JSON set (`to_dict`/`save`/`load`/`load_file`) containing only the changes, not the whole action map.
- Reset restores effective behavior from project defaults: `reset_binding` (one slot), `reset_action` (all slots of an action), `reset_all` (everything). Reset never reconstructs unrelated input state.
- Project defaults are immutable from the rebinding layer's perspective; user overrides are a separate layer applied on defaults to produce effective bindings.

---

## 2. Rendering Pipeline (`engine.gfx.pipeline.RenderPipeline`)

The rendering architecture implements a state-of-the-art deferred rendering pipeline with hardware-accelerated indirect drawing and comprehensive physical lighting.

### 2.1 Multi-Draw Indirect (MDI) & MegaBuffer
- **Unified MegaBuffer (`engine.gfx.mega_buffer.MegaBuffer`)**: Single giant vertex and index buffer storing all static and dynamic project geometry.
- **Zero Draw-Call Overhead**: Entire scenes are dispatched in a single GPU call via `glMultiDrawElementsIndirect`.
- **Custom 32-Byte Vertex Layout (`engine.assets.mesh_format.VERTEX_DTYPE`)**:
  - Position: `float32[3]` (12 bytes, offset 0)
  - Normal: `float16[4]` (8 bytes, offset 12) — `W` carries the bitangent sign
  - UV0: `float16[2]` (4 bytes, offset 20)
  - Tangent: `float16[4]` (8 bytes, offset 24) — `W` carries handedness
  - Cache-aligned to 32 bytes (two vertices per 64-byte L1 cache line) for peak GPU memory fetch coalescing.
  - The layout is asserted at import time (`VERTEX_DTYPE.itemsize == 32`), so any change that breaks the stride fails fast rather than silently corrupting geometry.

### 2.2 Reversed-Z Floating Point Depth
- Depth range: `1.0` (near plane) to `0.0` (far plane / infinity).
- `GL_GREATER` depth comparison eliminating Z-fighting across vast outdoor landscapes.

### 2.3 Cascaded Shadow Maps (CSM) (`engine.gfx.shadow_csm.CascadedShadowMap`)
Hard directional shadows only. The system is deliberately narrow: one orthographic light matrix per cascade, fitted to a camera frustum slice, rendered into a fixed 2x2 atlas, and sampled with a single hardware depth comparison. There is no filter-mode selection, no penumbra estimation, and no per-cascade atlas allocation.

- **Per-cascade distances** (`RenderConfig.csm_cascade_distances`): a 4-tuple giving each cascade's far plane in meters. Cascade 0 is the tightest near-field slice and each subsequent cascade reaches further out, so the distribution is authored directly rather than derived. Values are forced strictly increasing so cascade selection stays valid. The debug menu exposes one slider per cascade, each clamped between its neighbours.
- **Cascade count** (`RenderConfig.csm_cascades`): 1 to 4, clamped. With fewer than 4 cascades the far plane is the last *active* cascade's end, not slot 3.
- **PSSM fallback** (`RenderConfig.shadow_distance` + `csm_split_lambda`): when `csm_cascade_distances` is `None` the distribution falls back to PSSM. `shadow_distance` is then the far plane of the last cascade and `lambda` blends uniform (0.0) to logarithmic (1.0) spacing. A safety bound (`MAX_SPAN_RATIO`, 8.0) only intervenes for pathological configurations; it deliberately sits above the natural PSSM ratio so it never overrides the requested lambda.
- **Shadow resolution** (`RenderConfig.shadow_resolution`): 1024, 2048, 4096 or 8192. The atlas is split into four quadrants, so an 8192 atlas gives each cascade 4096 texels ? enough that cascade 0's contact shadows stay crisp instead of blocky.
- **Rotation-invariant depth range**: the slab comes from the slice's bounding sphere (`sphere_center_z ? radius`), not from projecting the eight frustum corners onto the light axis. Corner projection made the range depend on camera yaw (59.6m at yaw 0 vs 67.8m at yaw 60), so the depth encoding re-scaled every time the camera turned.
- **Texel snapping** is unconditional: the light-space centre is snapped to whole texels and the slab origin is quantised to `2*radius/512`. Both are piecewise-constant under camera motion, which is what removes shadow shimmer and edge creep.
- **Bounded depth slab**: scene AABBs upstream of each receiver slice extend the cascade depth range so relevant off-camera casters remain visible, bounded by `MAX_CASTER_REACH` (2.0 slice radii). Without that bound a ground plane authored as a 10km quad overlaps every cascade in XY and drags the depth slab to ~17km for a 60m shadow distance, collapsing usable depth precision.
- **Hardware depth comparison**: the atlas is bound twice ? raw at unit 3 for the atlas debug view, and through a `sampler2DShadow` at unit 9. A comparison tap returns a bilinear-filtered 2x2 PCF result, so one fetch resolves four texels.
- **Receiver-plane depth bias** (Isidoro 2006): a receiver's shadow-space depth is linear in shadow UV, so it is evaluated exactly at every tap instead of approximated by one constant bias. A constant bias must cover the worst tap in the whole footprint, which is exactly what detaches shadows from their casters (peter-panning). `RenderConfig.shadow_bias`, `shadow_normal_bias`, `shadow_bias_slope_scale`, `shadow_bias_min_scale` and `shadow_bias_max_scale` tune it.
- **Pixel-scale edge resolution**: the hard filter takes four comparison taps across one screen pixel rather than one shadow texel. A single tap is anti-aliased over a texel, and at 1080p a texel spans several pixels, so a lone tap stair-steps.
- **PCF filtering** (`RenderConfig.shadow_filter_mode`, default `PCF`): a Vogel disk of comparison taps layered on the hard path. It is deliberately limited to the near cascades via `pcf_cascade_limit` (default 3, so cascades 0-2 are filtered and cascade 3 stays hard) because the far cascade's texels already span several screen pixels ? filtering it would cost taps without adding visible detail.
  - **`pcf_samples`** (4-64, default 16): tap budget. Scales the smoothness of the penumbra.
  - **`pcf_radius`** (default 1.5): filter radius in cascade texels. This is the primary softness control. The radius is floored at the screen footprint, because a filter narrower than one screen pixel still stair-steps no matter how many taps it takes.
  - **`pcf_falloff`** (default 2.0): radial weight exponent. `1.0` is a linear cone (crisp centre, wide soft skirt), `2.0` is a smooth bell, and higher values tighten the penumbra toward the centre tap.
  - Presets scale the tier: LOW uses `HARD`, MEDIUM 8 taps / 1.0 radius, HIGH 16 / 1.5, ULTRA 24 / 1.75, CINEMATIC 32 / 2.0.
- **PCSS filtering** (`RenderConfig.shadow_filter_mode = "PCSS"`): percentage-closer soft shadows, the narrowest tier. It runs blocker search -> penumbra estimate -> disk filter, so the penumbra is derived from the receiver-to-blocker gap rather than a fixed radius. Contact shadows stay sharp and only elevated casters soften.
  - **`pcss_cascade_limit`** (default 1): PCSS applies only to cascades below this index, so by default just cascade 0 gets the variable penumbra. It is the most expensive tier, and its softening is most visible in the near field.
  - **`pcss_light_size`** (default 0.10): the primary look control. Scales the penumbra as a fraction of the blocker gap ? larger values read as a bigger light source.
  - **`pcss_search_radius`** (default 48 texels): blocker search footprint. This is the hard ceiling on penumbra width: a blocker outside the search cannot contribute, so the search must cover the largest gap the light can project.
  - **`pcss_search_samples`** (default 16) and **`pcss_samples`** (default 24): tap budgets for the search and filter passes.
  - **`pcss_falloff`** (default 2.0): radial weight exponent for the filter disk.
  - **`pcss_max_radius`** (default 96 texels): clamps the penumbra so it never outgrows the region the blocker search actually covered, which would read as an unanchored blur.
  - **`pcss_closest_blocker_weight`** (default 1.0): blends between the average blocker gap (0.0, classic PCSS) and the closest blocker's gap (1.0). The average is wrong when two shadows overlap: a near caster (small gap, sharp) and a far caster (large gap, soft) average to a medium gap, which softens the near shadow that should stay crisp. The closest blocker is what actually determines the sharpest edge at that pixel, so it is the default. Set to 0.0 to restore the classic look.
  - **Closeness-weighted blocker estimate**: the "closest" gap is a closeness-weighted average, not a raw max. A max over noisy taps is high-variance ? one outlier tap dominates the whole pixel, which is exactly what makes a PCSS penumbra look blotchy. Weighting each blocker by how close it is keeps the near caster dominant while averaging away the noise.
  - **Gaussian penumbra falloff**: the filter uses `exp(-d?/2??)` rather than `pow(1 - r?, n)`. The polynomial form has a hard rim at the disk edge, which reads as a visible ring where the filter stops; a Gaussian decays to zero smoothly.
  - **Radius-scaled tap budget**: the tap count grows with the squared filter radius, so taps-per-texel stays roughly constant. A fixed budget spread over a wide penumbra under-samples it into visible banding.
  - The penumbra converts metres to texels via `world_texel`. Deriving it from `inv_rad * cascade_texels` instead is 2x too large, because a cascade spans `2 * radius` in world space.
  - Presets: LOW `HARD`, MEDIUM `PCF` (PCSS disabled), HIGH/ULTRA/CINEMATIC `PCSS` with progressively wider search radii and light sizes.
- **World-anchored tap phase** (`ShadowTapPhase`): the per-pixel interleaved gradient noise is derived from shadow-space UV, so the dither pattern is fixed to the world. A time-varying phase reads as a "refresh scan" sweeping the edge as TAA smears successive patterns together; a screen-space phase crawls whenever the camera moves.
- **Cascade fallback**: a receiver outside its selected cascade's rect walks forward to the first cascade that covers it. The rect is fitted to the frustum slice, so a receiver near the slice border can project just past it; returning "fully lit" there punched a lit notch at the cascade boundary.
- **Polygon offset** on the shadow depth pass pushes casters away from the light, removing most self-shadow acne at the source so the receiver-side bias can stay small.
- **Spot light shadows** use the same comparison-sampler approach: a 9-tap Vogel disk over a 6x6 texel footprint, which hides the perspective aliasing a spot light shows at grazing angles.
- **Debug views**: `debug_gbuffer` 14 shows the selected cascade index as false colour; 15 shows per-cascade coverage; 16 (`CASCADE_BOUNDS`) tints each cascade's slice and draws every split distance as a bright boundary line, so the start and end of each cascade is directly readable in world space. The line width comes from the per-pixel depth gradient (`fwidth`), so it stays a constant number of screen pixels wide at any distance instead of vanishing near the horizon.

### 2.4 Deferred G-Buffer MRT Layout (`engine.gfx.g_buffer.GBuffer`)
- **RT0 (RGBA16F)**: Albedo RGB + Roughness A (HDR emissive capable).
- **RT1 (RGBA16F)**: Octahedral Normal RG + Metallic B + Ambient Occlusion A.
- **RT2 (RG16F)**: Screen-space velocity / motion vectors.
- **RT3 (RGBA16F)**: Mesh UV (RG) + Texture Layer Index (B) + Displacement Mode (A).
- **RT4 (R32F)**: Stable entity surface ID for temporal and GI self-hit rejection.
- **Depth (DEPTH32F)**: High-precision Reversed-Z depth buffer.

### 2.5 Material Atlas & Parallax Occlusion Mapping (POM)
- **2D Texture Array Atlas (`engine.gfx.texture_atlas.TextureArrayAtlas`)**: Bundles up to 32 4K PBR material sets (Albedo, Normal/Roughness/Metallic, Displacement/Height) into a single texture array.
- **Steep Parallax Occlusion Mapping (POM)**: Raymarches displacement layers in tangent space with linear search + secant root-finding and POM self-shadowing.

### 2.6 Global Illumination & Lighting Passes
- **SSRT-AO (Ambient Occlusion)**: Screen-space ray-traced ambient occlusion. Consumes the shared SSRT diffuse visibility and resolves intensity (`ssrt_ao_reconstruct.frag`). Toggle with `RenderConfig.ssrt_ao_enabled`. Renders at full resolution by default (`RenderConfig.ao_resolution_scale = 1.0`) so its screen-space radius matches the actual viewport; a downscaled target must still be told the full render size or the radius clamp silently shrinks the effect. SSRT-AO does not require SSRT-GI reconstruction, and it has **no dedicated spatial denoiser**.
  - **Shared diffuse temporal stabilization** (`RenderConfig.ssrt_diffuse_temporal_enabled`, default off): a lightweight motion-reprojected accumulation of the shared diffuse visibility (`ssrt_diffuse_temporal.frag`). It stabilizes the scalar visibility signal consumed by SSRT-AO, using depth validation, a neighbourhood clamp, and motion confidence. Measured ~72% reduction in per-pixel temporal noise versus raw visibility, with negligible disocclusion error. It is owned by the shared diffuse SSRT transport, not by SSRT-AO, and never touches SSRT-GI radiance or SSRT-GI temporal state.
- **SSRT-GI (Global Illumination)**: Screen-space ray-traced indirect diffuse bounce. Shares the SSRT diffuse trace (`ssrt_diffuse_trace.comp`) with SSRT-AO, then reconstructs (`ssrt_gi_reconstruct.comp`) and denoises (`ssrt_gi_denoise.comp`) the result. Toggle with `RenderConfig.ssrt_gi_enabled`. Renders at half resolution by default (`RenderConfig.ssrt_gi_resolution_scale = 0.5`); lower it to trade sharpness for cost.
  - **Temporal denoiser** (`RenderConfig.ssrt_gi_temporal_enabled`, default on): a single-frame SSRT-GI estimate is inherently noisy ? a handful of rays per pixel cannot resolve a smooth irradiance field, and spatial filtering alone either leaves the noise or blurs across geometry. Accumulating across frames is what converges it and keeps it stable while the camera moves.
  - **`ssrt_gi_temporal_enabled`** (default True): gates the previous-frame history path. When False the reconstruction emits the current-frame result only -- no history sampling, reprojection, validation or accumulation.
  - Reprojection uses the G-buffer velocity buffer, so both camera and object motion are handled. Three guards prevent ghosting: depth validation (the reprojected world position must match the depth the history stored), a neighbourhood clamp (history is bounded to a band around the current spatial result), and motion confidence (fast screen-space motion drops the history weight). History is invalidated on resize and when the SSRT-GI toggle changes.
- **SSRT-Reflections**: Full-resolution view-space reflection tracing with tight depth intersection and subpixel refinement (`RenderConfig.ssrt_reflections_resolution_scale = 1.0` by default). Rough surfaces use depth/normal-aware reflection reconstruction, and missing screen-space hits fade into prefiltered HDR IBL. SSRT-Reflections remains limited to camera-visible geometry. `RenderConfig.ssrt_reflections_mode` selects `HIZ` (default, hierarchical-Z accelerated march that strides empty space in coarse mips and refines on contact) or `LINEAR` (legacy fixed-step march). Both modes share the same hit validation, so they agree on which hits are accepted. Toggle with `RenderConfig.ssrt_reflections_enabled`.
  - **Miss handling** (`RenderConfig.ssrt_reflections_temporal_miss_fade`, default 0.70): a current-frame trace miss is a real measurement, not evidence that the reflection vanished. The temporal stage holds the accumulated reflection while the miss is transient and fades it over a few frames once the miss persists, so reflections no longer pop out abruptly on a single miss. A miss never fabricates off-screen data.
- **SSRT-Refraction / SSRT-Transmission**: SSRT screen-space refraction for transmissive materials, toggled through the SSRT plan (`ssrt_refraction`). SSRT-Transmission produces the transmissive-surface attributes (mask, normal, tint, front depth) that SSRT-Refraction consumes.
- **Clustered Forward+ Local Lights (`engine.gfx.passes.clustered_lights.ClusteredLightingPass`)**: Computes 3D screen frustum grid clusters to evaluate hundreds of dynamic point and spot lights simultaneously.
- **Image-Based Lighting (IBL)**: Split-sum GGX specular lighting with a runtime sun-driven linear HDR sky, solid-angle-aware roughness prefiltering across the full mip chain, cosine-convolved diffuse irradiance, and a BRDF integration LUT.
- **Atmosphere & Sky (`engine.gfx.atmosphere.AtmosphereSystem`)**: Configurable Hillaire Rayleigh/Mie/ozone scattering, planetary dimensions and scale heights, day/night lighting, sun and moon discs, procedural clouds, and a separate star-and-nebula space mode. Built-in presets cover Earth day/sunset/night, two alien atmospheres, and outer space; `AtmosphereConfig` can be customized directly per project.
- **Solar Kinematics**: `compute_sun_vector` derives the sun from a direct East-North-Up vector, so the arc is continuous through solar noon (an azimuth-only formulation degenerates there and snaps by 90 degrees). `AtmosphereConfig.declination_deg` sets the seasonal tilt; `latitude_deg` and `azimuth_deg` set the observer position and heading.
- **Global Light System (`engine.modules.atmosphere.global_light.GlobalLightSystem`)**: Single source of truth for `sun_dir`/`sun_lux`/`moon_dir`/`moon_lux`/`moon_phase`/`ambient` plus `primary_dir`/`primary_lux`, which pick whichever body is above the horizon. Shadows, fog, particles, and clouds all read this one surface. The moon orbits on its own hour angle (`moon_orbit_offset_hours`) and its own orbital plane (`moon_declination_deg`, `moon_azimuth_offset_deg`), so it does not simply retrace the sun's arc; its intensity is modulated by the sun-moon separation. All three lunar parameters default to values that preserve the historical antipodal moon, so projects opt in to an independent lunar path.
- **Sky Tuning**: `AtmosphereConfig.sky_exposure` and `sky_saturation` scale the sky radiance; the day/night blend is driven by sun transmittance so twilight passes through blue, orange, and deep blue instead of snapping.
- **Volumetric Fog**: Froxel raymarch through anisotropic participating media. Shared phase functions, noise, and CSM sampling live in `shaders/common/volumetrics.glsl` so fog, particles, and clouds use one canonical implementation.
- **Shared Blur Library**: `shaders/common/blur.glsl` provides Gaussian, Kawase, tent, and depth/normal-aware bilateral kernels. `engine.gfx.passes.blur_pass.BlurPass` owns the ping-pong pair so low-resolution features (SSRT-AO, SSRT-Reflections, SSRT-GI) share one implementation.

### 2.7 Entity Shapes & Water Surfaces
- `EntityManager.create_entity` supports the built-in `cube`, `sphere`, `plane`, `capsule`, `cylinder`, `cone`, and `water` shapes. `dimensions` sets local mesh size in meters; `shape`, `position`, `rotation`, `scale`, and material values can also be edited later through `TransformProxy`.
- Water is an ECS surface rather than an implicit graphics-preset plane. Create and size each surface explicitly:
  ```python
  water_id = app.ecs.create_entity(
      shape="water",
      position=(0.0, 0.5, 0.0),
      dimensions=(80.0, 0.0, 40.0),
      is_static=True,
  )
  app.ecs.get_transform(water_id).position = (4.0, 0.75, -2.0)
  ```
- Water has no global enable toggle: each water entity in the scene is rendered. Graphics presets configure shared optical quality only; they do not create or remove surfaces.
- Wave, refraction, foam, clarity, roughness, and water colors are authored per surface with `WaterProperties` from `engine.core`. Pass `water=WaterProperties(...)` to `create_entity(shape="water", ...)`, or edit the result through `app.ecs.get_transform(water_id).water`.

### 2.8 Anti-Aliasing & Post-Processing
- **Temporal Anti-Aliasing (TAA)**: Subpixel Halton jittering with 3x3 depth-dilated and magnitude-dilated velocity fetching, octahedral-normal history rejection, tonemapped YCoCg variance clipping, Catmull-Rom history reprojection, and contrast-adaptive sharpening. Tunable via `taa_feedback`, `taa_max_feedback`, `taa_min_feedback`, `taa_sharpness`, `taa_variance_gamma`.
- **Subpixel Morphological Anti-Aliasing (SMAA 1X / 2X / 4X)** & **Fast Approximate Anti-Aliasing (FXAA)**. SMAA detects both orthogonal and diagonal edges and resolves history with the same jitter-aware reprojection TAA uses.
- **Tone-Mapping**: `RenderConfig.tonemap_mode` selects `ACES` (Stephen Hill's fit of the ACES RRT+ODT), `AgX` (Sobotka 2022: log2 encode, inset/outset gamut matrices, sigmoid polynomial — hue-preserving highlight desaturation), `Neutral` (Khronos PBR Neutral, preserves albedo hue in the midtones), or `Reinhard`. Output is encoded with the exact sRGB transfer function (IEC 61966-2-1), not a `pow(1/2.2)` approximation.
- **Colour Grading**: `exposure_compensation` (EV stops), optional white balance (`white_balance_enabled`, `white_balance_k` — higher Kelvin warms the image, matching Unreal/Unity), and ASC-CDL style `contrast`, `saturation`, `lift`, `gamma`, `gain` applied in display-referred space after the tone curve.
- **Auto-Exposure**: `RenderConfig.auto_exposure_enabled` builds a 256-bin log-luminance histogram from a 64x64 sample grid, picks the bin at `exposure_key` (default 0.5), converts it to EV100, and adapts with asymmetric speeds (`exposure_adapt_speed_up` / `exposure_adapt_speed_down`) so a passing highlight does not pump the image. Clamped by `exposure_min_ev` / `exposure_max_ev`. When enabled, `exposure` becomes a bias on top of the adapted value.
- **Energy-Conserving BRDF**: `RenderConfig.energy_compensation_enabled` applies Karis/Fdez-Aguera multi-scatter compensation to the sun, point, spot and IBL specular terms, restoring the 20-40% of energy single-scatter GGX drops on rough metals. The directional albedo comes from the BRDF LUT's blue channel. `specular_aa_enabled` folds unresolved normal-map variance into roughness (Toksvig) to stop specular aliasing.
- **Per-Object Motion Vectors**: the G-buffer reprojects with the *previous* frame's model matrix (SSBO 7), so moving objects report their own velocity instead of only camera motion. `RenderConfig.object_motion_vectors_enabled` (default on) selects this; disabling restores the legacy camera-only path. RT2 is RGBA16F: `rg` velocity, `b` reactive mask (transparent passes flag pixels that must not accumulate TAA history).
- **Camera Optics**: Physical bokeh depth of field, bloom, chromatic aberration, and lens distortion.
- **Motion Blur**: Velocity-buffer driven (reads G-buffer RT2), 2-pass tile-max reconstruction (McGuire et al.) with depth-aware weighting and velocity dilation. Runs after TAA so the temporal filter accumulates a sharp image before the blur is applied once.
- **Lens Flare**: `RenderConfig.lens_flare_mode` selects `ANAMORPHIC` (horizontal streak, optical ghosts, halo ring) or `SOLAR` (sun-anchored disc bloom, aperture starburst, streak, ghosts, halo, with a depth-buffer occlusion test). Both render at full resolution by default (`RenderConfig.lens_flare_resolution_scale = 1.0`).
- **HDR Bloom**: Dual-filter pyramid whose base level is full resolution, so the glow keeps highlight detail instead of starting from a pre-blurred half-res image.

### 2.9 Effect Resolution Scaling
Every screen-space effect owns its own render scale, so quality can be traded for cost per effect rather than globally. All default to `1.0` (full resolution):

| Config field | Effect |
| --- | --- |
| `ao_resolution_scale` | SSRT-AO |
| `ssrt_gi_resolution_scale` | SSRT-GI |
| `ssrt_reflections_resolution_scale` | SSRT-Reflections |
| `lens_flare_resolution_scale` | Anamorphic and solar flares |

Scales are clamped to `[0.25, 1.0]` and re-applied on both `RenderPipeline.apply_config()` and `RenderPipeline.resize()`, so a window resize never silently resets an effect to a stale size. Shaders that measure distances in pixels (SSRT-Reflections' Hi-Z march) read the effect's own target resolution rather than the viewport, so a downscaled target still traces the correct ray length.

### 2.10 Non-Blocking GPU Pass Profiler (`engine.gfx.gpu_profiler.GpuPassProfiler`)

`RenderPipeline.gpu_profiler` measures GPU time per render region without stalling the pipeline. It uses `GL_TIMESTAMP` query counters (not `GL_TIME_ELAPSED`), which may overlap and nest, so a coarse region can contain finer ones.

| Region | Wraps |
| --- | --- |
| `G-buffer` | MDI + tessellated G-Buffer submission |
| `Hi-Z` | `HiZPass.execute` (copy + downsample chain) |
| `SSRT-AO` | `SSRTAOPass.execute` (shared diffuse temporal + intensity resolve) |
| `SSRT-GI` | `SSRTGIPass.execute` (shared diffuse trace + reconstruct + denoise) |
| `SSRT-Reflections` | `SSRTReflectionsPass.execute` |
| `Deferred resolve` | `resolve_vao.render` |

Only enabled SSRT regions are recorded. Results are harvested from a 3-frame ring of query frames, so a query is never read in the frame that created it and no `glFinish` is issued. A region not recorded in a frame (disabled pass) reports `0.0` rather than a stale value. Query objects are allocated once per region and reused; `resize()` is a no-op and `destroy()` releases them.

```python
profiler.begin_frame()
with profiler.region("Hi-Z"):
    hiz_pass.execute(ctx)
profiler.begin("SSRT-Reflections")
ssrt_reflections_pass.execute(ctx)
profiler.end()
profiler.end_frame()

ms = profiler.get_ms("Hi-Z")   # None until the ring has wrapped
```

The F1 expanded profiler panel renders these values as a "GPU Pass Timings (async, ms)" table.

### 2.11 Shared Depth & Hi-Z Bounds Shader Library

Four includes under `shaders/common/` centralize depth math so effects do not each re-derive it:

| File | Provides |
| --- | --- |
| `depth.glsl` | `IsBackgroundDepth`, `IsUVInBounds`, `ReconstructViewPosition`, `RawDepthToLinearViewDepth`, `ProjectViewPositionToUV` |
| `hiz_bounds.glsl` | `HiZDepthBounds`, `LoadHiZBounds`, `SampleHiZBounds`, `HiZBoundsEmpty`, `DepthIntervalsOverlap`, `HiZCellFromUV` |
| `hiz_trace.glsl` | `HiZTraceRequest`, `HiZTraceHit`, `TraceHiZ` |

**Clip-space Z convention.** The engine uses right-handed view space with `GL_ZERO_TO_ONE` clip depth and Reversed-Z: near maps to `ndc.z = 1.0`, far to `0.0`, and background is raw depth `0.0`. Because the depth range is already `[0, 1]`, the raw depth sample *is* the NDC z; only xy is remapped from UV to NDC.

**Linear view depth** is `-viewPosition.z`: positive, and smaller means nearer. This is the opposite ordering from reversed-Z hardware depth, so every consumer must convert before comparing.

**Bounds hierarchy format.** `hiz_bounds_texture` is RG32F: R = nearest linear depth, G = farthest linear depth. Mip zero writes `(d, d)` for geometry and `(1e30, 0.0)` for background. Coarser mips take the minimum nearest and maximum farthest over valid children, ignoring empty ones. An empty cell always satisfies `nearest > farthest`.

**Tracer.** `TraceHiZ` projects the ray, computes the parametric exit from the current cell, compares the ray's depth interval against the cell bounds, and either jumps past the cell (coarsening the mip) or descends without advancing. At mip zero it confirms against the full-resolution depth buffer. Miss reasons distinguish left-screen, exceeded-distance, exceeded-iterations, invalid-projection, and no-intersection.

**SSRT-Reflections backends.** `RenderConfig.ssrt_reflections_backend` selects `LEGACY` (the original in-shader march) or `HIZ_BOUNDS` (the shared tracer). `ssrt_reflections_debug_view` selects hit UV, distance, iteration count, miss reason, or final mip. The legacy path remains the default.

### 2.12 SSRT-GI Reconstruction Stages

SSRT-GI reconstruction is three separate responsibilities, not one blur shader doing both:

| Stage | Shader | Runs | Reads history/motion |
| --- | --- | --- | --- |
| Spatial filter | `ssrt_gi_denoise.comp` | twice (H then V) | **no** |
| Temporal resolve | `ssrt_gi_denoise.comp` | exactly once | yes |
| History update | `copy_framebuffer` | once | ? |

Resource roles: `raw_radiance_tex` (shared SSRT diffuse trace), `spatial_x_tex` (horizontal), `spatial_y_tex` (vertical), `resolved_radiance_tex` (published), `history_radiance_tex` (previous resolved).

**History contract:** `rgb` = resolved indirect radiance, `a` = positive linear view depth of the pixel that produced `rgb`. The alpha is what makes reprojection safe ? a history sample is only blended when its stored depth matches the depth this pixel reprojects to.

History is invalidated on resize, on the first frame, on explicit `invalidate_history()`, and whenever `ssrt_gi_enabled` turns off.

**Shared transport.** SSRT-GI and SSRT-AO both consume the SSRT diffuse trace (`ssrt_diffuse_trace.comp`), which publishes `ssrt_diffuse_radiance`, `ssrt_diffuse_visibility`, `ssrt_diffuse_support` and `ssrt_diffuse_direction`. The trace is owned by the SSRT diffuse transport, not by SSRT-GI, so SSRT-AO works with SSRT-GI disabled.

### 2.13 SSRT Diffuse Visibility Stabilization & AO Resolve

SSRT-AO has no dedicated spatial denoiser. The scalar diffuse visibility is stabilized temporally by the shared diffuse SSRT transport, then resolved into AO.

| Stage | Shader | Output |
| --- | --- | --- |
| Temporal stabilize (optional) | `ssrt_diffuse_temporal.frag` | `ssrt_diffuse_visibility` (RG16F: r = visibility, g = view depth) |
| Intensity resolve | `ssrt_ao_reconstruct.frag` | `ao_texture` (R8) |

The temporal stage is physically executed inside `SSRTAOPass` (today it is the only consumer of diffuse visibility), but its resources and contract are explicitly shared diffuse SSRT: it publishes `ssrt_diffuse_visibility` and never touches SSRT-GI radiance or SSRT-GI temporal state. When temporal stabilization is disabled, SSRT-AO resolves the raw `ssrt_diffuse_visibility_raw` directly.

The temporal result is clamped to `[0, 1]`; missing trace evidence is never turned into arbitrary dark occlusion. SSRT-GI keeps its own separate reconstruction + temporal + spatial denoising pipeline.

There is no backend selection: SSRT-AO is the only AO implementation. Debug views: `SSRT_VISIBILITY_RAW` (30, raw shared visibility), `SSRT_AO` (31, temporally stabilized visibility), `SSRT_DIRECTION` (33, directional AO).

### 2.14 Debug Menu Coverage

Every new backend is switchable from the F2 panel, and the values persist through `EngineTweaks.to_dict()` / `from_dict()`:

| Control | Location | Values |
| --- | --- | --- |
| `SSRT-GI` | F2 ? Lighting | on / off |
| `SSRT-AO` | F2 ? Lighting | on / off |
| `SSRT-Reflections` | F2 ? Image Quality | on / off |
| `Hi-Z Mip Level` | F2 → G-Buffer Debug (mode `HIZ`) | 0–10 |
| `Hi-Z Bounds Mip Level` | F2 → G-Buffer Debug (modes 17–22) | 0–10 |

The G-Buffer Debug combo is built from `GBufferDebugMode`, so modes 17–23 (Hi-Z bounds and direct radiance) appear automatically. GPU pass timings are shown in the F1 expanded profiler.

---

## 3. Physics & Kinematic Character Motor (`engine.physics`)

Powered by Rapier (via `rapier2d` / `rapier-rs` C bindings):
- **Rigid Body Dynamics**: Full support for Dynamic, Kinematic (position- and velocity-based), and Fixed collision bodies.
- **Collider Primitives**: Cuboids, spheres, capsules, cylinders, cones, rounded boxes, and plane-like slabs.
- **Mesh Colliders** (`PhysicsManager.attach_convex_hull_collider` / `attach_trimesh_collider`):
  - **Convex hull**: built by Rapier from a flat XYZ vertex list (or `(N, 3)` array). Degenerate/non-finite input raises `ValueError`.
  - **Triangle mesh**: built by Rapier from vertices + triangle indices. Out-of-range indices, incomplete triangles, and non-finite vertices raise `ValueError`.
  - Both accept an optional local `offset` / `rotation` (quaternion) relative to the owning body.
  - TriMesh colliders are intended for fixed/static bodies; Rapier permits them on dynamic bodies but this is discouraged.
- **Multiple colliders per body**: several colliders (primitives, convex hulls, trimeshes) may be attached to one rigid body; all are removed together when the body is removed via `remove_body`. (Authored map "compound" collision still uses separate bodies — see mapping docs.)
- **Kinematic Character Controller (KCC)**:
  - Non-penetrating ground clamping and stair stepping.
  - Slope sliding with configurable maximum climb angle.
  - Air acceleration, coyote time, jump buffering, and variable jump cut.
  - Inertia and momentum preservation when launching off moving platforms.
- **Spatial Queries**: Continuous Raycasting (`cast_ray`), Shape Sweeping, and Contact Pair reporting.
- **Pick-and-Carry / Throw Grabber**: Physics-based object manipulation with distance clamping, velocity damping, and impulse release.

---

## 4. 3D Spatialized Audio Engine (`engine.audio.AudioEngine`)

- Hardware-accelerated OpenAL / PyGame audio mixer backing.
- **Spatial 3D Sound Cues (`SoundCue`)**:
  - Distance attenuation (linear, logarithmic, inverse clamp).
  - Stereo panning computed relative to camera orientation.
  - Dynamic pitch variance and volume randomization.
  - Looping audio emitters for ambient environmental loops and vehicle engines.

---

## 5. Virtual File System (VFS) & Asset Pipeline (`engine.assets`)

- **Contiguous `.pak` Container (`PakWriter` / `PakArchive`)**: Single-file archive with 64-bit FNV-1a hash table for O(1) asset lookups.
- **Zero-Copy Memory-Mapped Streaming (`mmap`)**: Enables immediate zero-copy data uploading straight to GPU textures and vertex buffers.
- **Asset Cooker CLI (`engine.assets.cooker`)**: Offline tool for compressing and baking textures (BC7/DXT5), packing PBR materials, and optimizing 3D meshes into cache-aligned `.pm_mesh` files.

---

## 6. Modular Project Architecture (`engine.app`)

PyMordial enforces a clean decoupling between the core engine and games:
- **`ProjectConfig`**: Strongly-typed project specification (title, resolution, physics frequency, quality preset, headless flag, engine-module selection).
- **`ProjectApp`**: The lightweight application host managing window lifecycle, subsystem initialization, and main game loop.
- **`ProjectModule`**: Lifecycle plugin protocol (`on_attach`, `on_fixed_update`, `on_update`, `on_ui`, `on_event`, `on_detach`).
- **`BaseWorldBuilder` / `DefaultWorldBuilder`**: Extensible world generation contracts allowing projects to define procedural terrains, city grids, or use default tiled POM planes.

### 6.1 Module metadata (`engine.app.module_manifest`)

Modules declare identity and dependencies with a typed `ModuleManifest` exposed as a
`MODULE_MANIFEST` class attribute (or a `get_module_manifest()` callable):

```python
from engine.app.module_manifest import ModuleRole, build_manifest


class MyModule(ProjectModule):
    MODULE_MANIFEST = build_manifest(
        "my_game.combat",
        version="1.0.0",
        role=ModuleRole.GAMEPLAY,
        entry="projects.my_game.modules.combat:CombatModule",
        dependencies=["my_game.core"],
        capabilities=("gameplay.combat",),
    )
```

`validate_manifest()` is side-effect free — it never imports or executes module code — and
checks id format, semver, API major compatibility, role, entry shape, and dependency
declarations. Modules without metadata remain supported as legacy gameplay modules.

### 6.2 Module host (`engine.app.module_registry`)

`ModuleRegistry` resolves a deterministic dependency order (Kahn topological sort, id
tie-break) and reports missing dependencies, duplicate ids, and cycles with the cycle path.
`ModuleHost` attaches in dependency order, detaches in reverse, and **rolls back** every
already-attached module plus all host-owned event subscriptions if any module fails:

```python
registry = ModuleRegistry()
registry.register_instance(SpinnerModule())
app.load_modules(registry)  # raises ModuleAttachError after a clean rollback
```

### 6.3 Render extension graph (`engine.gfx.render_graph`, `render_feature`, `render_services`)

`RenderPass` declares `inputs`, `outputs`, `after`, `before`, and `capabilities`.
`RenderGraph.validate()` rejects unknown ordering references, duplicate outputs, missing
inputs, and cycles before any GPU work runs. `RenderPipeline` describes its own 19 built-in
stages as a validated graph and hosts module features through `register_feature()`.
`RenderServices` is the only renderer surface a feature may touch; it exposes capability
queries and texture-unit reservations, with the core deferred-resolve units marked reserved.

### 6.4 Engine modules (`engine.modules`)

Official reusable capabilities. `pymordial.atmosphere` is the first extraction and is
enabled by default. Projects configure or disable it declaratively:

```python
ProjectConfig(
    atmosphere_enabled=False,  # flat-sky fallback
    atmosphere_settings={"preset": "EARTH_SUNSET"},  # or configure
)
```

The pipeline consumes the `EnvironmentProvider` contract (`engine.gfx.environment`) and
never imports a specific atmosphere implementation at module scope.

---

## 7. Dual-Target Release Packaging (`engine.tools.packager`)

A single build command bundles complete projects into standalone release distributions:
- **`--target pyinstaller`**: Beginner-friendly single-folder distribution requiring zero C++ compiler toolchains.
- **`--target nuitka`**: Advanced native Ahead-of-Time (AOT) C++ compilation for peak CPU execution speed and binary obfuscation.
- **Release Optimizations**: Strips debug overlays (`debug_overlay`), tree-shakes unused modules, and archives assets into uncompressed/compressed `game.pak` containers.
