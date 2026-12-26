# First-Party Renderer Architecture

W3-1 establishes `pymordial-renderer` over Core Graphics.

```text
Game/Modules
  -> ECS + Camera + Animation
  -> RenderScene extraction
  -> RenderView
  -> ShadowDepth / Surface / DirectLighting / ToneMap-FXAA
  -> Core GraphicsDevice
  -> Graphics provider
```

The Renderer must not import a graphics provider. `RenderScene` is extracted
once per frame and reused by passes. `RenderView` contains camera, viewport,
visible instances and lights.

Feature relationships use semantic resources through `RendererGraph`:
`SceneDepth`, `SurfaceNormal`, `SurfaceBaseColor`, `SurfaceMaterial`,
`SurfaceEmission`, `SurfaceObjectID`, `SceneRadiance`, `DirectRadiance`,
`ShadowVisibility`, `FinalHDR`, and `FinalDisplay`.

W3-2 adds `SurfaceDataTargets`, `HiZPyramid`, `Visibility`, displacement settings
and GEAA edge classification. These resources remain provider-neutral and are
consumed by semantic names through RenderGraph.

W3-3 adds the shared SSRT transport layer:

- `SSRTSettings` — global traversal configuration (max steps, max distance,
  start bias, hit thickness, refinement steps, jitter strength, roughness
  budget multiplier) owned by `RendererSettings.ssrt`. SSRT effect targets
  render at full active render resolution by default (`resolution_scale=1.0`).
- Effect-specific settings: `GISettings`, `AOSettings`, `SSRSettings`,
  `RefractionSettings` — describe interpretation only, never reimplement
  traversal.
- `SSRTHit` — shared transport-level hit result (valid, hit_uv, hit_depth,
  hit_position, distance, confidence, travel steps, hierarchy/fine/coarse
  test counts).
- `SSRTTransport` — single hierarchical screen-space ray traversal consuming
  SceneDepth, Hi-Z, SurfaceNormal, and camera/projection data. Uses W3-2
  Hi-Z as the actual hierarchical traversal structure; performs coarse
  hierarchy tests, fine full-resolution candidate tests, and bounded binary
  refinement. Diagnostics distinguish coarse tests, fine tests, candidate
  hits, confirmed hits, misses, and hierarchy skips.
- `SSRTGI` — diffuse screen-space global illumination via hemisphere samples
  around SurfaceNormal, consuming opaque SceneRadiance.
- `SSRTAmbientOcclusion` — screen-space AO via the same transport, sharing
  diffuse visibility samples where possible.
- `SSRTReflections` — screen-space reflections via reflected view direction,
  roughness-influenced spread, confidence rejection, and screen-edge fade.
- `SSRTRefraction` — Snell's-law refraction with total internal reflection,
  thickness-aware absorption (Beer-Lambert), and rough transmission.

Transmission material fields (`transmission`, `ior`, `thickness`,
`absorption_color`, `absorption_distance`) live on `RendererMaterial` as
Renderer-layer policy, not in Core Graphics.

Opaque-first pipeline is preserved: SurfaceData -> Direct Lighting ->
SSRT GI/AO/SSR -> Opaque HDR Scene Radiance -> Transparent/Transmission ->
Final composition.

W3-4 adds the centralized volumetric and particle system:

- `VolumetricSystem` — centralized GPU volumetric medium management owning
  density-source registration, froxel GPU resources, density injection, light
  injection, scattering/extinction/transmittance, integration, and composition.
- `VolumeDensitySource` — shared density-source contract (global atmosphere,
  height fog, local box/sphere, procedural, cloud, particle density, custom).
- `VolumeMaterial` — renderer-owned optical model (scattering, absorption,
  extinction = scattering + absorption, anisotropy, emission).
- `FroxelGrid` — camera-frustum-aligned 3D volumetric grid with logarithmic
  depth distribution and GPU 3D textures.
- `GPUParticleSystem` — GPU-resident particle pool with emitters, spawn,
  simulation (gravity/drag/wind/buoyancy/turbulence), lifetime, billboard
  rendering, and particle-to-volume density injection.
- `VolumetricPasses` — real GPU density injection, particle simulation,
  particle density injection, and depth-aware composition passes.

W3-4 frame ordering preserves W3-3: OpaqueHDR -> Volumetric Density ->
Volumetric Lighting -> Volumetric Integration -> Volumetric Composition ->
Transparent/Transmission -> FinalHDR.

W3-5 adds the final composition, presentation, debugging, and UI layer:

- `PresentationPipeline` — authoritative presentation path with HDR_INPUT,
  CONSTANT_COLOR, and PROCEDURAL_GRADIENT modes; exposure, ACES tone mapping,
  gamma correction, and color-space handling.
- `DebugVisualization` — centralized debug-view selection (normals, depth,
  HDR lighting, volumetric density, shadow visibility) over existing
  intermediate resources.
- `TriangleVisualization` — permanent geometry debug feature (triangle ID
  colors, wireframe, ID colors with edges, backface highlight, X-ray) using
  the real mesh submission path.
- `DebugOverlay` — optional renderer diagnostics overlay (FPS, frame time,
  resolution, backend, debug view, features, draw calls, triangle count).
- `UIRenderer` — basic screen-space UI rendering (solid/textured quads, text,
  alpha blending, top-left origin pixel coordinates).

W3-5 frame ordering: OpaqueHDR -> Exposure/Tone Mapping -> Debug View ->
Triangle Viz -> UI -> Debug Overlay -> Presentation.
