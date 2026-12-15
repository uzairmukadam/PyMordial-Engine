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
  budget multiplier) owned by `RendererSettings.ssrt`.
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
