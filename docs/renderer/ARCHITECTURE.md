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
