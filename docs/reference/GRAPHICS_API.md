# Graphics API

The normal entry point is `pymordial`. Core development may import `engine`
directly.

## Construction

```python
gfx = app.start_graphics(width=1280, height=720, headless=False)
```

An explicit GraphicsDevice may be supplied:

```python
gfx = app.start_graphics(device=my_device)
```

## Core concepts

- `GraphicsDevice` / `GraphicsDeviceError`
- handles: `MeshHandle`, `TextureHandle`, `BufferHandle`, `ShaderHandle`,
  `RenderTargetHandle`, `SamplerHandle`
- resource descriptions and enums in `engine.graphics.types`
- CPU-to-GPU mesh and texture conversion
- RenderGraph and RenderPass
- RenderFeature and RenderFeatureRegistry

## Rendering utilities

Core currently retains:

- `ForwardRenderer2D`
- `ForwardRenderer3D`
- cameras
- materials
- lights
- culling
- shader source/compiler abstractions

The OpenGL/ModernGL implementation is outside Core in the
`pymordial-provider-graphics-opengl` workspace package.

GPU resources are main-thread-owned. Features own and destroy resources they
create.
