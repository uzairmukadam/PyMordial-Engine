# Graphics Guide (NC-3)

PyMordial Graphics provides two API levels over one renderer:

- **Level 1 — High-Level Graphics API**: meshes, textures, materials, cameras,
  lights, sprites, render targets, render submissions, batched/instanced
  submissions, offscreen rendering, readback. Used by games, research Projects,
  and ordinary Modules.
- **Level 2 — Graphics Extension API**: buffers, textures, samplers, shaders,
  render targets, compute, render passes, render graph, generic render state,
  draw/dispatch primitives, frame data. Used by sophisticated rendering
  Modules via `RenderFeature`.

Below both: `GraphicsDevice` -> `OpenGLBackend` -> ModernGL/OpenGL.

## Initializing Graphics

```python
import engine

app = engine.Application(engine.AppConfig(name="game", headless=True))
gfx = app.start_graphics(width=1280, height=720, headless=True)
```

`headless=True` creates an offscreen/standalone OpenGL context. For a windowed
context use `headless=False` (requires an active OpenGL-capable window).

## Frame loop

```python
gfx.begin_frame()
gfx.clear(color=(0.1, 0.1, 0.1, 1.0))
# ... draw ...
gfx.end_frame()
```

## Creating GPU resources

```python
# Buffer
buf = gfx.device.create_buffer(
    engine.BufferType.VERTEX, engine.BufferUsage.STATIC, 1024, data=b"\x00" * 1024
)

# Texture
tex = gfx.device.create_texture(
    engine.TextureFormat.RGBA8_UNORM, 512, 512, data=pixel_bytes
)

# Render target
rt = gfx.device.create_render_target(256, 256, engine.TextureFormat.RGBA8_UNORM)

# Shader program
vs = gfx.device.create_shader(engine.ShaderStage.VERTEX, vertex_source)
fs = gfx.device.create_shader(engine.ShaderStage.FRAGMENT, fragment_source)
prog = gfx.device.create_program({engine.ShaderStage.VERTEX: vs, engine.ShaderStage.FRAGMENT: fs})
```

Destroy resources before backend shutdown:

```python
gfx.device.destroy_buffer(buf)
gfx.device.destroy_texture(tex)
gfx.device.destroy_render_target(rt)
gfx.device.destroy_shader(vs)
gfx.device.destroy_shader(fs)
gfx.device.destroy_shader(prog)
gfx.shutdown()
```

## CPU -> GPU (NC-2 resources)

Upload an NC-2 `CpuMesh` / `CpuTexture`:

```python
from engine.resources.mesh_format import build_cpu_mesh
mesh = build_cpu_mesh(positions=[...], normals=[...], uvs=[...])
gpu_mesh = gfx.create_mesh_from_cpu(mesh)
```

Async path (worker decode + main-thread GPU upload) is wired by `Application`
via `bind_gpu_finalization`.

## Default 3D renderer

```python
renderer = engine.ForwardRenderer3D(gfx.device)
camera = engine.PerspectiveCamera()
renderer.set_view_projection(camera)

renderer.submit(mesh, program, material=mat, transform=transform)
metrics = renderer.render()
# metrics: submitted, culled, visible, draw_calls, instances
```

Items are grouped by queue, frustum-culled (if bounds provided), then grouped
by (mesh, program) for instanced draws.

## Default 2D renderer

```python
renderer = engine.ForwardRenderer2D(gfx.device)
camera = engine.OrthographicCamera(left=0, right=1280, bottom=720, top=0)
renderer.set_camera(camera)

tex = gfx.device.create_texture(engine.TextureFormat.RGBA8_UNORM, 1, 1, data=b"\xff\xff\xff\xff")
for i in range(1000):
    renderer.submit_sprite(tex, rect=np.array([float(i), 0, 1, 1], dtype=np.float32))
metrics = renderer.render()
# metrics: submitted, draw_calls, sprites
```

Compatible sprites (same texture + layer) batch into a single instanced quad
draw.

## Materials

```python
mat = engine.default_unlit_material()
mat.with_parameter("tint", (1.0, 0.0, 0.0, 1.0))
mat.with_texture("albedo", texture_handle)
```

Core `Material` owns program selection, parameters, texture bindings, and
render state. No feature booleans.

## Cameras

```python
cam = engine.PerspectiveCamera(fov_y=60.0, near=0.1, far=1000.0, aspect=16/9)
cam.position = np.array([0.0, 0.0, 5.0], dtype=np.float32)
vp = cam.view_projection_matrix()
```

Cameras describe views only; no fly/follow/orbit behavior.

## Lights

```python
dir_light = engine.DirectionalLight(direction=(0, -1, 0), color=(1, 1, 1), intensity=1.0)
pt_light = engine.PointLight(position=(0, 5, 0), color=(1, 1, 1), intensity=1.0, radius=10.0)
spot_light = engine.SpotLight(position=(0, 5, 0), direction=(0, -1, 0), inner_angle=30.0, outer_angle=45.0)
```

Lights describe lighting intent, not renderer implementation.

## Render targets / offscreen / readback

```python
rt = gfx.device.create_render_target(512, 512, engine.TextureFormat.RGBA8_UNORM)
gfx.device.begin_pass(render_target=rt, clear=True)
# draw to offscreen target
gfx.device.end_pass()
data = gfx.readback(render_target=rt, width=512, height=512)
```

## Compute

```python
cs = gfx.create_compute_shader(compute_source)
gfx.dispatch(cs, group_x=16, group_y=16, group_z=1)
```

## RenderGraph

```python
from engine.graphics.render_graph import RenderGraph, RenderPass

graph = RenderGraph()
graph.add_pass(RenderPass(name="gbuffer", inputs=(), outputs=("gbuffer",), execute=...))
graph.add_pass(RenderPass(name="lighting", inputs=("gbuffer",), outputs=(), execute=...))
report = graph.validate()
assert report.is_valid
graph.execute(frame)
```

## RenderFeature (extension API)

```python
from engine.graphics.features import RenderFeature, RenderFeatureRegistry
from engine.graphics.render_graph import RenderPass

class MyFeature(RenderFeature):
    name = "my_feature"
    def create_passes(self, frame_context):
        return [RenderPass(name="my_pass", inputs=(), outputs=(), execute=...)]

registry = RenderFeatureRegistry()
registry.register(MyFeature())
report = registry.apply_to(graph, {})
```

A toy custom render feature can be added without editing renderer internals.

## Capabilities

```python
caps = gfx.capabilities
print(caps.backend, caps.compute, caps.instancing, caps.headless)
```

Read-only to consumers.

## What NC-3 does not implement

SSRT, GI, AO, SSR, refraction, volumetric fog, sky, water, vegetation,
particles, camera optics, motion blur, dynamic resolution, temporal upscale,
path tracing, animation/skinning, Vulkan, profiler UI, ImGui, gameplay UI,
Physics, Input, World/Mapping, Audio. No TAA/SMAA/FXAA/bloom/auto-exposure.
