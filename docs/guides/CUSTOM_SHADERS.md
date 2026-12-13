# Custom Shaders (NC-3)

PyMordial Graphics uses GLSL for the OpenGL backend. All shader compilation
goes through `GraphicsDevice`/`OpenGLBackend`; Modules and Projects never call
ModernGL compilation directly.

## Shader source scopes

Shader identity is a `ResourceKey(type, path)`. Equal filenames in different
scopes never collide:

- `core/shaders/default.frag` — Core shader
- `module/shaders/default.frag` — Module shader
- `project/shaders/default.frag` — Project shader

Core never depends on Module/Project shader resources.

## Compiling a shader stage

```python
from engine.graphics.shaders import ShaderSource, ShaderCompiler

compiler = ShaderCompiler(gfx.device, gfx.resources.vfs)

src = ShaderSource(
    identity=engine.ResourceKey("core", "shaders/my.vert"),
    stage=engine.ShaderStage.VERTEX,
    source="#version 450\nin vec3 position;\nvoid main(){ gl_Position = vec4(position,0.0); }\n",
)
handle = compiler.compile_stage(src)
```

## Linking a program

```python
prog = compiler.create_program({
    engine.ShaderStage.VERTEX: vs_source,
    engine.ShaderStage.FRAGMENT: fs_source,
})
```

## Generated / in-memory shaders

```python
handle = compiler.compile_from_memory(
    engine.ShaderStage.FRAGMENT,
    "#version 450\nout vec4 color;\nvoid main(){ color = vec4(1.0); }\n",
    identity=engine.ResourceKey("generated", "shaders/gen.frag"),
)
```

Generated shaders use the same `ShaderHandle` and compilation path. No
temporary file required.

## Includes

`#include "path.glsl"` directives are expanded safely:

- Relative to the current shader resource.
- Reject traversal escaping mount boundaries.
- Reject recursive include cycles.
- Reject missing includes.
- Reject excessive recursion.
- Expanded source cached.

```glsl
#version 450
#include "common.glsl"
out vec4 color;
void main(){ color = vec4(tint(vec3(1,0,0)),1); }
```

## Compile failure diagnostics

On failure, a clear `GraphicsDeviceError` is raised including the backend
compilation log and the owning resource identity where available. Partially
created backend resources are cleaned up.

```python
try:
    compiler.create_program({engine.ShaderStage.FRAGMENT: bad_src})
except engine.GraphicsDeviceError as exc:
    print("Link failed:", exc)
```

## Ownership direction

- Core shader: may depend on Core includes only.
- Module shader: may depend on Core and its own Module resources.
- Project shader: may depend on Core, selected Modules, and Project resources.

Tests may create mock VFS mount prefixes representing each scope.
