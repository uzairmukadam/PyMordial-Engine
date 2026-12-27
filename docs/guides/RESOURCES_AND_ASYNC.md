# Resources & Async

## Resource identity

```python
from engine import ResourceKey, ResourceState

key = ResourceKey("gltf", "models/hero.gltf")   # type, virtual path
```

Resource identity is separate from residency: the key names a resource whether
or not it is loaded.

## VFS

```python
app.resources.mount_directory("assets", "path/to/assets")
raw = app.resources.vfs.read_bytes("assets/models/hero.gltf")
size = app.resources.vfs.file_size("assets/models/hero.gltf")
for chunk in app.resources.vfs.read_chunks("assets/big.bin", chunk_size=65536):
    ...
part = app.resources.vfs.read_range("assets/big.bin", 0, 4096)
```

Mounts are virtual-prefix based; `..` escapes and absolute paths are rejected.

## Loading

Built-in loader types registered by Core:

| Type | Importer |
|---|---|
| `gltf`, `glb` | glTF 2.0 / GLB meshes (POSITION/NORMAL/TEXCOORD_0/indices) |
| `png` | 8-bit non-interlaced PNG textures |
| `ktx` | uncompressed 8-bit KTX1 textures |
| `audio`, `wav`, `ogg` | audio containers (WAV validated; OGG passed through) |
| `scene` | scene JSON (`engine.Scene`) |
| `mesh`, `texture` | legacy fixture formats (kept for compatibility) |

Async request:

```python
handle = app.resources.request(ResourceKey("gltf", "assets/hero.gltf"))
handle.wait(timeout=2.0)
if handle.is_ready:
    mesh = handle.value
elif handle.state is ResourceState.FAILED:
    raise handle.error
```

Synchronous load (blocks the main thread):

```python
mesh = app.resources.load(ResourceKey("gltf", "assets/hero.gltf"))
```

Release / unload:

```python
app.resources.release(key)   # decrement reference count; last release unloads
app.resources.unload(key)    # unload regardless of refcount
```

Custom loader:

```python
from engine.resources.loaders import loader

def decode(data, key): ...
def finalize(resource, key): ...   # main-thread step

app.resources.register_loader("mytype", loader(decode, finalize=finalize))
```

Loaders decode raw bytes into CPU resources (`CpuMesh`, `CpuTexture`, `Sound`,
`Scene`). GPU upload finalizers for mesh/texture are wired automatically by
Core's `Application`.

## PAK + Zstandard packaging

```python
from engine.resources.pak import PakReader, PakWriter, cook_directory

cook_directory("path/to/assets", "game.pak", compress=True)

writer = PakWriter(compress=True)
writer.add("models/hero.gltf", data_bytes)
writer.write("game.pak")

with PakReader("game.pak") as reader:
    blob = reader.read("models/hero.gltf")
    names = reader.list_files()
```

Archives support uncompressed and zstandard-compressed entries.

## TaskSystem

`app.tasks` provides background workers with a deterministic main-thread
finalization phase.

```python
def work(progress, cancellation):
    progress(0.25)
    if cancellation.is_cancellation_requested:
        return None
    ...
    return result

def done(handle):
    print(handle.state, handle.result)

handle = app.tasks.submit(
    work,
    on_complete=done,     # invoked on the main thread during finalization
    priority=0,           # higher values run first among pending tasks
    pool="cpu",           # "cpu" (default) or "io"
)
```

- If the callable declares a `cancellation` parameter, a `CancellationToken` is
  passed. `progress` gets a callable to report progress in `[0, 1]`.
- `handle.progress`, `handle.state`, `handle.result`, `handle.exception`,
  `handle.wait(timeout)`.
- `app.tasks.cancel(handle)` requests cooperative cancellation.
- `app.tasks.finalize_on_main(callback)` enqueues main-thread work.
- `app.tasks.finalize_main_thread(max_time_s=None, max_callbacks=None)` drains
  the finalizer queue with an optional budget (the engine loop calls this every
  frame).
- Workers must not mutate live ECS, GPU or other thread-affine state.

## LoadingState

Core provides a scene/level transition helper (`deactivate → prepare → activate`):

```python
state = engine.LoadingState(
    app.tasks,
    deactivate=lambda: current_scene.hide(),      # main thread immediately
    prepare=lambda: load_scene_data(),            # runs on the IO pool
    activate=lambda data: current_scene.show(data),  # main thread after task
    name="next-level",
)
state.begin()

# The loop keeps stepping and rendering while loading.
app.loop.on_render = lambda dt: draw_loading_screen(state.progress)

# Phases: LoadingPhase.IDLE / LOADING / READY / FAILED / CANCELLED
# state.is_loading, state.is_ready, state.progress, state.error
```

`prepare` runs in the background; `activate` (and the completion callback) run
on the main thread during task finalization.
