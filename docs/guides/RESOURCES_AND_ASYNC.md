# Resources and Async Loading (NC-2)

Resources owns CPU resource lifetime. Future Graphics owns GPU objects.

## Mount a directory

```python
from engine import Application, AppConfig

app = Application(AppConfig(name="game"))
app.resources.mount_directory("assets", "data/assets")
```

## Register a loader

```python
from engine.resources import ResourceKey
from engine.resources.loaders import loader

def load_mesh_bytes(data, key):
    # decode bytes into a CPU mesh object
    return cpu_mesh

app.resources.register_loader("mesh", loader(load_mesh_bytes))
```

## Synchronous load

```python
key = ResourceKey("mesh", "assets/cube.mesh")
mesh = app.resources.load(key)   # blocks until ready
```

## Asynchronous request

```python
handle = app.resources.request(key)

# On the main thread each frame:
app.tasks.finalize_main_thread()

if handle.is_ready:
    mesh = handle.value
elif handle.state is engine.ResourceState.FAILED:
    err = handle.error
```

## Cancellation

```python
app.resources.release(key)   # drops one reference; cancels pending work if last
```

## Release / unload

```python
app.resources.release(key)   # release one reference
app.resources.unload(key)    # remove residency regardless of count
```

## Runtime-generated resources

```python
app.resources.register_value(key, cpu_mesh)   # READY without VFS/loader
```

## Failure handling

A failed handle retains its exception:

```python
if handle.state is engine.ResourceState.FAILED:
    raise handle.error
```

## Shutdown

`app.shutdown()` stops the loop, shuts Resources (cancels pending, unloads
residents), then shuts the TaskSystem.
