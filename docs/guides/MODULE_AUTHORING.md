# Module Authoring

A **Module** is an optional, reusable capability layered over Core. Games can
use Modules without changing Core. Core Modules depend on `engine` (and on
declared Modules) — never on a Project.

## Manifest

Every module declares side-effect-free metadata:

```python
from engine import Module, build_manifest, validate_manifest

manifest = build_manifest(
    "mygame.gameplay",
    version="1.0.0",                 # MAJOR.MINOR.PATCH
    entry="my_game.gameplay:GameplayModule",  # informational (also loader seam)
    dependencies=["mygame.level"],            # required module ids
    optional_dependencies=[],                 # optional module ids
    description="Movement and combat policy",
)

validate_manifest(manifest)  # [] means valid
```

- `id` must be lowercase dotted segments (e.g. `mygame.gameplay`).
- `api_version` must match Core's module API major version (`1.0`).
- Dependencies are resolved once at attach time (deterministic topological
  order, ties broken by module id). Cycles and missing required dependencies
  raise `ModuleResolutionError`.
- Optional dependencies that are not registered are ignored.

Core constants: `engine.MODULE_API_VERSION`.

## Module contract

```python
class GameplayModule(Module):
    MODULE_MANIFEST = build_manifest("mygame.gameplay", version="1.0.0")

    def on_attach(self, app):
        # Cache Core services/dependencies once. Runs after dependencies attach.
        self.physics = app.physics
        self.ecs = app.ecs
        self.level = app.get_module("mygame.level")

    def on_fixed_update(self, app, dt):
        # Fixed-rate simulation tick (constant dt).
        ...

    def on_update(self, app, dt):
        # Variable-rate frame update.
        ...

    def on_detach(self, app):
        # Release module-owned resources/handles. Runs in reverse attach order.
        ...
```

`Module.enabled` can be toggled at runtime; disabled modules are skipped by
Core's cached hook lists.

## Registering a module

```python
app = engine.Application(engine.AppConfig(name="game"))

# Register an instance (manifest discovered from MODULE_MANIFEST if present):
app.add_module_instance(GameplayModule(), "mygame.gameplay")

# Or register a factory + explicit manifest:
app.add_module("mygame.gameplay", GameplayModule, manifest=manifest)

app.start()        # attaches all modules in dependency order
app.shutdown()     # detaches in reverse order
```

Lookup:

```python
app.has_module("mygame.gameplay")
app.get_module("mygame.gameplay")
```

Removal:

```python
app.modules.registry.unregister("mygame.gameplay")  # registry only
app.modules.detach_module("mygame.gameplay", app)   # detach a live module
```

## Hooks and hot-path rules

- Core caches `on_fixed_update` / `on_update` callables at attach time
  (`app.modules.fixed_hooks` / `.update_hooks`); do not rely on per-frame
  attribute probing inside Core.
- **No per-frame allocations** on hot paths: preallocate scratch arrays, reuse
  lists/dicts, use NumPy `out=` where possible.
- Resolve dependencies once in `on_attach`, never inside `on_update`.
- Keep `enabled` checks and module ordering cheap.
- UI/Input action mapping, character movement, levels and streaming policy are
  Module responsibilities, not Core policies.

## Threading

Workers may do background-safe work via `app.tasks`. They must not mutate live
ECS, GPU or other thread-affine state. Use `app.tasks.finalize_on_main(fn)` or
`on_complete` callbacks to apply results on the main thread.

## Testing modules

Use the Core test patterns: add the module to an `Application`, call
`app.start()`, step frames, and assert on module/Core state. Inject a fake
`Device` into `start_*(device=...)` when a test must avoid a real backend.

```python
def test_module_attaches_and_updates():
    app = engine.Application(engine.AppConfig(name="mod-test", headless=True))
    mod = GameplayModule()
    app.add_module_instance(mod, "mygame.gameplay")
    app.start()
    app.step(frame_time=1.0 / 60.0)
    app.shutdown()
```

## Native module basis (contract only)

Native (non-Python) modules are a future direction. Core reserves the seam:

- `engine.load_module_entry(entry)` — resolves Python `module.path:Attribute`
  entries; native library entries raise `NotImplementedError` for now.
- `engine.NATIVE_MODULE_ABI_VERSION`, `NativeModuleABI` — reserved stable-ABI
  contract placeholder.
- `engine.NativeModuleBridge` — dispatch bridge adapting plain hook callables to
  the Module lifecycle so a future loader can wrap native exports.

There is no native binary loader or execution runtime yet.
