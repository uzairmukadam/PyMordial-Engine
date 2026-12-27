# Module Authoring

A Module is a reusable engine capability layered over Core. Modules are the
middle layer of the Project → Modules → Core dependency direction.

## Module manifest

Every module declares side-effect-free metadata via a `ModuleManifest`:

- `id` — lowercase dotted identifier (e.g. `pymordial.foo`)
- `version` — MAJOR.MINOR.PATCH
- `api_version` — must match the Core's module API major version (`1.0`)
- `entry` — `module.path:ClassName` (informational)
- `dependencies` — required module dependencies
- `optional_dependencies` — optional module dependencies
- `description` — human-readable summary

Build one with `engine.build_manifest(...)` or construct a `ModuleManifest`
directly. Validate with `engine.validate_manifest(manifest)` before
initialization.

## Dependency declaration

Declare required dependencies in the manifest. The registry:

- rejects duplicate module IDs
- verifies every manifest before initialization
- detects missing required dependencies (actionable errors)
- detects dependency cycles
- produces a deterministic topological attach order (ties broken by module id)

Optional dependencies that are not registered produce no error.

## Attach / detach

Implement the `Module` base contract:

```python
from engine import Module

class MyModule(Module):
    def on_attach(self, app):
        # Called once, after dependencies are attached
        self.other = app.modules.get("pymordial.other")

    def on_fixed_update(self, app, dt):
        # Fixed simulation tick
        pass

    def on_update(self, app, dt):
        # Variable frame update
        pass

    def on_detach(self, app):
        # Called once during shutdown or removal
        pass
```

Attach order is deterministic; detach reverses it.

## Module lookup

Use the formal public API — never reach into private collections:

```python
app.modules.get("pymordial.foo")      # instance or None
app.modules.has_module("pymordial.foo")
```

Do not use `app._modules` or similar.

## Public Core-only dependency rule

Modules depend only on Core. A Module must not import:

- other Projects
- other Modules except through declared dependencies and `app.modules.get()`
- future subsystems that do not yet exist (graphics, physics, audio, etc.)

Cache looked-up dependencies in `on_attach` rather than looking them up every
frame.

## Performance expectations

- Module order is resolved once at startup and cached.
- Per-frame update iterates an already-resolved list; no per-frame sorting or
  reflection.
- Avoid per-frame temporary allocations in `on_update`/`on_fixed_update`.

## Native Module compatibility (basis only)

Native (non-Python) Modules are a future direction. Core provides the seam but
no native runtime yet:

- `ModuleManifest.entry` — Python entries (`module.path:Attribute`) resolve via
  `engine.load_module_entry(...)`. Native library entries currently raise
  `NotImplementedError` and are reserved for a future loader.
- `engine.NATIVE_MODULE_ABI_VERSION` and `engine.runtime.native.NativeModuleABI`
  — reserved stable-ABI contract placeholder.
- `engine.NativeModuleBridge` — dispatch bridge adapting hook callables to the
  Module lifecycle so a future native loader can wrap exported hooks.
- `api_version` — manifest-level compatibility gate (validated by the registry).
