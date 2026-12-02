"""Top-level PyMordial Modules boundary.

This package is the home for optional, reusable higher-level functionality built
on public Engine APIs. Modules here are consumed by Projects and may depend on
``engine`` but never the reverse.

The Engine ModuleHost/Registry/Manifest infrastructure (``engine.app.*``) is the
single module system. This package is purely a namespace for module packages;
it does not create a second module system.

Module categories:
    gameplay   - ProjectModule lifecycle (on_attach/on_fixed_update/on_update/on_ui/on_event/on_detach)
    render_feature - RenderFeatureModule (on_register/on_unregister via RenderServices)
    tool       - ToolModule (developer tools, stripped in release builds)

A module declares its metadata via a ``MODULE_MANIFEST`` attribute (or
``get_module_manifest()`` callable) in its package ``__init__``, using
``engine.app.module_manifest.build_manifest``.

Example module layout::

    modules/
        my_module/
            __init__.py      # declares MODULE_MANIFEST
            module.py        # module implementation

A project consumes a module by importing it and registering it with
``engine.app.module_registry.ModuleRegistry``, then loading via
``ProjectApp.load_modules(registry)``.

Dependency direction::

    Projects -> Modules -> Engine
    Projects ------------> Engine

Forbidden: Engine -> Modules, Engine -> Projects, Modules -> Projects.
"""

from __future__ import annotations

__all__ = []
