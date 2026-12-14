from __future__ import annotations

from engine import Module, build_manifest

from .console import DeveloperConsole
from .diagnostics import DiagnosticRegistry


class DeveloperModule(Module):
    MODULE_MANIFEST = build_manifest(
        "pymordial.developer",
        entry="pymordial_developer.module:DeveloperModule",
        description="Developer diagnostics, snapshots and command model",
    )

    def __init__(self, app=None) -> None:
        self.registry = DiagnosticRegistry()
        self.console = DeveloperConsole(getattr(app, "config_registry", None))
        self.app = app

    def on_attach(self, app) -> None:
        self.app = app
        self.console.config_registry = app.config_registry

    def snapshot(self):
        if self.app is None:
            raise RuntimeError("DeveloperModule is not attached")
        return self.registry.collect_from_app(self.app)

    def register(self, name: str, source) -> None:
        self.registry.register(name, source)

    def unregister(self, name: str) -> bool:
        return self.registry.unregister(name)

    def on_detach(self, app) -> None:
        self.registry._sources.clear()
        self.console.history.clear()
