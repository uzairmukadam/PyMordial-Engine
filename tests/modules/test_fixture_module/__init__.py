"""Test-only fixture module for validating top-level module infrastructure.

This module is NOT a production feature. It exists solely to prove that the
Engine ModuleHost/Registry/Manifest can load and lifecycle a module from the
top-level ``modules.*`` namespace.

It declares itself as ``test.fixture_module`` (GAMEPLAY role) and records
lifecycle calls into a shared log so tests can assert attach/update/detach
ordering.
"""

from __future__ import annotations

from engine.app.module import ProjectModule
from engine.app.module_manifest import ModuleRole, build_manifest

MODULE_MANIFEST = build_manifest(
    "test.fixture_module",
    version="1.0.0",
    role=ModuleRole.GAMEPLAY,
    entry="tests.modules.test_fixture_module:FixtureModule",
    capabilities=("test.fixture",),
    description="Test-only fixture module for module infrastructure validation.",
)


class FixtureModule(ProjectModule):
    """Records lifecycle calls into a shared log."""

    name = "FixtureModule"

    def __init__(self) -> None:
        self.log: list[str] = []
        self.attached = False
        self.detached = False

    def on_attach(self, app) -> None:
        self.attached = True
        self.log.append("attach")

    def on_fixed_update(self, app, dt: float) -> None:
        self.log.append(f"fixed:{dt:.3f}")

    def on_update(self, app, dt: float) -> None:
        self.log.append(f"update:{dt:.3f}")

    def on_ui(self, app) -> None:
        self.log.append("ui")

    def on_event(self, app, event) -> bool:
        self.log.append(f"event:{getattr(event, 'type', '?')}")
        return False

    def on_detach(self, app) -> None:
        self.detached = True
        self.log.append("detach")
