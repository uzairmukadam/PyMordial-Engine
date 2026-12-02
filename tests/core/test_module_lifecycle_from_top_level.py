"""Validate that the Engine ModuleHost/Registry/Manifest can load and lifecycle
a module from the top-level ``modules.*`` namespace.

This uses a test-only fixture module (``tests.modules.test_fixture_module``)
rather than a production feature, proving the infrastructure works for any
top-level module package.
"""

from __future__ import annotations

from engine.app.module_registry import ModuleHost, ModuleRegistry


class _FakeApp:
    """Minimal stand-in for ProjectApp sufficient for module lifecycle hooks."""

    def __init__(self) -> None:
        self.registered_features: list[object] = []

    def register_render_feature(self, feature):
        self.registered_features.append(feature)
        return feature

    def unregister_render_feature(self, feature):
        if feature in self.registered_features:
            self.registered_features.remove(feature)
        return True


def test_top_level_module_registers_and_lifecycles():
    """A top-level module package can register, attach, update, and detach."""

    from tests.modules.test_fixture_module import FixtureModule

    registry = ModuleRegistry()
    registry.register("test.fixture_module", lambda: FixtureModule())

    report = registry.validate()
    assert report.is_valid, report.errors

    ordered = registry.resolve()
    assert [record.module_id for record in ordered] == ["test.fixture_module"]

    app = _FakeApp()
    host = ModuleHost(registry)
    instances = host.attach_all(app)

    assert len(instances) == 1
    module = instances[0]
    assert isinstance(module, FixtureModule)
    assert module.attached
    assert "attach" in module.log

    # Simulate fixed and variable update ticks.
    module.on_fixed_update(app, 0.016)
    module.on_update(app, 0.016)
    module.on_ui(app)
    assert "fixed:0.016" in module.log
    assert "update:0.016" in module.log
    assert "ui" in module.log

    host.detach_all(app)
    assert module.detached
    assert "detach" in module.log


def test_top_level_module_manifest_is_valid():
    """The fixture module declares a valid manifest."""

    from tests.modules.test_fixture_module import MODULE_MANIFEST

    from engine.app.module_manifest import validate_manifest

    report = validate_manifest(MODULE_MANIFEST)
    assert report.is_valid, report.errors
    assert MODULE_MANIFEST.id == "test.fixture_module"
    assert MODULE_MANIFEST.role.value == "gameplay"
