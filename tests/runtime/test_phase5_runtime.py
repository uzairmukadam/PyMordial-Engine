"""Phase 5 runtime tests: cached module hooks, unregister, native basis."""

import pytest

import engine


class _CountingModule(engine.Module):
    def __init__(self):
        self.attached = 0
        self.fixed = 0
        self.updated = 0
        self.detached = 0

    def on_attach(self, app):
        self.attached += 1

    def on_fixed_update(self, app, dt):
        self.fixed += 1

    def on_update(self, app, dt):
        self.updated += 1

    def on_detach(self, app):
        self.detached += 1


def test_module_hooks_cached_and_called():
    app = engine.Application(engine.AppConfig(name="hooks-test"))
    module = _CountingModule()
    app.add_module_instance(module, "test.module")
    app.start()
    try:
        assert len(app.modules.fixed_hooks) == 1
        assert len(app.modules.update_hooks) == 1
        app.step(frame_time=1.0 / 60.0)
        assert module.attached == 1
        assert module.fixed >= 1
        assert module.updated >= 1
        assert app.modules.detach_module("test.module", app) is True
        assert module.detached == 1
        assert app.modules.fixed_hooks == ()
    finally:
        app.shutdown()


def test_module_registry_unregister():
    registry = engine.ModuleRegistry()
    registry.register("a.b", lambda: object())
    assert "a.b" in registry
    assert registry.unregister("a.b") is True
    assert "a.b" not in registry
    assert registry.unregister("a.b") is False


def test_native_module_basis_seam():
    events = []
    bridge = engine.NativeModuleBridge(
        module_id="native.demo",
        attach_fn=lambda app: events.append("attach"),
        fixed_update_fn=lambda app, dt: events.append("fixed"),
        update_fn=lambda app, dt: events.append("update"),
        detach_fn=lambda app: events.append("detach"),
    )
    bridge.on_attach(None)
    bridge.on_fixed_update(None, 0.016)
    bridge.on_update(None, 0.016)
    bridge.on_detach(None)
    assert events == ["attach", "fixed", "update", "detach"]

    # Python entries resolve through the shared loader seam.
    cls = engine.load_module_entry("engine.runtime.native:NativeModuleBridge")
    assert cls is engine.NativeModuleBridge

    with pytest.raises(NotImplementedError):
        engine.load_module_entry("native/demo.so:module")
    with pytest.raises(ValueError):
        engine.load_module_entry("invalid-entry")
