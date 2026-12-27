"""Tests for the Module registry, manifest, and host."""

import engine

from engine.runtime.manifest import ModuleDependency, ModuleManifest
from engine.runtime.module import Module
from engine.runtime.modules import ModuleResolutionError


def test_manifest_validation():
    manifest = ModuleManifest(id="pymordial.foo", version="1.0.0", entry="pkg.mod:Foo")
    assert engine.validate_manifest(manifest) == []


def test_manifest_invalid_id():
    manifest = ModuleManifest(id="Bad Id", version="1.0.0", entry="pkg.mod:Foo")
    errors = engine.validate_manifest(manifest)
    assert any("id" in e.lower() for e in errors)


def test_manifest_self_dependency():
    manifest = ModuleManifest(
        id="pymordial.foo", version="1.0.0", entry="pkg.mod:Foo",
        dependencies=[ModuleDependency(module_id="pymordial.foo")],
    )
    errors = engine.validate_manifest(manifest)
    assert any("itself" in e for e in errors)


def test_build_manifest():
    manifest = engine.build_manifest("pymordial.foo", dependencies=["pymordial.bar"])
    assert manifest.id == "pymordial.foo"
    assert manifest.dependencies[0].module_id == "pymordial.bar"


def test_module_registration_and_lookup():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start()
    created = []

    class MyMod(Module):
        def on_attach(self, app):
            created.append("attach")

    app.add_module("pymordial.mymod", lambda: MyMod())
    assert app.has_module("pymordial.mymod") is False  # not attached yet
    app.modules.attach_all(app)
    assert app.has_module("pymordial.mymod") is True
    assert app.get_module("pymordial.mymod") is not None
    assert created == ["attach"]
    app.shutdown()


def test_duplicate_id_rejected():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start()
    app.add_module("pymordial.dup", lambda: Module())
    try:
        app.add_module("pymordial.dup", lambda: Module())
        assert False, "expected ValueError"
    except ValueError:
        pass
    app.shutdown()


def test_dependency_resolution_order():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start()
    order = []

    class A(Module):
        def on_attach(self, app):
            order.append("A")

    class B(Module):
        def on_attach(self, app):
            order.append("B")

    class C(Module):
        def on_attach(self, app):
            order.append("C")

    # C depends on B depends on A
    app.add_module("pymordial.a", lambda: A())
    app.add_module("pymordial.b", lambda: B(), manifest=ModuleManifest(
        id="pymordial.b", version="1.0.0",
        dependencies=[ModuleDependency(module_id="pymordial.a")],
    ))
    app.add_module("pymordial.c", lambda: C(), manifest=ModuleManifest(
        id="pymordial.c", version="1.0.0",
        dependencies=[ModuleDependency(module_id="pymordial.b")],
    ))
    app.modules.attach_all(app)
    assert order == ["A", "B", "C"]
    app.shutdown()


def test_missing_dependency_fails():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start()
    app.add_module("pymordial.needs", lambda: Module(), manifest=ModuleManifest(
        id="pymordial.needs", version="1.0.0",
        dependencies=[ModuleDependency(module_id="pymordial.missing")],
    ))
    try:
        app.modules.attach_all(app)
        assert False, "expected ModuleResolutionError"
    except ModuleResolutionError:
        pass
    app.shutdown()


def test_cycle_detection():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start()
    app.add_module("pymordial.x", lambda: Module(), manifest=ModuleManifest(
        id="pymordial.x", version="1.0.0",
        dependencies=[ModuleDependency(module_id="pymordial.y")],
    ))
    app.add_module("pymordial.y", lambda: Module(), manifest=ModuleManifest(
        id="pymordial.y", version="1.0.0",
        dependencies=[ModuleDependency(module_id="pymordial.x")],
    ))
    try:
        app.modules.attach_all(app)
        assert False, "expected ModuleResolutionError"
    except ModuleResolutionError:
        pass
    app.shutdown()


def test_reverse_detach_order():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start()
    detach_order = []

    class A(Module):
        def on_detach(self, app):
            detach_order.append("A")

    class B(Module):
        def on_detach(self, app):
            detach_order.append("B")

    app.add_module("pymordial.a", lambda: A())
    app.add_module("pymordial.b", lambda: B(), manifest=ModuleManifest(
        id="pymordial.b", version="1.0.0",
        dependencies=[ModuleDependency(module_id="pymordial.a")],
    ))
    app.modules.attach_all(app)
    app.modules.detach_all(app)
    # B depends on A, so attach A then B; detach B then A
    assert detach_order == ["B", "A"]
    app.shutdown()


def test_module_update_dispatch_order():
    app = engine.Application(engine.AppConfig(name="test", fixed_hz=60.0, max_frames=3))
    updates = []

    class A(Module):
        def on_update(self, app, dt):
            updates.append("A")

    class B(Module):
        def on_update(self, app, dt):
            updates.append("B")

    app.add_module("pymordial.a", lambda: A())
    app.add_module("pymordial.b", lambda: B())
    app.run()
    assert updates == ["A", "B"] * 3
    app.shutdown()


def test_no_private_list_access_required():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    app.start()
    # Formal lookup only
    app.add_module("pymordial.lookup", lambda: Module())
    app.modules.attach_all(app)
    assert app.get_module("pymordial.lookup") is not None
    app.shutdown()
