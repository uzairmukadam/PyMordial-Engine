"""Integration test: Module dependency attach/update/detach order."""

import engine


def test_dependency_attach_update_detach_order():
    app = engine.Application(engine.AppConfig(name="test", fixed_hz=60.0, max_frames=0))
    attach_order = []
    update_order = []
    detach_order = []

    from engine.runtime.manifest import ModuleDependency, ModuleManifest

    class A(engine.Module):
        def on_attach(self, app):
            attach_order.append("A")

        def on_update(self, app, dt):
            update_order.append("A")

        def on_detach(self, app):
            detach_order.append("A")

    class B(engine.Module):
        def on_attach(self, app):
            attach_order.append("B")

        def on_update(self, app, dt):
            update_order.append("B")

        def on_detach(self, app):
            detach_order.append("B")

    app.add_module("pymordial.a", lambda: A())
    app.add_module("pymordial.b", lambda: B(), manifest=ModuleManifest(
        id="pymordial.b", version="1.0.0",
        dependencies=[ModuleDependency(module_id="pymordial.a")],
    ))
    app.start()
    assert attach_order == ["A", "B"]
    for _ in range(2):
        app.step(frame_time=0.016)
    assert update_order == ["A", "B", "A", "B"]
    app.modules.detach_all(app)
    assert detach_order == ["B", "A"]
    app.shutdown()
