"""Integration: a Module creates/mutates/destroys entities via public APIs."""

import engine


class EcsModule(engine.Module):
    def __init__(self) -> None:
        self.created = []

    def on_attach(self, app) -> None:
        e = app.ecs.create_entity()
        app.ecs.add_transform(e)
        app.ecs.set_trs(e, [1, 2, 3], [0, 0, 0, 1], [1, 1, 1])
        self.created.append(e)

    def on_update(self, app, dt) -> None:
        for e in self.created:
            tr = app.ecs.get_transform(e)
            if tr is not None:
                app.ecs.set_position(e, [tr.position[0] + dt, 0, 0])


def test_module_uses_ecs_public_api():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    mod = EcsModule()
    app.add_module("pymordial.ecsmod", lambda: mod)
    app.start()
    assert len(mod.created) == 1
    e = mod.created[0]
    assert app.ecs.is_alive(e) is True
    app.step(frame_time=0.016)
    tr = app.ecs.get_transform(e)
    assert tr.position[0] > 1.0
    app.ecs.destroy_entity(e)
    assert app.ecs.is_alive(e) is False
    app.shutdown()
