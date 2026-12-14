import time

from engine import Application, AppConfig, ResourceKey
from pymordial_level import Level, LevelManager, SpawnPoint


def test_level_registration_activate_deactivate_cleanup():
    app = Application(AppConfig(name="level"))
    app.start()
    manager = LevelManager()
    level = Level("main")
    level.add_spawn_point(SpawnPoint("start", position=(1.0, 2.0, 3.0)))
    manager.register(level)

    manager.transition_to(app, level)
    assert level.state == "active"
    entity = level.create_entity(app)
    app.ecs.add_transform(entity)
    assert app.ecs.is_alive(entity)

    level.deactivate(app)
    assert not app.ecs.is_alive(entity)
    assert level.active_spawn.name == "start"
    app.shutdown()


def test_level_spawn_selection():
    level = Level("main")
    level.add_spawn_point(SpawnPoint("start", position=(0.0, 0.0, 0.0)))
    level.add_spawn_point(SpawnPoint("checkpoint_01", position=(20.0, 1.0, 4.0)))
    spawn = level.select_spawn("checkpoint_01")
    assert spawn.name == "checkpoint_01"
    assert level.active_spawn.position == (20.0, 1.0, 4.0)


def test_async_level_preparation_main_thread_finalization():
    app = Application(AppConfig(name="async-level"))
    app.start()
    level = Level("async")
    ready = {"called": False}

    def prepare():
        time.sleep(0.01)
        return {"scene": "prepared"}

    def on_ready(result):
        ready["called"] = True
        level.activate(app)

    level.prepare_async(app, prepare, on_ready)
    for _ in range(20):
        app.tasks.finalize_main_thread()
        if ready["called"]:
            break
        time.sleep(0.005)

    assert ready["called"]
    assert level.prepare_result == {"scene": "prepared"}
    app.shutdown()


def test_level_resource_preparation():
    app = Application(AppConfig(name="resource-level"))
    app.start()
    level = Level("resources")
    key = ResourceKey("bytes", "assets/test.bin")
    app.resources.register_value(key, b"content")
    handle = level.prepare_resource(app, key)
    assert handle.is_ready
    assert handle.value == b"content"
    app.shutdown()


def test_level_transition_deactivates_previous():
    app = Application(AppConfig(name="transition"))
    app.start()
    manager = LevelManager()
    level_a = Level("a")
    level_b = Level("b")
    manager.register(level_a)
    manager.register(level_b)

    manager.transition_to(app, level_a)
    entity_a = level_a.create_entity(app)
    manager.transition_to(app, level_b)

    assert level_a.state == "inactive"
    assert level_b.state == "active"
    assert not app.ecs.is_alive(entity_a)
    app.shutdown()
