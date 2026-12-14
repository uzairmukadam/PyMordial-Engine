from pymordial_developer import DeveloperModule, DiagnosticRegistry, DeveloperConsole
from engine import CVar, ConfigRegistry, Application, AppConfig


def test_diagnostic_registration_snapshot_and_failure_isolation():
    registry = DiagnosticRegistry()
    registry.register("character", lambda: {"grounded": True})
    registry.register("broken", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
    result = registry.collect()
    assert result["character"]["grounded"]
    assert "boom" in result["broken"]["message"]
    assert registry.unregister("character")
    assert "character" not in registry.collect()


def test_console_commands_history_and_cvars():
    config = ConfigRegistry()
    config.register(CVar("game.speed", 1.0))
    console = DeveloperConsole(config)
    console.register("hello", lambda args: "world")
    assert console.execute("hello").success
    assert console.execute("set game.speed 2.5").success
    assert console.execute("get game.speed").text == "2.5"
    assert console.execute("missing").success is False
    assert console.history == ["hello", "set game.speed 2.5", "get game.speed", "missing"]


def test_developer_snapshot_application():
    app = Application(AppConfig(name="debug"))
    module = DeveloperModule(app)
    module.register("character", lambda: {"speed": 3.0})
    snapshot = module.snapshot()
    assert snapshot.application["started"] is False
    assert snapshot.character == {"speed": 3.0}
