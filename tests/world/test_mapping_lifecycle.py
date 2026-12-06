"""W1 mapping lifecycle tests: SectorInstance state machine, entity spawn/destroy,
MapManager teardown, and ProjectApp shutdown integration.

These use the real ECS + Rapier physics managers with a minimal app stub, so no
GPU/window context is required.
"""

from __future__ import annotations

from engine.core.ecs import EntityManager
from engine.physics.rapier_world import PhysicsManager
from engine.world.mapping.map_manager import MapManager
from engine.world.mapping.schema import (
    CollisionDef,
    EntityDef,
    SectorDef,
    TransformDef,
    VisualDef,
)
from engine.world.mapping.sector import SectorInstance, SectorState


class _StubApp:
    """Minimal ProjectApp surface required by the mapping runtime."""

    def __init__(self) -> None:
        self.ecs = EntityManager(max_entities=1_000)
        self.physics = PhysicsManager()
        self.map_manager = MapManager(self)


def _sector_def() -> SectorDef:
    return SectorDef(
        name="lifecycle_sector",
        entities=[
            EntityDef(
                id="ground",
                transform=TransformDef(position=(0.0, 0.0, 0.0)),
                visual=VisualDef(shape="cube", color=(0.5, 0.5, 0.5)),
                collision=CollisionDef(shape="box", dimensions=(5.0, 0.5, 5.0)),
            ),
            EntityDef(
                id="crate",
                transform=TransformDef(position=(0.0, 2.0, 0.0)),
                visual=VisualDef(shape="cube"),
                collision=CollisionDef(shape="box", body_type="dynamic", dimensions=(0.5, 0.5, 0.5)),
            ),
        ],
    )


# ---------------------------------------------------------------------------
# F. Sector lifecycle
# ---------------------------------------------------------------------------


def test_sector_lifecycle_unloaded_load_activate_deactivate_unload():
    app = _StubApp()
    sector = SectorInstance(sector_def=None)  # UNLOADED (no def, no path)
    assert sector.state == SectorState.UNLOADED

    # Provide the definition directly (equivalent to a completed load).
    sector.sector_def = _sector_def()
    sector.load(app)
    assert sector.state == SectorState.LOADED

    assert sector.activate(app) is True
    assert sector.state == SectorState.ACTIVE
    assert sector.active_entity_count == 2
    assert app.ecs.active_count == 2

    sector.deactivate(app)
    assert sector.state == SectorState.LOADED
    assert sector.active_entity_count == 0
    assert app.ecs.active_count == 0

    sector.unload(app)
    assert sector.state == SectorState.UNLOADED
    # unload() only clears the cached definition when a file_path exists
    # (so it can be reloaded from disk); a directly-supplied def is retained.
    assert sector.sector_def is not None


# ---------------------------------------------------------------------------
# G. Entity spawn / destroy
# ---------------------------------------------------------------------------


def test_entity_spawn_creates_and_destroy_releases_ecs_entity():
    app = _StubApp()
    sector = SectorInstance(sector_def=_sector_def())
    sector.activate(app)

    node = sector.find_entity("crate")
    assert node is not None
    assert node.ecs_id is not None
    assert app.ecs.is_alive(node.ecs_id)

    ecs_id = node.ecs_id
    sector.deactivate(app)
    assert not app.ecs.is_alive(ecs_id)
    assert app.ecs.active_count == 0


# ---------------------------------------------------------------------------
# H. MapManager teardown
# ---------------------------------------------------------------------------


def test_map_manager_teardown_releases_sectors_and_systems():
    app = _StubApp()
    sector = SectorInstance(sector_def=_sector_def())
    sector.activate(app)
    app.map_manager.register_sector(sector)

    assert len(app.map_manager.active_sectors) == 1
    assert app.ecs.active_count == 2

    app.map_manager.teardown()

    assert app.map_manager.active_sectors == {}
    assert app.map_manager.active_map is None
    assert app.ecs.active_count == 0
    assert app.map_manager.script_runner._scripts == []
    assert app.map_manager.trigger_system._triggers == []


# ---------------------------------------------------------------------------
# I. Project shutdown integration
# ---------------------------------------------------------------------------


def test_project_shutdown_invokes_map_manager_teardown(monkeypatch):
    """ProjectApp.shutdown() must call map_manager.teardown() exactly once."""
    from engine.app import project_app as project_app_module

    calls = {"count": 0}

    class _FakeMapManager:
        def teardown(self) -> None:
            calls["count"] += 1

    # Build a bare ProjectApp instance without running __init__ (no GPU/window).
    app = project_app_module.ProjectApp.__new__(project_app_module.ProjectApp)
    app.state_manager = type("SM", (), {"stack_depth": 0})()
    app._modules = []
    app._module_host = None
    app.world_builder = None
    app.config = type("Cfg", (), {"screenshot": None})()
    app.ui = None
    app.system_monitor = None
    app.pipeline = None
    app.map_manager = _FakeMapManager()
    app.render_ctx = type("RC", (), {"destroy": lambda self: None})()

    app.shutdown()
    assert calls["count"] == 1
