"""W1 mapping lifecycle tests: SectorInstance state machine, entity spawn/destroy,
MapManager teardown, and ProjectApp shutdown integration.

These use the real ECS + Rapier physics managers with a minimal app stub, so no
GPU/window context is required.
"""

from __future__ import annotations

import pytest

from engine.core.ecs import EntityManager
from engine.physics.rapier_world import PhysicsManager
from engine.world.mapping.map_manager import MapManager
from engine.world.mapping.prefab_manager import PrefabManager
from engine.world.mapping.entity_identity import (
    AmbiguousEntityAddressError,
    EntityAddress,
)
from engine.world.mapping.schema import (
    CollisionDef,
    EntityDef,
    MappingSchemaError,
    ScriptDef,
    SectorDef,
    TransformDef,
    TriggerDef,
    VisualDef,
    save_sector_file,
)
from engine.world.mapping.sector import SectorInstance, SectorState
from engine.world.mapping.script_runner import EntityScript, register_script_type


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


@register_script_type("LifecycleTestScript")
class LifecycleTestScript(EntityScript):
    instances: list["LifecycleTestScript"] = []

    def __init__(self) -> None:
        super().__init__()
        self.spawn_count = 0
        self.despawn_count = 0
        LifecycleTestScript.instances.append(self)

    def on_spawn(self, node, app, params) -> None:
        super().on_spawn(node, app, params)
        self.spawn_count += 1

    def on_despawn(self) -> None:
        super().on_despawn()
        self.despawn_count += 1


@register_script_type("SignalTestScript")
class SignalTestScript(EntityScript):
    instances: list["SignalTestScript"] = []

    def __init__(self) -> None:
        super().__init__()
        self.signals: list[str] = []
        self.despawn_count = 0
        SignalTestScript.instances.append(self)

    def on_signal(self, signal, payload=None) -> None:
        self.signals.append(signal)

    def on_despawn(self) -> None:
        super().on_despawn()
        self.despawn_count += 1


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


# ---------------------------------------------------------------------------
# SLH-1A: transactional activation and lifecycle regressions
# ---------------------------------------------------------------------------


def test_staged_activation_completes_and_reactivation_is_fresh():
    app = _StubApp()
    sector = SectorInstance(sector_def=_sector_def())

    assert sector.activate(app, budget=1) is False
    assert sector.state == SectorState.ACTIVATING
    assert app.ecs.active_count == 1

    assert sector.activate(app, budget=1) is True
    assert sector.state == SectorState.ACTIVE
    first_ids = list(sector.entity_ids)
    assert app.ecs.active_count == 2

    sector.deactivate(app)
    assert sector.state == SectorState.LOADED
    assert sector.root_nodes == []
    assert sector.entity_ids == []
    assert all(not app.ecs.is_alive(eid) for eid in first_ids)
    assert app.physics.get_all_collider_meta() == {}

    assert sector.activate(app) is True
    assert sector.state == SectorState.ACTIVE
    assert all(app.ecs.is_alive(eid) for eid in sector.entity_ids)
    assert len(app.physics.get_all_collider_meta()) == 2

    sector.deactivate(app)
    assert app.ecs.active_count == 0


def test_activation_callback_not_fired_on_staged_failure(monkeypatch):
    app = _StubApp()
    sector_def = SectorDef(
        name="callback_failure",
        entities=[
            EntityDef(
                id="before",
                visual=VisualDef(shape="cube"),
                collision=CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5)),
            ),
            EntityDef(
                id="failing",
                visual=VisualDef(shape="cube"),
                collision=CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5)),
            ),
        ],
    )
    sector = SectorInstance(sector_def=sector_def)
    callbacks = {"activate": 0, "deactivate": 0}
    sector.on_activate(lambda _sector: callbacks.__setitem__("activate", callbacks["activate"] + 1))
    sector.on_deactivate(lambda _sector: callbacks.__setitem__("deactivate", callbacks["deactivate"] + 1))

    original_attach = PhysicsManager.attach_primitive_collider
    calls = {"count": 0}

    def fail_second_attach(self, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("test collider attachment failure")
        return original_attach(self, *args, **kwargs)

    monkeypatch.setattr(PhysicsManager, "attach_primitive_collider", fail_second_attach)

    assert sector.activate(app, budget=1) is False
    assert sector.state == SectorState.ACTIVATING
    with pytest.raises(RuntimeError, match="test collider attachment failure"):
        sector.activate(app)

    assert sector.state == SectorState.LOADED
    assert sector.root_nodes == []
    assert sector.entity_ids == []
    assert app.ecs.active_count == 0
    assert app.physics.get_all_collider_meta() == {}
    assert callbacks == {"activate": 0, "deactivate": 0}


def test_physics_attachment_failure_rolls_back_failing_and_prior_nodes(monkeypatch):
    app = _StubApp()
    sector_def = SectorDef(
        name="rollback",
        entities=[
            EntityDef(
                id="first",
                visual=VisualDef(shape="cube"),
                collision=CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5)),
            ),
            EntityDef(
                id="second",
                visual=VisualDef(shape="cube"),
                collision=CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5)),
            ),
        ],
    )
    sector = SectorInstance(sector_def=sector_def)
    original_attach = PhysicsManager.attach_primitive_collider
    calls = {"count": 0}

    def fail_attach(self, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("injected attach failure")
        return original_attach(self, *args, **kwargs)

    monkeypatch.setattr(PhysicsManager, "attach_primitive_collider", fail_attach)
    with pytest.raises(RuntimeError, match="injected attach failure"):
        sector.activate(app)

    assert sector.state == SectorState.LOADED
    assert sector.root_nodes == []
    assert sector.entity_ids == []
    assert app.ecs.active_count == 0
    assert app.physics.get_all_collider_meta() == {}


def test_repeated_lifecycle_operations_are_safe():
    app = _StubApp()
    sector = SectorInstance(sector_def=_sector_def())

    assert sector.activate(app) is True
    assert sector.activate(app) is True
    assert app.ecs.active_count == 2

    sector.deactivate(app)
    sector.deactivate(app)
    assert sector.state == SectorState.LOADED
    assert app.ecs.active_count == 0

    sector.unload(app)
    sector.unload(app)
    assert sector.state == SectorState.UNLOADED

    sector.activate(app)
    assert sector.state == SectorState.ACTIVE


def test_normal_deactivation_callback_fires_once():
    app = _StubApp()
    sector = SectorInstance(sector_def=_sector_def())
    deactivation_calls = {"count": 0}
    sector.on_deactivate(lambda _sector: deactivation_calls.__setitem__("count", deactivation_calls["count"] + 1))

    sector.activate(app)
    sector.deactivate(app)
    sector.deactivate(app)

    assert deactivation_calls["count"] == 1


def test_nested_entity_cleanup_and_reactivation():
    app = _StubApp()
    sector_def = SectorDef(
        name="nested",
        entities=[
            EntityDef(
                id="root",
                visual=VisualDef(shape="cube"),
                collision=CollisionDef(shape="box", dimensions=(1.0, 1.0, 1.0)),
                children=[
                    EntityDef(
                        id="child",
                        visual=VisualDef(shape="cube"),
                        collision=CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5)),
                        children=[
                            EntityDef(
                                id="grandchild",
                                visual=VisualDef(shape="cube"),
                                collision=CollisionDef(shape="box", dimensions=(0.25, 0.25, 0.25)),
                            )
                        ],
                    )
                ],
            )
        ],
    )
    sector = SectorInstance(sector_def=sector_def)

    assert sector.activate(app) is True
    assert sector.find_entity("root") is not None
    assert sector.find_entity("child") is not None
    assert sector.find_entity("grandchild") is not None
    assert app.ecs.active_count == 3
    assert len(app.physics.get_all_collider_meta()) == 3

    sector.deactivate(app)
    assert app.ecs.active_count == 0
    assert app.physics.get_all_collider_meta() == {}
    assert sector.root_nodes == []


def test_script_and_trigger_reactivation_has_no_duplicate_registrations():
    app = _StubApp()
    LifecycleTestScript.instances.clear()
    sector_def = SectorDef(
        name="script_trigger",
        entities=[
            EntityDef(
                id="script_node",
                visual=VisualDef(shape="cube"),
                scripts=[ScriptDef("LifecycleTestScript", {"value": 1})],
                trigger=TriggerDef(shape="box", dimensions=(1.0, 1.0, 1.0)),
            )
        ],
    )
    sector = SectorInstance(sector_def=sector_def)

    sector.activate(app)
    assert len(app.map_manager.script_runner._scripts) == 1
    assert len(app.map_manager.trigger_system._triggers) == 1
    first_script = app.map_manager.script_runner._scripts[0]
    assert first_script.despawn_count == 0

    sector.deactivate(app)
    assert app.map_manager.script_runner._scripts == []
    assert app.map_manager.trigger_system._triggers == []
    assert first_script.despawn_count == 1
    assert first_script.is_active is False

    sector.activate(app)
    assert len(app.map_manager.script_runner._scripts) == 1
    assert len(app.map_manager.trigger_system._triggers) == 1
    assert app.map_manager.script_runner._scripts[0] is not first_script

    sector.deactivate(app)
    assert app.map_manager.script_runner._scripts == []
    assert app.map_manager.trigger_system._triggers == []


def test_streaming_director_and_mapmanager_teardown_clear_stale_requests():
    app = _StubApp()
    sector = SectorInstance(sector_def=_sector_def())
    app.map_manager.register_sector(sector)
    app.map_manager.streaming_director.request_stream(sector.name, mode="ACTIVATE")
    assert app.map_manager.streaming_director._staged_queue

    app.map_manager.teardown()

    assert app.map_manager.streaming_director._sectors == {}
    assert app.map_manager.streaming_director._staged_queue == []
    assert app.map_manager.active_sectors == {}
    assert app.map_manager.active_map is None


def test_failed_sector_rollback_preserves_other_active_sector(monkeypatch):
    app = _StubApp()
    sector_a = SectorInstance(
        sector_def=SectorDef(
            name="sector_a",
            entities=[EntityDef(
                id="a_entity",
                visual=VisualDef(shape="cube"),
                collision=CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5)),
            )],
        )
    )
    assert sector_a.activate(app) is True
    a_id = sector_a.entity_ids[0]

    sector_b = SectorInstance(
        sector_def=SectorDef(
            name="sector_b",
            entities=[
                EntityDef(
                    id="b_first",
                    visual=VisualDef(shape="cube"),
                    collision=CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5)),
                ),
                EntityDef(
                    id="b_failure",
                    visual=VisualDef(shape="cube"),
                    collision=CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5)),
                ),
            ],
        )
    )
    original_attach = PhysicsManager.attach_primitive_collider
    calls = {"count": 0}

    def fail_on_second(self, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            raise RuntimeError("sector b failure")
        return original_attach(self, *args, **kwargs)

    monkeypatch.setattr(PhysicsManager, "attach_primitive_collider", fail_on_second)

    with pytest.raises(RuntimeError, match="sector b failure"):
        sector_b.activate(app)

    assert sector_b.state == SectorState.LOADED
    assert sector_b.root_nodes == []
    assert sector_b.entity_ids == []
    assert sector_a.state == SectorState.ACTIVE
    assert app.ecs.is_alive(a_id)
    assert app.ecs.active_count == 1


# ---------------------------------------------------------------------------
# SLH-1B.2: structured multi-Sector entity identity
# ---------------------------------------------------------------------------


def _tree_sector(name: str) -> SectorDef:
    return SectorDef(
        name=name,
        entities=[
            EntityDef(
                id="tree_001",
                visual=VisualDef(shape="cube"),
                collision=CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5)),
            )
        ],
    )


def test_same_local_id_in_two_sectors_and_qualified_lookup():
    app = _StubApp()
    sector_a = SectorInstance(sector_def=_tree_sector("A"))
    sector_b = SectorInstance(sector_def=_tree_sector("B"))

    assert sector_a.activate(app) is True
    assert sector_b.activate(app) is True
    app.map_manager.register_sector(sector_a)
    app.map_manager.register_sector(sector_b)

    node_a = sector_a.find_entity("tree_001")
    node_b = sector_b.find_entity("tree_001")
    assert node_a is not None
    assert node_b is not None
    assert node_a is not node_b
    assert app.map_manager.find_entity(EntityAddress("A", "tree_001")) is node_a
    assert app.map_manager.find_entity(EntityAddress("B", "tree_001")) is node_b


def test_unqualified_lookup_ambiguity_unique_and_missing():
    app = _StubApp()
    sector_a = SectorInstance(
        sector_def=SectorDef(
            name="A",
            entities=[
                EntityDef(id="unique_lamp"),
                EntityDef(
                    id="tree_001",
                    visual=VisualDef(shape="cube"),
                ),
            ],
        )
    )
    sector_b = SectorInstance(sector_def=_tree_sector("B"))
    assert sector_a.activate(app) is True
    assert sector_b.activate(app) is True
    app.map_manager.register_sector(sector_a)
    app.map_manager.register_sector(sector_b)

    with pytest.raises(AmbiguousEntityAddressError) as exc:
        app.map_manager.find_entity("tree_001")
    assert exc.value.entity_id == "tree_001"
    assert exc.value.sector_ids == ("A", "B")

    assert app.map_manager.find_entity("unique_lamp") is not None
    assert app.map_manager.find_entity("missing_entity") is None


def test_unqualified_lookup_becomes_unique_after_deactivation_and_reactivation():
    app = _StubApp()
    sector_a = SectorInstance(sector_def=_tree_sector("A"))
    sector_b = SectorInstance(sector_def=_tree_sector("B"))
    sector_a.activate(app)
    sector_b.activate(app)
    app.map_manager.register_sector(sector_a)
    app.map_manager.register_sector(sector_b)

    sector_a.deactivate(app)
    assert app.map_manager.find_entity(EntityAddress("A", "tree_001")) is None
    assert app.map_manager.find_entity(EntityAddress("B", "tree_001")) is sector_b.find_entity("tree_001")
    assert app.map_manager.find_entity("tree_001") is sector_b.find_entity("tree_001")

    sector_a.activate(app)
    assert app.map_manager.find_entity(EntityAddress("A", "tree_001")) is sector_a.find_entity("tree_001")
    assert app.map_manager.find_entity(EntityAddress("B", "tree_001")) is sector_b.find_entity("tree_001")
    with pytest.raises(AmbiguousEntityAddressError):
        app.map_manager.find_entity("tree_001")


def test_recursive_root_descendant_and_deep_duplicates_rejected():
    cases = [
        SectorDef(
            name="nested",
            entities=[
                EntityDef(id="root_a", children=[EntityDef(id="shared")]),
                EntityDef(id="root_b", children=[EntityDef(id="shared")]),
            ],
        ),
        SectorDef(
            name="root_child",
            entities=[
                EntityDef(id="shared"),
                EntityDef(id="root_b", children=[EntityDef(id="shared")]),
            ],
        ),
        SectorDef(
            name="deep",
            entities=[
                EntityDef(
                    id="root",
                    children=[
                        EntityDef(
                            id="branch",
                            children=[EntityDef(id="deep_shared")],
                        )
                    ],
                ),
                EntityDef(
                    id="other",
                    children=[
                        EntityDef(
                            id="branch",
                            children=[EntityDef(id="deep_shared")],
                        )
                    ],
                ),
            ],
        ),
    ]

    app = _StubApp()
    for sector_def in cases:
        sector = SectorInstance(sector_def=sector_def)
        with pytest.raises(MappingSchemaError):
            sector.activate(app)


def test_same_descendant_id_is_valid_across_sectors():
    app = _StubApp()
    sector_a = SectorInstance(
        sector_def=SectorDef(
            name="A",
            entities=[EntityDef(id="root", children=[EntityDef(id="shared_child")])],
        )
    )
    sector_b = SectorInstance(
        sector_def=SectorDef(
            name="B",
            entities=[EntityDef(id="root", children=[EntityDef(id="shared_child")])],
        )
    )

    assert sector_a.activate(app) is True
    assert sector_b.activate(app) is True
    assert sector_a.find_entity("shared_child") is not None
    assert sector_b.find_entity("shared_child") is not None


def test_duplicate_sector_identity_is_rejected_on_registration():
    app = _StubApp()
    sector_a = SectorInstance(sector_def=_tree_sector("duplicate"))
    sector_b = SectorInstance(sector_def=_tree_sector("duplicate"))

    app.map_manager.register_sector(sector_a)
    with pytest.raises(MappingSchemaError, match="same identity 'duplicate'"):
        app.map_manager.register_sector(sector_b)


def test_file_backed_sector_uses_final_json_name_for_identity(tmp_path):
    app = _StubApp()
    path = tmp_path / "filename_alias.json"
    save_sector_file(
        SectorDef(
            name="final_village",
            entities=[EntityDef(id="tree_001")],
        ),
        path,
    )

    sector = SectorInstance(file_path=path)
    app.map_manager.register_sector(sector)

    assert sector.sector_id == "final_village"
    assert sector.name == "final_village"
    assert "filename_alias" not in app.map_manager.active_sectors
    assert app.map_manager.active_sectors["final_village"] is sector


def test_entity_address_value_semantics():
    address = EntityAddress("A", "tree_001")
    assert address == EntityAddress("A", "tree_001")
    assert address != EntityAddress("B", "tree_001")
    assert hash(address) == hash(EntityAddress("A", "tree_001"))

    with pytest.raises(ValueError):
        EntityAddress("", "tree_001")
    with pytest.raises(ValueError):
        EntityAddress("A", " ")


def test_duplicate_file_backed_sector_identity_is_rejected(tmp_path):
    app = _StubApp()
    path_a = tmp_path / "a_alias.json"
    path_b = tmp_path / "b_alias.json"
    save_sector_file(SectorDef(name="same_final", entities=[]), path_a)
    save_sector_file(SectorDef(name="same_final", entities=[]), path_b)

    app.map_manager.register_sector(SectorInstance(file_path=path_a))
    with pytest.raises(MappingSchemaError, match="same identity 'same_final'"):
        app.map_manager.register_sector(SectorInstance(file_path=path_b))


def test_prefab_expanded_duplicate_descendant_is_rejected():
    app = _StubApp()
    prefab_mgr = PrefabManager()
    prefab_mgr.register_template(
        "lever",
        EntityDef(id="template_root", children=[EntityDef(id="shared_child")]),
    )
    sector = SectorInstance(
        sector_def=SectorDef(
            name="prefab_collision",
            entities=[
                EntityDef(id="lever_a", prefab="lever"),
                EntityDef(id="lever_b", prefab="lever"),
            ],
        ),
        prefab_manager=prefab_mgr,
    )

    with pytest.raises(MappingSchemaError, match="duplicate entity id 'shared_child'"):
        sector.activate(app)


# ---------------------------------------------------------------------------
# SLH-1B.3: qualified ScriptRunner identity
# ---------------------------------------------------------------------------


def _scripted_sector(name: str, *entity_ids: str) -> SectorDef:
    return SectorDef(
        name=name,
        entities=[
            EntityDef(
                id=eid,
                visual=VisualDef(shape="cube"),
                scripts=[ScriptDef("SignalTestScript")],
            )
            for eid in entity_ids
        ],
    )


def _activate_pair(app, sector_a_def, sector_b_def):
    sector_a = SectorInstance(sector_def=sector_a_def)
    sector_b = SectorInstance(sector_def=sector_b_def)
    assert sector_a.activate(app) is True
    assert sector_b.activate(app) is True
    app.map_manager.register_sector(sector_a)
    app.map_manager.register_sector(sector_b)
    return sector_a, sector_b


def _script_for(app, sector_id: str, entity_id: str) -> SignalTestScript:
    bucket = app.map_manager.script_runner._script_by_entity[EntityAddress(sector_id, entity_id)]
    assert len(bucket) == 1
    return bucket[0]


def test_duplicate_local_script_ids_coexist_under_qualified_addresses():
    app = _StubApp()
    SignalTestScript.instances.clear()
    _activate_pair(app, _scripted_sector("A", "switch"), _scripted_sector("B", "switch"))

    runner = app.map_manager.script_runner
    assert EntityAddress("A", "switch") in runner._script_by_entity
    assert EntityAddress("B", "switch") in runner._script_by_entity
    assert _script_for(app, "A", "switch") is not _script_for(app, "B", "switch")


def test_qualified_signal_targets_only_its_sector():
    app = _StubApp()
    SignalTestScript.instances.clear()
    _activate_pair(app, _scripted_sector("A", "switch"), _scripted_sector("B", "switch"))
    script_a = _script_for(app, "A", "switch")
    script_b = _script_for(app, "B", "switch")

    assert app.map_manager.signal_entity(EntityAddress("A", "switch"), "OPEN") == 1
    assert script_a.signals == ["OPEN"]
    assert script_b.signals == []

    assert app.map_manager.signal_entity(EntityAddress("B", "switch"), "CLOSE") == 1
    assert script_b.signals == ["CLOSE"]
    assert script_a.signals == ["OPEN"]


def test_missing_qualified_target_does_not_fall_back():
    app = _StubApp()
    SignalTestScript.instances.clear()
    _activate_pair(app, _scripted_sector("A", "switch"), _scripted_sector("B", "switch"))
    script_b = _script_for(app, "B", "switch")

    assert app.map_manager.signal_entity(EntityAddress("missing", "switch"), "OPEN") == 0
    assert script_b.signals == []


def test_unique_legacy_signal_resolves_single_address():
    app = _StubApp()
    SignalTestScript.instances.clear()
    _activate_pair(app, _scripted_sector("A", "switch"), _scripted_sector("B", "other"))
    script_a = _script_for(app, "A", "switch")

    assert app.map_manager.signal_entity("switch", "OPEN") == 1
    assert script_a.signals == ["OPEN"]


def test_ambiguous_legacy_signal_is_side_effect_free():
    app = _StubApp()
    SignalTestScript.instances.clear()
    _activate_pair(app, _scripted_sector("A", "switch"), _scripted_sector("B", "switch"))
    script_a = _script_for(app, "A", "switch")
    script_b = _script_for(app, "B", "switch")

    with pytest.raises(AmbiguousEntityAddressError) as exc:
        app.map_manager.signal_entity("switch", "OPEN")
    assert exc.value.sector_ids == ("A", "B")
    assert script_a.signals == []
    assert script_b.signals == []


def test_multiple_scripts_on_one_address_are_not_ambiguous():
    app = _StubApp()
    SignalTestScript.instances.clear()
    sector_def = SectorDef(
        name="A",
        entities=[
            EntityDef(
                id="switch",
                visual=VisualDef(shape="cube"),
                scripts=[ScriptDef("SignalTestScript"), ScriptDef("SignalTestScript")],
            )
        ],
    )
    sector = SectorInstance(sector_def=sector_def)
    assert sector.activate(app) is True
    app.map_manager.register_sector(sector)

    bucket = app.map_manager.script_runner._script_by_entity[EntityAddress("A", "switch")]
    assert len(bucket) == 2
    assert app.map_manager.signal_entity("switch", "OPEN") == 2
    assert all(script.signals == ["OPEN"] for script in bucket)


def test_attachment_is_idempotent():
    app = _StubApp()
    SignalTestScript.instances.clear()
    sector = SectorInstance(sector_def=_scripted_sector("A", "switch"))
    assert sector.activate(app) is True
    app.map_manager.register_sector(sector)

    runner = app.map_manager.script_runner
    script = _script_for(app, "A", "switch")
    runner.attach_script(script)
    runner.attach_script(script)

    assert runner._scripts.count(script) == 1
    assert runner._script_by_entity[EntityAddress("A", "switch")].count(script) == 1
    assert app.map_manager.signal_entity(EntityAddress("A", "switch"), "OPEN") == 1


def test_deactivate_a_preserves_b_and_legacy_resolves_b():
    app = _StubApp()
    SignalTestScript.instances.clear()
    sector_a, sector_b = _activate_pair(
        app, _scripted_sector("A", "switch"), _scripted_sector("B", "switch")
    )
    script_a = _script_for(app, "A", "switch")
    script_b = _script_for(app, "B", "switch")

    sector_a.deactivate(app)

    runner = app.map_manager.script_runner
    assert EntityAddress("A", "switch") not in runner._script_by_entity
    assert EntityAddress("B", "switch") in runner._script_by_entity
    assert script_a.despawn_count == 1
    assert script_b.is_active is True

    assert app.map_manager.signal_entity(EntityAddress("A", "switch"), "OPEN") == 0
    assert script_a.signals == []
    assert app.map_manager.signal_entity(EntityAddress("B", "switch"), "OPEN") == 1
    assert script_b.signals == ["OPEN"]
    assert app.map_manager.signal_entity("switch", "LEGACY") == 1
    assert script_b.signals == ["OPEN", "LEGACY"]


def test_reactivate_a_creates_fresh_script_under_same_address():
    app = _StubApp()
    SignalTestScript.instances.clear()
    sector_a, sector_b = _activate_pair(
        app, _scripted_sector("A", "switch"), _scripted_sector("B", "switch")
    )
    stale_a = _script_for(app, "A", "switch")
    script_b = _script_for(app, "B", "switch")

    sector_a.deactivate(app)
    assert sector_a.activate(app) is True

    fresh_a = _script_for(app, "A", "switch")
    assert fresh_a is not stale_a
    assert app.map_manager.signal_entity(EntityAddress("A", "switch"), "OPEN") == 1
    assert fresh_a.signals == ["OPEN"]
    assert stale_a.signals == []
    assert app.map_manager.signal_entity(EntityAddress("B", "switch"), "CLOSE") == 1
    assert script_b.signals == ["CLOSE"]
    with pytest.raises(AmbiguousEntityAddressError):
        app.map_manager.signal_entity("switch", "OPEN")


def test_deactivate_b_first_is_order_independent():
    app = _StubApp()
    SignalTestScript.instances.clear()
    sector_a, sector_b = _activate_pair(
        app, _scripted_sector("A", "switch"), _scripted_sector("B", "switch")
    )
    script_a = _script_for(app, "A", "switch")

    sector_b.deactivate(app)

    runner = app.map_manager.script_runner
    assert EntityAddress("B", "switch") not in runner._script_by_entity
    assert EntityAddress("A", "switch") in runner._script_by_entity
    assert app.map_manager.signal_entity(EntityAddress("A", "switch"), "OPEN") == 1
    assert script_a.signals == ["OPEN"]


def test_deactivate_removes_all_entities_of_that_sector_only():
    app = _StubApp()
    SignalTestScript.instances.clear()
    sector_a, sector_b = _activate_pair(
        app,
        _scripted_sector("A", "switch", "lamp"),
        _scripted_sector("B", "switch"),
    )

    sector_a.deactivate(app)

    runner = app.map_manager.script_runner
    assert EntityAddress("A", "switch") not in runner._script_by_entity
    assert EntityAddress("A", "lamp") not in runner._script_by_entity
    assert EntityAddress("B", "switch") in runner._script_by_entity


def test_child_script_inherits_sector_identity():
    app = _StubApp()
    SignalTestScript.instances.clear()
    sector_def = SectorDef(
        name="A",
        entities=[
            EntityDef(
                id="root",
                visual=VisualDef(shape="cube"),
                children=[
                    EntityDef(
                        id="child_switch",
                        visual=VisualDef(shape="cube"),
                        scripts=[ScriptDef("SignalTestScript")],
                    )
                ],
            )
        ],
    )
    sector = SectorInstance(sector_def=sector_def)
    assert sector.activate(app) is True
    app.map_manager.register_sector(sector)

    child = sector.find_entity("child_switch")
    assert child is not None
    assert child.sector_id == "A"
    assert EntityAddress("A", "child_switch") in app.map_manager.script_runner._script_by_entity
    assert app.map_manager.signal_entity(EntityAddress("A", "child_switch"), "OPEN") == 1


# ---------------------------------------------------------------------------
# SLH-1B.4: full multi-Sector lifecycle integration
# ---------------------------------------------------------------------------


def _workshop_sector(name: str) -> SectorDef:
    return SectorDef(
        name=name,
        entities=[
            EntityDef(
                id="signal_switch",
                visual=VisualDef(shape="cube"),
                scripts=[ScriptDef("SignalTestScript")],
            ),
            EntityDef(id="entry_lamp", visual=VisualDef(shape="sphere")),
            EntityDef(id="storage_crate", visual=VisualDef(shape="cube")),
        ],
    )


def test_full_multi_sector_identity_lifecycle():
    app = _StubApp()
    SignalTestScript.instances.clear()
    west = SectorInstance(sector_def=_workshop_sector("workshop_west"))
    east = SectorInstance(sector_def=_workshop_sector("workshop_east"))

    # 1-3: activate both.
    assert west.activate(app) is True
    assert east.activate(app) is True
    app.map_manager.register_sector(west)
    app.map_manager.register_sector(east)
    assert west.is_active and east.is_active

    # 4-5: Sector-local and qualified lookup.
    west_switch = west.find_entity("signal_switch")
    east_switch = east.find_entity("signal_switch")
    assert west_switch is not None and east_switch is not None
    assert west_switch is not east_switch
    assert app.map_manager.find_entity(EntityAddress("workshop_west", "signal_switch")) is west_switch
    assert app.map_manager.find_entity(EntityAddress("workshop_east", "signal_switch")) is east_switch

    # 6: unqualified lookup is ambiguous.
    with pytest.raises(AmbiguousEntityAddressError):
        app.map_manager.find_entity("signal_switch")

    # 7-8: qualified signal isolation.
    west_script = _script_for(app, "workshop_west", "signal_switch")
    east_script = _script_for(app, "workshop_east", "signal_switch")
    assert app.map_manager.signal_entity(EntityAddress("workshop_west", "signal_switch"), "W") == 1
    assert west_script.signals == ["W"]
    assert east_script.signals == []
    assert app.map_manager.signal_entity(EntityAddress("workshop_east", "signal_switch"), "E") == 1
    assert east_script.signals == ["E"]
    assert west_script.signals == ["W"]

    # 9: unqualified signal is ambiguous and side-effect free.
    with pytest.raises(AmbiguousEntityAddressError):
        app.map_manager.signal_entity("signal_switch", "X")
    assert west_script.signals == ["W"]
    assert east_script.signals == ["E"]

    # 10: record stale references.
    stale_west_script = west_script
    stale_west_node = west_switch

    # 11-13: deactivate West.
    west.deactivate(app)
    assert app.map_manager.find_entity(EntityAddress("workshop_west", "signal_switch")) is None
    assert app.map_manager.find_entity(EntityAddress("workshop_east", "signal_switch")) is east_switch
    assert app.map_manager.signal_entity(EntityAddress("workshop_west", "signal_switch"), "W2") == 0
    assert app.map_manager.signal_entity(EntityAddress("workshop_east", "signal_switch"), "E2") == 1
    assert east_script.signals == ["E", "E2"]
    assert app.map_manager.signal_entity("signal_switch", "LEGACY") == 1
    assert east_script.signals == ["E", "E2", "LEGACY"]
    assert stale_west_script.signals == ["W"]
    assert stale_west_script.is_active is False

    # 14-18: reactivate West.
    assert west.activate(app) is True
    fresh_west_switch = app.map_manager.find_entity(EntityAddress("workshop_west", "signal_switch"))
    assert fresh_west_switch is not None
    assert fresh_west_switch is not stale_west_node
    assert app.map_manager.find_entity(EntityAddress("workshop_east", "signal_switch")) is east_switch
    fresh_west_script = _script_for(app, "workshop_west", "signal_switch")
    assert fresh_west_script is not stale_west_script
    assert app.map_manager.signal_entity(EntityAddress("workshop_west", "signal_switch"), "W3") == 1
    assert fresh_west_script.signals == ["W3"]
    assert stale_west_script.signals == ["W"]
    assert app.map_manager.signal_entity(EntityAddress("workshop_east", "signal_switch"), "E3") == 1
    assert east_script.signals == ["E", "E2", "LEGACY", "E3"]

    # 19: ambiguity restored.
    with pytest.raises(AmbiguousEntityAddressError):
        app.map_manager.find_entity("signal_switch")
    with pytest.raises(AmbiguousEntityAddressError):
        app.map_manager.signal_entity("signal_switch", "X")

    # 20-21: inverse teardown.
    east.deactivate(app)
    assert app.map_manager.find_entity(EntityAddress("workshop_east", "signal_switch")) is None
    assert app.map_manager.find_entity(EntityAddress("workshop_west", "signal_switch")) is fresh_west_switch
    assert app.map_manager.signal_entity(EntityAddress("workshop_east", "signal_switch"), "E4") == 0
    assert app.map_manager.signal_entity(EntityAddress("workshop_west", "signal_switch"), "W4") == 1
    assert fresh_west_script.signals == ["W3", "W4"]


def test_failed_activation_after_script_attachment_leaves_no_stale_registration(monkeypatch):
    app = _StubApp()
    SignalTestScript.instances.clear()

    # A healthy Sector that must remain operational.
    healthy = SectorInstance(sector_def=_scripted_sector("healthy", "switch"))
    assert healthy.activate(app) is True
    app.map_manager.register_sector(healthy)
    healthy_script = _script_for(app, "healthy", "switch")

    # A Sector whose first (scripted) entity spawns, then a later entity fails.
    failing = SectorInstance(
        sector_def=SectorDef(
            name="failing",
            entities=[
                EntityDef(
                    id="switch",
                    visual=VisualDef(shape="cube"),
                    scripts=[ScriptDef("SignalTestScript")],
                ),
                EntityDef(
                    id="boom",
                    visual=VisualDef(shape="cube"),
                    collision=CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5)),
                ),
            ],
        )
    )

    original_attach = PhysicsManager.attach_primitive_collider
    calls = {"count": 0}

    def fail_on_second(self, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("failing sector boom")
        return original_attach(self, *args, **kwargs)

    monkeypatch.setattr(PhysicsManager, "attach_primitive_collider", fail_on_second)

    with pytest.raises(RuntimeError, match="failing sector boom"):
        failing.activate(app)

    runner = app.map_manager.script_runner
    assert EntityAddress("failing", "switch") not in runner._script_by_entity
    assert failing.root_nodes == []
    assert failing.state == SectorState.LOADED

    # healthy Sector still works.
    assert EntityAddress("healthy", "switch") in runner._script_by_entity
    assert app.map_manager.signal_entity(EntityAddress("healthy", "switch"), "OK") == 1
    assert healthy_script.signals == ["OK"]
