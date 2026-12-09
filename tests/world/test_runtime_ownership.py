"""SLH-1C.2/1C.3 runtime ownership tests.

Verify that Module-owned runtime state (the Player) is Map-bounded rather than
Sector-owned: it survives individual Sector activation/deactivation, is created
from the authored descriptor, and is destroyed/recreated on Map replacement.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.core.ecs import EntityManager
from engine.physics.rapier_world import PhysicsManager
from engine.world.mapping.map_manager import MapManager
from engine.world.mapping.schema import (
    EntityDef,
    MapDef,
    SectorDef,
    TransformDef,
    VisualDef,
)
from engine.world.mapping.sector import SectorInstance
from modules.player import Player, PlayerConfig


class _StubApp:
    """Minimal ProjectApp surface for Map-bounded Module lifecycle tests."""

    def __init__(self) -> None:
        self.ecs = EntityManager(max_entities=2_000)
        self.physics = PhysicsManager()
        self.map_manager = MapManager(self)
        self._modules: list = []

    def notify_map_start(self) -> None:
        for m in self._modules:
            hook = getattr(m, "on_map_start", None)
            if callable(hook):
                hook(self)

    def notify_map_end(self) -> None:
        for m in self._modules:
            hook = getattr(m, "on_map_end", None)
            if callable(hook):
                hook(self)


def _player_descriptor(pos=(0.0, 1.0, 0.0)) -> EntityDef:
    return EntityDef(
        id="player",
        transform=TransformDef(position=pos),
        visual=VisualDef(shape="capsule"),
        properties={"capability": "player"},
        runtime=False,
    )


def _sector(name: str, *, with_player: bool = False) -> SectorDef:
    entities = [EntityDef(id="prop", visual=VisualDef(shape="cube"))]
    if with_player:
        entities.insert(0, _player_descriptor())
    return SectorDef(name=name, entities=entities)


def _load_map(app, sectors):
    map_def = MapDef(name="test_map", sectors=sectors, streaming_mode="monolithic")
    app.map_manager.load_map(map_def)
    return map_def


def _attach_player(app) -> Player:
    player = Player(PlayerConfig())
    player.on_attach(app)
    app._modules.append(player)
    return player


def test_player_runtime_is_module_owned_not_sector_node():
    app = _StubApp()
    player = _attach_player(app)
    _load_map(app, [_sector("west", with_player=True), _sector("east")])

    assert player.entity_id is not None
    assert app.ecs.is_alive(player.entity_id)
    # The authored descriptor must not create a Sector-owned runtime node.
    west = app.map_manager.active_sectors["west"]
    assert west.find_entity("player") is None
    # Exactly one runtime player exists.
    assert player.get_position() is not None


def test_player_survives_sector_deactivation_and_reactivation():
    app = _StubApp()
    player = _attach_player(app)
    _load_map(app, [_sector("west", with_player=True), _sector("east")])

    runtime_id = player.entity_id
    assert runtime_id is not None
    west = app.map_manager.active_sectors["west"]
    east = app.map_manager.active_sectors["east"]

    west.deactivate(app)
    # Player runtime is unaffected by Sector unload.
    assert player.entity_id == runtime_id
    assert app.ecs.is_alive(runtime_id)
    assert player.get_position() is not None
    # West ordinary content is gone.
    assert west.find_entity("prop") is None
    # East remains.
    assert east.find_entity("prop") is not None

    west.activate(app)
    # No duplicate player created on reactivation.
    assert player.entity_id == runtime_id
    assert west.find_entity("player") is None
    assert west.find_entity("prop") is not None


def test_player_survives_east_deactivation():
    app = _StubApp()
    player = _attach_player(app)
    _load_map(app, [_sector("west", with_player=True), _sector("east")])
    runtime_id = player.entity_id

    app.map_manager.active_sectors["east"].deactivate(app)
    assert player.entity_id == runtime_id
    assert app.ecs.is_alive(runtime_id)


def test_map_replacement_destroys_and_recreates_player():
    app = _StubApp()
    player = _attach_player(app)
    _load_map(app, [_sector("west", with_player=True)])
    assert player.entity_id is not None

    # Move the runtime player away from its spawn point.
    app.ecs.set_position(player.entity_id, (50.0, 5.0, 50.0))
    assert player.get_position()[0] == pytest.approx(50.0)

    # Replace the Map: the old runtime player is destroyed and a fresh one is
    # created from the new Map's descriptor (spawn position restored).
    _load_map(app, [_sector("west2", with_player=True)])
    assert player.entity_id is not None
    assert app.ecs.is_alive(player.entity_id)
    pos = player.get_position()
    assert pos is not None
    assert pos[0] == pytest.approx(0.0)
    assert pos[1] == pytest.approx(1.0)


def test_map_teardown_clears_player_runtime():
    app = _StubApp()
    player = _attach_player(app)
    _load_map(app, [_sector("west", with_player=True)])
    runtime_id = player.entity_id
    assert runtime_id is not None

    app.map_manager.teardown()
    assert player.entity_id is None
    assert not app.ecs.is_alive(runtime_id)


def test_player_detach_is_idempotent_after_map_teardown():
    app = _StubApp()
    player = _attach_player(app)
    _load_map(app, [_sector("west", with_player=True)])

    app.map_manager.teardown()
    # Detach after Map teardown must not raise or double-destroy.
    player.on_detach(app)
    assert player.entity_id is None


def test_config_only_descriptor_does_not_spawn_runtime_node():
    app = _StubApp()
    _load_map(app, [_sector("west", with_player=True)])
    west = app.map_manager.active_sectors["west"]
    # Only the ordinary prop spawned; the descriptor did not.
    assert west.find_entity("player") is None
    assert west.find_entity("prop") is not None
    assert len(west.root_nodes) == 1


def test_runtime_flag_defaults_true_and_round_trips():
    """EntityDef.runtime defaults True and survives serialization when False."""
    default = EntityDef(id="plain")
    assert default.runtime is True
    assert "runtime" not in default.to_dict()

    config_only = EntityDef(id="cfg", runtime=False)
    data = config_only.to_dict()
    assert data["runtime"] is False
    assert EntityDef.from_dict(data).runtime is False
    # Default round-trip stays True.
    assert EntityDef.from_dict({"id": "x"}).runtime is True


def test_runtime_false_descriptor_not_in_runtime_lookup():
    """A config-only descriptor is authored but never resolves as a runtime node."""
    app = _StubApp()
    _load_map(app, [_sector("west", with_player=True)])
    # Authored data still present.
    west = app.map_manager.active_sectors["west"]
    authored_ids = {e.id for e in west.sector_def.entities}
    assert "player" in authored_ids
    # But not instantiated as runtime content.
    assert app.map_manager.find_entity("player") is None
    assert west.find_entity("player") is None


def test_earthsky_survives_sector_deactivation_without_duplication():
    """EarthSky is Project-owned; Sector lifetime must not recreate or destroy it."""
    from modules.sky import EarthSky, EarthSkyConfig

    app = _StubApp()
    sky = EarthSky(EarthSkyConfig())
    # Simulate the Module-owned environment without a GPU context.
    sentinel_env = object()
    sky._environment = sentinel_env
    sky._attached = True
    app._modules.append(sky)

    _load_map(app, [_sector("west", with_player=True), _sector("east")])
    west = app.map_manager.active_sectors["west"]

    west.deactivate(app)
    assert sky._environment is sentinel_env
    assert sky._attached is True

    west.activate(app)
    assert sky._environment is sentinel_env
    assert sky._attached is True


def test_map_replacement_camera_consumes_new_player():
    """After Map replacement the camera follows the newly created runtime player."""
    from engine.camera.camera import VirtualCamera
    from modules.camera import ThirdPersonCamera, ThirdPersonCameraConfig

    app = _StubApp()
    app.camera_manager = type("CM", (), {"active_camera": VirtualCamera()})()
    app.input_manager = None
    app.input_actions = None

    player = _attach_player(app)
    camera = ThirdPersonCamera(ThirdPersonCameraConfig(distance=5.0, target_height=1.0))
    camera.on_attach(app)
    app._modules.append(camera)

    _load_map(app, [_sector("west", with_player=True)])
    app.ecs.set_position(player.entity_id, (20.0, 1.0, 0.0))
    camera._apply_orbit(app)
    assert app.camera_manager.active_camera.target[0] == pytest.approx(20.0)

    # Replace the Map: new player spawns at the descriptor position.
    _load_map(app, [_sector("west2", with_player=True)])
    assert camera._target_provider is player
    camera._apply_orbit(app)
    assert app.camera_manager.active_camera.target[0] == pytest.approx(0.0)


def test_camera_follows_player_across_sector_deactivation():
    """The gameplay camera tracks the Module-owned player, not a Sector node."""
    from engine.camera.camera import VirtualCamera
    from modules.camera import ThirdPersonCamera, ThirdPersonCameraConfig

    app = _StubApp()
    app.camera_manager = type("CM", (), {"active_camera": VirtualCamera()})()
    app.input_manager = None
    app.input_actions = None

    player = _attach_player(app)
    camera = ThirdPersonCamera(ThirdPersonCameraConfig(distance=5.0, target_height=1.0))
    camera.on_attach(app)
    app._modules.append(camera)

    _load_map(app, [_sector("west", with_player=True), _sector("east")])
    assert camera._target_provider is player

    # Move the runtime player and confirm the camera follows it.
    app.ecs.set_position(player.entity_id, (10.0, 1.0, 0.0))
    camera._apply_orbit(app)
    assert app.camera_manager.active_camera.target[0] == pytest.approx(10.0)

    # Deactivating the Sector that authored the descriptor must not break the
    # camera's binding to the Module-owned player.
    app.map_manager.active_sectors["west"].deactivate(app)
    assert camera._target_provider is player
    camera._apply_orbit(app)
    assert app.camera_manager.active_camera.target[0] == pytest.approx(10.0)
