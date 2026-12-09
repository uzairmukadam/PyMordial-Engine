"""World Content Lab authored-to-runtime verification tests.

Loads the REAL multi-Sector ``projects/minimal/worlds/world_content_lab.json``
MapDef through the normal mapping lifecycle and verifies the SLH-1B identity
contract plus the retained collision/content demonstrations.

The lab is a two-Sector workshop courtyard:

    workshop_west   (construction / mechanics)
    workshop_east   (raised platform / primitives)

Both Sectors intentionally reuse the same local entity IDs, which is the point
of the map: it exercises qualified addressing, ambiguity handling, and
Sector-local hierarchy identity.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.core.ecs import EntityManager
from engine.physics.rapier_world import PhysicsManager
from engine.world.mapping.entity_identity import (
    AmbiguousEntityAddressError,
    EntityAddress,
)
from engine.world.mapping.map_manager import MapManager
from engine.world.mapping.schema import load_map_file
from engine.world.mapping.sector import SectorInstance

_WORLDS = Path(__file__).resolve().parents[2] / "projects" / "minimal" / "worlds"
_LAB = _WORLDS / "world_content_lab.json"

_WEST = "workshop_west"
_EAST = "workshop_east"

# Intentionally duplicated local IDs across both Sectors.
_DUPLICATE_IDS = ["signal_switch", "entry_lamp", "storage_crate", "district_marker"]

# Retained collision demonstrations (West owns the full station set).
_WEST_SOLID_STATIONS = [
    "station_box",
    "station_sphere",
    "station_capsule",
    "station_convex",
    "station_trimesh_ramp",
    "station_compound_gate",
]


class _StubApp:
    def __init__(self) -> None:
        self.ecs = EntityManager(max_entities=4_000)
        self.physics = PhysicsManager()
        self.map_manager = MapManager(self)


def _load_sectors(app):
    map_def = load_map_file(str(_LAB))
    sectors = {}
    for entry in map_def.sectors:
        assert isinstance(entry, str)
        sector = SectorInstance(file_path=(_WORLDS / entry).resolve())
        sector.activate(app)
        app.map_manager.register_sector(sector)
        sectors[sector.sector_id] = sector
    return map_def, sectors


@pytest.fixture(scope="module")
def lab():
    app = _StubApp()
    map_def, sectors = _load_sectors(app)
    yield app, sectors, map_def
    for sector in sectors.values():
        sector.deactivate(app)


def _entity(sector_def, eid):
    for e in sector_def.entities:
        if e.id == eid:
            return e
    raise AssertionError(f"missing entity {eid}")


# ---------------------------------------------------------------------------
# A. Sector structure
# ---------------------------------------------------------------------------


def test_both_sectors_exist_and_are_active(lab):
    _, sectors, _ = lab
    assert set(sectors) == {_WEST, _EAST}
    assert sectors[_WEST].is_active
    assert sectors[_EAST].is_active
    assert sectors[_WEST].sector_id != sectors[_EAST].sector_id


# ---------------------------------------------------------------------------
# B. Intentional duplicate local IDs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eid", _DUPLICATE_IDS)
def test_duplicate_ids_present_in_both_sectors(lab, eid):
    _, sectors, _ = lab
    for sector_id in (_WEST, _EAST):
        ids = {e.id for e in sectors[sector_id].sector_def.entities}
        assert eid in ids, f"{sector_id} missing {eid}"


# ---------------------------------------------------------------------------
# C. Qualified lookup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eid", _DUPLICATE_IDS)
def test_qualified_lookup_resolves_each_sector(lab, eid):
    app, _, _ = lab
    west = app.map_manager.find_entity(EntityAddress(_WEST, eid))
    east = app.map_manager.find_entity(EntityAddress(_EAST, eid))
    assert west is not None and east is not None
    assert west is not east
    assert west.sector_id == _WEST
    assert east.sector_id == _EAST


# ---------------------------------------------------------------------------
# D. Ambiguous unqualified lookup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("eid", _DUPLICATE_IDS)
def test_unqualified_lookup_is_ambiguous(lab, eid):
    app, _, _ = lab
    with pytest.raises(AmbiguousEntityAddressError) as exc:
        app.map_manager.find_entity(eid)
    assert exc.value.entity_id == eid
    assert exc.value.sector_ids == (_EAST, _WEST)


# ---------------------------------------------------------------------------
# E. Unique landmarks
# ---------------------------------------------------------------------------


def test_unique_landmarks_resolve_unqualified(lab):
    app, _, _ = lab
    west = app.map_manager.find_entity("west_landmark")
    east = app.map_manager.find_entity("east_landmark")
    assert west is not None and west.sector_id == _WEST
    assert east is not None and east.sector_id == _EAST


# ---------------------------------------------------------------------------
# F. Nested identity
# ---------------------------------------------------------------------------


def test_nested_groups_and_repeated_descendants(lab):
    app, sectors, _ = lab
    for sector_id, group_id in ((_WEST, "west_fixture_group"), (_EAST, "east_fixture_group")):
        group = sectors[sector_id].find_entity(group_id)
        assert group is not None
        assert group.sector_id == sector_id
        # Repeated descendant IDs are valid across Sectors.
        indicator = app.map_manager.find_entity(EntityAddress(sector_id, "nested_indicator"))
        support = app.map_manager.find_entity(EntityAddress(sector_id, "nested_support"))
        assert indicator is not None and indicator.sector_id == sector_id
        assert support is not None and support.sector_id == sector_id


# ---------------------------------------------------------------------------
# G. Complete map loads (recursive uniqueness enforced by activation)
# ---------------------------------------------------------------------------


def test_complete_map_loads_without_duplicate_ids(lab):
    _, sectors, _ = lab
    for sector in sectors.values():
        assert sector.is_active
        assert sector.root_nodes


# ---------------------------------------------------------------------------
# H. Lifecycle: deactivate/reactivate one Sector
# ---------------------------------------------------------------------------


def test_deactivate_and_reactivate_one_sector(lab):
    app, sectors, _ = lab
    west = sectors[_WEST]
    east = sectors[_EAST]

    west.deactivate(app)
    assert app.map_manager.find_entity(EntityAddress(_WEST, "signal_switch")) is None
    assert app.map_manager.find_entity(EntityAddress(_EAST, "signal_switch")) is not None
    # Unqualified now resolves East uniquely.
    assert app.map_manager.find_entity("signal_switch") is not None

    assert west.activate(app) is True
    assert app.map_manager.find_entity(EntityAddress(_WEST, "signal_switch")) is not None
    assert app.map_manager.find_entity(EntityAddress(_EAST, "signal_switch")) is not None
    with pytest.raises(AmbiguousEntityAddressError):
        app.map_manager.find_entity("signal_switch")


# ---------------------------------------------------------------------------
# I. Script behavior
# ---------------------------------------------------------------------------


def test_entry_lamp_scripts_register_and_signal_isolated(lab):
    app, _, _ = lab
    runner = app.map_manager.script_runner
    west_addr = EntityAddress(_WEST, "entry_lamp")
    east_addr = EntityAddress(_EAST, "entry_lamp")
    assert west_addr in runner._script_by_entity
    assert east_addr in runner._script_by_entity

    assert app.map_manager.signal_entity(west_addr, "OPEN") == 1
    assert app.map_manager.signal_entity(east_addr, "CLOSE") == 1
    with pytest.raises(AmbiguousEntityAddressError):
        app.map_manager.signal_entity("entry_lamp", "OPEN")


# ---------------------------------------------------------------------------
# J. Retained collision/content demonstrations
# ---------------------------------------------------------------------------


def test_west_collision_stations_have_runtime_bodies(lab):
    _, sectors, _ = lab
    west = sectors[_WEST]
    for eid in _WEST_SOLID_STATIONS:
        node = west.find_entity(eid)
        assert node is not None, f"{eid} not spawned"
        assert node.has_rigid_body is True, f"{eid} has no rigid body"


def test_station_none_has_no_body(lab):
    _, sectors, _ = lab
    node = sectors[_WEST].find_entity("station_none")
    assert node is not None
    assert node.has_rigid_body is False


@pytest.mark.parametrize("eid", _WEST_SOLID_STATIONS)
def test_raycast_hits_west_solid_station(lab, eid):
    app, sectors, _ = lab
    e = _entity(sectors[_WEST].sector_def, eid)
    x, y, z = e.transform.position
    hit = app.physics.raycast((x, y + 10.0, z), (0.0, -1.0, 0.0))
    assert hit is not None, f"raycast missed {eid} at {e.transform.position}"


def test_compound_gate_children_hit(lab):
    app, sectors, _ = lab
    e = _entity(sectors[_WEST].sector_def, "station_compound_gate")
    bx, by, bz = e.transform.position
    for sub in e.collision.compound:
        ox, oy, oz = sub.offset
        hit = app.physics.raycast((bx + ox, by + oy + 10.0, bz + oz), (0.0, -1.0, 0.0))
        assert hit is not None, f"compound child at offset {sub.offset} missed"


def test_low_ceiling_has_body_and_blocks(lab):
    app, sectors, _ = lab
    e = _entity(sectors[_WEST].sector_def, "west_low_ceiling")
    x, y, z = e.transform.position
    node = sectors[_WEST].find_entity("west_low_ceiling")
    assert node is not None
    assert node.has_rigid_body is True
    hit = app.physics.raycast((x, y + 5.0, z), (0.0, -1.0, 0.0))
    assert hit is not None, f"raycast missed ceiling at {e.transform.position}"


def test_east_platform_and_primitives_have_bodies(lab):
    _, sectors, _ = lab
    east = sectors[_EAST]
    for eid in ("east_platform", "east_pyramid", "east_sphere", "east_capsule"):
        node = east.find_entity(eid)
        assert node is not None, f"{eid} not spawned"
        assert node.has_rigid_body is True, f"{eid} has no rigid body"


def test_capability_entities_present_in_west(lab):
    _, sectors, _ = lab
    ids = {e.id for e in sectors[_WEST].sector_def.entities}
    assert {"main_camera", "earth_sky", "player"} <= ids
