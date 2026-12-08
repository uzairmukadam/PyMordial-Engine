"""World Content Lab authored-to-runtime verification tests.

Loads the REAL ``projects/minimal/worlds/world_content_lab.json`` through the
normal mapping lifecycle and verifies that every visible collision station has
the expected authored identity, runtime physics body, and collision geometry.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from engine.core.ecs import EntityManager
from engine.physics.rapier_world import PhysicsManager
from engine.world.mapping.map_manager import MapManager
from engine.world.mapping.schema import load_sector_file
from engine.world.mapping.sector import SectorInstance

_LAB = Path(__file__).resolve().parents[2] / "projects" / "minimal" / "worlds" / "world_content_lab.json"

_SOLID_STATIONS = [
    "station_box",
    "station_sphere",
    "station_capsule",
    "station_convex",
    "station_trimesh_ramp",
    "station_compound_gate",
]


class _StubApp:
    def __init__(self) -> None:
        self.ecs = EntityManager(max_entities=2_000)
        self.physics = PhysicsManager()
        self.map_manager = MapManager(self)


@pytest.fixture(scope="module")
def lab():
    sector_def = load_sector_file(str(_LAB))
    app = _StubApp()
    sector = SectorInstance(sector_def=sector_def)
    sector.activate(app)
    yield app, sector, sector_def
    sector.deactivate(app)


def _entity(sector_def, eid):
    for e in sector_def.entities:
        if e.id == eid:
            return e
    raise AssertionError(f"missing entity {eid}")


def test_all_expected_station_ids_exist(lab):
    _, _, sector_def = lab
    ids = {e.id for e in sector_def.entities}
    for eid in _SOLID_STATIONS + ["station_none", "lab_ground", "player"]:
        assert eid in ids, f"missing station {eid}"


def test_solid_stations_have_runtime_bodies(lab):
    app, sector, _ = lab
    for eid in _SOLID_STATIONS:
        node = sector.find_entity(eid)
        assert node is not None, f"{eid} not spawned"
        assert node.has_rigid_body is True, f"{eid} has no rigid body"


def test_station_none_has_no_body(lab):
    app, sector, _ = lab
    node = sector.find_entity("station_none")
    assert node is not None
    assert node.has_rigid_body is False


@pytest.mark.parametrize("eid", _SOLID_STATIONS)
def test_raycast_hits_solid_station(lab, eid):
    app, _, sector_def = lab
    e = _entity(sector_def, eid)
    x, y, z = e.transform.position
    # Cast straight down from well above the station center.
    hit = app.physics.raycast((x, y + 10.0, z), (0.0, -1.0, 0.0))
    assert hit is not None, f"raycast missed {eid} at {e.transform.position}"


def test_compound_gate_children_hit(lab):
    app, _, sector_def = lab
    e = _entity(sector_def, "station_compound_gate")
    bx, by, bz = e.transform.position
    for sub in e.collision.compound:
        ox, oy, oz = sub.offset
        hit = app.physics.raycast((bx + ox, by + oy + 10.0, bz + oz), (0.0, -1.0, 0.0))
        assert hit is not None, f"compound child at offset {sub.offset} missed"


def test_station_none_raycast_passes_through(lab):
    app, _, sector_def = lab
    e = _entity(sector_def, "station_none")
    x, y, z = e.transform.position
    hit = app.physics.raycast((x, y + 10.0, z), (0.0, -1.0, 0.0))
    # No body at the none station; the ray may hit the ground far below or nothing,
    # but it must NOT hit the station itself.
    if hit is not None:
        assert hit[0] != "station_none"


def test_lab_ceiling_has_body_and_blocks(lab):
    app, sector, sector_def = lab
    e = _entity(sector_def, "lab_ceiling")
    x, y, z = e.transform.position
    node = sector.find_entity("lab_ceiling")
    assert node is not None
    assert node.has_rigid_body is True
    # Raycast downward from above the ceiling should hit it.
    hit = app.physics.raycast((x, y + 5.0, z), (0.0, -1.0, 0.0))
    assert hit is not None, f"raycast missed ceiling at {e.transform.position}"


@pytest.mark.parametrize("eid", ["station_box", "station_sphere", "station_capsule"])
def test_player_kcc_blocked_by_lab_station(lab, eid):
    """The player KCC must not penetrate a solid lab station.

    Rounded shapes (sphere/capsule) may cause the player to slide around them,
    so we assert the player never enters the station's collision volume rather
    than asserting a fixed stop position.
    """
    app, _, sector_def = lab
    e = _entity(sector_def, eid)
    sx, sy, sz = e.transform.position
    start_x = sx - 3.0
    app.physics.create_character_controller(
        9001, half_height=0.6, radius=0.35, position=(start_x, 0.95, sz)
    )
    min_dist = float("inf")
    for _ in range(120):
        app.physics.move_character(9001, 0.1, 0.0, 0.0, 1.0 / 60.0)
        px, _py, pz, *_ = app.physics.get_transform(9001)
        d = ((px - sx) ** 2 + (pz - sz) ** 2) ** 0.5
        min_dist = min(min_dist, d)
    # Player capsule radius 0.35; station horizontal half-extent >= 0.5.
    # The player center must stay outside the station's horizontal footprint.
    assert min_dist > 0.5, f"player penetrated {eid} (min_dist={min_dist:.2f})"


def test_floor_resting_stations_align_with_ground(lab):
    """Stations authored to rest on the floor must have their visual bottom at y=0."""
    _, _, sector_def = lab
    # box: center 0.5, half-extent 0.5 -> bottom 0.0
    box = _entity(sector_def, "station_box")
    assert box.transform.position[1] - 0.5 == pytest.approx(0.0, abs=1e-6)
    # sphere: center 0.5, radius 0.5 -> bottom 0.0
    sph = _entity(sector_def, "station_sphere")
    assert sph.transform.position[1] - 0.5 == pytest.approx(0.0, abs=1e-6)
    # capsule: center 0.9, half-height 0.5 + radius 0.4 -> bottom 0.0
    cap = _entity(sector_def, "station_capsule")
    assert cap.transform.position[1] - 0.9 == pytest.approx(0.0, abs=1e-6)
    # convex pyramid: center 0.75, half-height 0.75 -> bottom 0.0
    cvx = _entity(sector_def, "station_convex")
    assert cvx.transform.position[1] - 0.75 == pytest.approx(0.0, abs=1e-6)
    # trimesh ramp: center 0.75, half-height 0.75 -> bottom 0.0
    ramp = _entity(sector_def, "station_trimesh_ramp")
    assert ramp.transform.position[1] - 0.75 == pytest.approx(0.0, abs=1e-6)
    # compound gate: center 1.5, half-height 1.5 -> bottom 0.0
    gate = _entity(sector_def, "station_compound_gate")
    assert gate.transform.position[1] - 1.5 == pytest.approx(0.0, abs=1e-6)
    # none: center 0.5, radius 0.5 -> bottom 0.0 (rests on ground, separate lane)
    none = _entity(sector_def, "station_none")
    assert none.transform.position[1] - 0.5 == pytest.approx(0.0, abs=1e-6)
