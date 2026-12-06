"""W1 mapping schema tests: versioning, migration boundary, and validation.

These exercise the serialized/schema boundary only (no GPU, no runtime ECS).
"""

from __future__ import annotations

import json

import pytest

from engine.world.mapping.schema import (
    CURRENT_MAP_VERSION,
    CollisionDef,
    EntityDef,
    MapDef,
    MappingSchemaError,
    SectorDef,
    TransformDef,
    VisualDef,
    load_map_file,
    load_sector_file,
    save_map_file,
    save_sector_file,
)


def _sample_sector() -> SectorDef:
    return SectorDef(
        name="test_sector",
        entities=[
            EntityDef(
                id="floor",
                transform=TransformDef(position=(0.0, 0.0, 0.0)),
                visual=VisualDef(shape="cube", color=(0.2, 0.4, 0.6), roughness=0.7, metallic=0.1),
                collision=CollisionDef(shape="box", dimensions=(5.0, 0.5, 5.0)),
            ),
            EntityDef(id="crate", transform=TransformDef(position=(1.0, 1.0, 1.0))),
        ],
    )


# ---------------------------------------------------------------------------
# A. Sector serialization
# ---------------------------------------------------------------------------


def test_sector_round_trip_preserves_values_and_version(tmp_path):
    sector = _sample_sector()
    path = tmp_path / "sector.json"
    save_sector_file(sector, path)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == CURRENT_MAP_VERSION

    loaded = load_sector_file(path)
    assert loaded.name == "test_sector"
    assert loaded.schema_version == CURRENT_MAP_VERSION
    assert [e.id for e in loaded.entities] == ["floor", "crate"]
    floor = loaded.entities[0]
    assert floor.visual is not None
    assert floor.visual.color == (0.2, 0.4, 0.6)
    assert floor.collision is not None
    assert floor.collision.dimensions == (5.0, 0.5, 5.0)


# ---------------------------------------------------------------------------
# B. Map serialization
# ---------------------------------------------------------------------------


def test_map_round_trip_preserves_values_and_version(tmp_path):
    map_def = MapDef(
        name="test_map",
        sectors=[_sample_sector()],
        streaming_mode="linear_triggers",
        initial_sector="test_sector",
    )
    path = tmp_path / "map.json"
    save_map_file(map_def, path)

    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["schema_version"] == CURRENT_MAP_VERSION

    loaded = load_map_file(path)
    assert loaded.name == "test_map"
    assert loaded.schema_version == CURRENT_MAP_VERSION
    assert loaded.streaming_mode == "linear_triggers"
    assert loaded.initial_sector == "test_sector"
    assert len(loaded.sectors) == 1
    assert isinstance(loaded.sectors[0], SectorDef)
    assert loaded.sectors[0].name == "test_sector"


# ---------------------------------------------------------------------------
# C. Legacy / unversioned input
# ---------------------------------------------------------------------------


def test_unversioned_sector_is_interpreted_as_current(tmp_path):
    data = _sample_sector().to_dict()
    data.pop("schema_version", None)  # simulate pre-versioning content
    path = tmp_path / "legacy_sector.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    loaded = load_sector_file(path)
    assert loaded.schema_version == CURRENT_MAP_VERSION
    assert loaded.name == "test_sector"


def test_unversioned_map_is_interpreted_as_current(tmp_path):
    data = MapDef(name="legacy_map", sectors=[_sample_sector()]).to_dict()
    data.pop("schema_version", None)
    path = tmp_path / "legacy_map.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    loaded = load_map_file(path)
    assert loaded.schema_version == CURRENT_MAP_VERSION
    assert loaded.name == "legacy_map"


# ---------------------------------------------------------------------------
# D. Unsupported version
# ---------------------------------------------------------------------------


def test_future_sector_version_fails_clearly(tmp_path):
    data = _sample_sector().to_dict()
    data["schema_version"] = CURRENT_MAP_VERSION + 1
    path = tmp_path / "future_sector.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(MappingSchemaError):
        load_sector_file(path)


def test_future_map_version_fails_clearly(tmp_path):
    data = MapDef(name="future_map", sectors=[_sample_sector()]).to_dict()
    data["schema_version"] = CURRENT_MAP_VERSION + 1
    path = tmp_path / "future_map.json"
    path.write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(MappingSchemaError):
        load_map_file(path)


# ---------------------------------------------------------------------------
# E. Validation
# ---------------------------------------------------------------------------


def test_duplicate_entity_ids_rejected(tmp_path):
    sector = SectorDef(
        name="dup_sector",
        entities=[EntityDef(id="dup"), EntityDef(id="dup")],
    )
    path = tmp_path / "dup.json"
    save_sector_file(sector, path)

    with pytest.raises(MappingSchemaError):
        load_sector_file(path)


def test_empty_entity_id_rejected(tmp_path):
    sector = SectorDef(name="empty_id_sector", entities=[EntityDef(id="")])
    path = tmp_path / "empty.json"
    save_sector_file(sector, path)

    with pytest.raises(MappingSchemaError):
        load_sector_file(path)


def test_duplicate_sector_names_rejected(tmp_path):
    map_def = MapDef(
        name="dup_sectors",
        sectors=[SectorDef(name="same"), SectorDef(name="same")],
    )
    path = tmp_path / "dup_sectors.json"
    save_map_file(map_def, path)

    with pytest.raises(MappingSchemaError):
        load_map_file(path)
