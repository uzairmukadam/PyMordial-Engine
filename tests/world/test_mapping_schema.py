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
    PhysicsDef,
    PhysicsRole,
    SectorDef,
    SubColliderDef,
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


def test_missing_sector_name_rejected(tmp_path):
    sector = SectorDef(name="", entities=[EntityDef(id="entity")])
    path = tmp_path / "missing-name.json"
    save_sector_file(sector, path)

    with pytest.raises(MappingSchemaError):
        load_sector_file(path)


@pytest.mark.parametrize(
    "entities",
    [
        [
            EntityDef(id="root_a", children=[EntityDef(id="shared")]),
            EntityDef(id="root_b", children=[EntityDef(id="shared")]),
        ],
        [
            EntityDef(id="shared"),
            EntityDef(id="root_b", children=[EntityDef(id="shared")]),
        ],
        [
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
                id="another_root",
                children=[
                    EntityDef(
                        id="branch",
                        children=[EntityDef(id="deep_shared")],
                    )
                ],
            ),
        ],
    ],
)
def test_recursive_sector_entity_id_duplicates_rejected(tmp_path, entities):
    sector = SectorDef(name="recursive", entities=entities)
    path = tmp_path / "recursive.json"
    save_sector_file(sector, path)

    with pytest.raises(MappingSchemaError):
        load_sector_file(path)


# ---------------------------------------------------------------------------
# F. Physics parsing
# ---------------------------------------------------------------------------


def test_physics_block_is_parsed_and_retained():
    entity = EntityDef.from_dict({
        "id": "player",
        "transform": {"position": [0, 1, 0]},
        "physics": {
            "role": "none",
            "mass": 1.0,
            "linear_damping": 0.1,
        },
    })
    assert entity.physics is not None
    assert entity.physics.role.value == "none"
    assert entity.physics.mass == 1.0
    assert entity.physics.linear_damping == 0.1


def test_physics_block_defaults_to_none_when_absent():
    entity = EntityDef.from_dict({
        "id": "plain",
        "transform": {"position": [0, 0, 0]},
    })
    assert entity.physics is None


def test_physics_round_trip_preserves_values(tmp_path):
    entity = EntityDef(
        id="mover",
        transform=TransformDef(position=(0.0, 0.0, 0.0)),
        physics=PhysicsDef(role=PhysicsRole.DYNAMIC, mass=2.0, friction=0.6),
    )
    sector = SectorDef(name="phys_sector", entities=[entity])
    path = tmp_path / "phys.json"
    save_sector_file(sector, path)

    loaded = load_sector_file(path)
    loaded_entity = loaded.entities[0]
    assert loaded_entity.physics is not None
    assert loaded_entity.physics.role == PhysicsRole.DYNAMIC
    assert loaded_entity.physics.mass == 2.0
    assert loaded_entity.physics.friction == 0.6


# ---------------------------------------------------------------------------
# G. Explicit collision shape validation
# ---------------------------------------------------------------------------


def test_visual_only_shapes_rejected_as_explicit_collision():
    for shape in ("ramp", "stairs", "pyramid", "arch", "pipe"):
        with pytest.raises(ValueError, match=f"Unknown collision shape '{shape}'"):
            CollisionDef(shape=shape, dimensions=(0.5, 0.5, 0.5))


def test_explicit_collision_none_suppresses_body():
    entity = EntityDef.from_dict({
        "id": "deco",
        "transform": {"position": [0, 0, 0]},
        "collision": {"shape": "none"},
    })
    assert entity.collision is not None
    assert entity.collision.enabled is False


# ---------------------------------------------------------------------------
# H. Dimensions arity validation
# ---------------------------------------------------------------------------


def test_box_dimensions_arity_valid():
    CollisionDef(shape="box", dimensions=(0.5, 0.5, 0.5))
    CollisionDef(shape="cube", dimensions=(1.0, 2.0, 3.0))


def test_sphere_dimensions_arity_valid():
    CollisionDef(shape="sphere", dimensions=(0.5,))


def test_capsule_dimensions_arity_valid():
    CollisionDef(shape="capsule", dimensions=(0.5, 0.3))


def test_cylinder_dimensions_arity_valid():
    CollisionDef(shape="cylinder", dimensions=(1.0, 0.5))


def test_cone_dimensions_arity_valid():
    CollisionDef(shape="cone", dimensions=(1.0, 0.5))


def test_plane_dimensions_arity_valid():
    CollisionDef(shape="plane", dimensions=(2.0, 2.0, 0.05))


def test_round_box_dimensions_arity_valid():
    CollisionDef(shape="round_box", dimensions=(0.5, 0.5, 0.5))


def test_sphere_dimensions_wrong_arity_rejected():
    with pytest.raises(ValueError, match="Invalid dimensions for collision shape 'sphere'"):
        CollisionDef(shape="sphere", dimensions=(1.0, 1.0, 1.0))


def test_box_dimensions_wrong_arity_rejected():
    with pytest.raises(ValueError, match="Invalid dimensions for collision shape 'box'"):
        CollisionDef(shape="box", dimensions=(1.0,))


def test_capsule_dimensions_wrong_arity_rejected():
    with pytest.raises(ValueError, match="Invalid dimensions for collision shape 'capsule'"):
        CollisionDef(shape="capsule", dimensions=(0.5,))


def test_sub_collider_dimensions_wrong_arity_rejected():
    with pytest.raises(ValueError, match="Invalid dimensions for sub-collider shape 'sphere'"):
        SubColliderDef(shape="sphere", dimensions=(1.0, 1.0))


def test_sub_collider_box_dimensions_valid():
    SubColliderDef(shape="box", dimensions=(0.5, 0.5, 0.5))


def test_convex_trimesh_compound_none_skip_dimensions_arity():
    # These shapes define geometry through other fields, not dimensions arity.
    CollisionDef(shape="convex", vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    CollisionDef(shape="trimesh", vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], indices=[[0, 1, 2]])
    CollisionDef(shape="compound", compound=[SubColliderDef(shape="box", dimensions=(0.5, 0.5, 0.5))])
    CollisionDef(shape="none")
