"""W2A2 authored collision schema tests: types, serialization, validation."""

from __future__ import annotations

import pytest

from engine.world.mapping.schema import (
    CollisionDef,
    EntityDef,
    SectorDef,
    SubColliderDef,
    VisualDef,
    load_sector_file,
    save_sector_file,
)

_CUBE = [
    [-0.5, -0.5, -0.5], [0.5, -0.5, -0.5], [0.5, 0.5, -0.5], [-0.5, 0.5, -0.5],
    [-0.5, -0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, 0.5],
]
_FLOOR_V = [[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]]
_FLOOR_I = [[0, 1, 2], [0, 2, 3]]


# ---------------------------------------------------------------------------
# A. Schema round trip
# ---------------------------------------------------------------------------


def test_none_round_trip(tmp_path):
    sector = SectorDef(name="s", entities=[
        EntityDef(id="deco", visual=VisualDef(shape="cube"), collision=CollisionDef(shape="none")),
    ])
    path = tmp_path / "s.json"
    save_sector_file(sector, path)
    loaded = load_sector_file(path)
    assert loaded.entities[0].collision.shape == "none"
    assert loaded.entities[0].collision.enabled is False


def test_convex_round_trip(tmp_path):
    sector = SectorDef(name="s", entities=[
        EntityDef(id="c", collision=CollisionDef(shape="convex", vertices=_CUBE)),
    ])
    path = tmp_path / "s.json"
    save_sector_file(sector, path)
    loaded = load_sector_file(path)
    col = loaded.entities[0].collision
    assert col.shape == "convex"
    assert len(col.vertices) == 8
    assert col.vertices[0] == (-0.5, -0.5, -0.5)


def test_trimesh_round_trip(tmp_path):
    sector = SectorDef(name="s", entities=[
        EntityDef(id="t", collision=CollisionDef(shape="trimesh", vertices=_FLOOR_V, indices=_FLOOR_I)),
    ])
    path = tmp_path / "s.json"
    save_sector_file(sector, path)
    loaded = load_sector_file(path)
    col = loaded.entities[0].collision
    assert col.shape == "trimesh"
    assert len(col.indices) == 2
    assert col.indices[0] == (0, 1, 2)


def test_compound_round_trip_with_local_transforms(tmp_path):
    sector = SectorDef(name="s", entities=[
        EntityDef(id="comp", collision=CollisionDef(shape="compound", compound=[
            SubColliderDef(shape="box", offset=(1.0, 0.0, 0.0), dimensions=(0.5, 0.5, 0.5)),
            SubColliderDef(shape="sphere", offset=(-1.0, 0.0, 0.0), dimensions=(0.5,)),
        ])),
    ])
    path = tmp_path / "s.json"
    save_sector_file(sector, path)
    loaded = load_sector_file(path)
    col = loaded.entities[0].collision
    assert col.shape == "compound"
    assert len(col.compound) == 2
    assert col.compound[0].offset == (1.0, 0.0, 0.0)
    assert col.compound[1].shape == "sphere"


# ---------------------------------------------------------------------------
# B. Validation
# ---------------------------------------------------------------------------


def test_unknown_type_rejected():
    with pytest.raises(ValueError):
        CollisionDef(shape="banana")


def test_unsupported_source_rejected():
    with pytest.raises(ValueError):
        CollisionDef(shape="convex", source="visual", vertices=_CUBE)


def test_malformed_convex_vertices_rejected():
    with pytest.raises(ValueError):
        CollisionDef(shape="convex", vertices=[[0, 0, 0], [1, 0, 0]])  # too few
    with pytest.raises(ValueError):
        CollisionDef(shape="convex", vertices=[[0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])  # bad point
    with pytest.raises(ValueError):
        CollisionDef(shape="convex", vertices=[[0, 0, float("nan")]] * 4)  # non-finite


def test_malformed_trimesh_indices_rejected():
    with pytest.raises(ValueError):
        CollisionDef(shape="trimesh", vertices=_FLOOR_V, indices=[])  # empty
    with pytest.raises(ValueError):
        CollisionDef(shape="trimesh", vertices=_FLOOR_V, indices=[[0, 1]])  # incomplete
    with pytest.raises(ValueError):
        CollisionDef(shape="trimesh", vertices=_FLOOR_V, indices=[[0, 1, 99]])  # out of range


def test_empty_compound_rejected():
    with pytest.raises(ValueError):
        CollisionDef(shape="compound", compound=[])


def test_nested_compound_rejected():
    with pytest.raises(ValueError):
        SubColliderDef(shape="compound")


def test_bad_offset_rejected():
    with pytest.raises((ValueError, TypeError)):
        SubColliderDef(shape="box", offset=(0.0, 0.0))  # wrong length


def test_bad_rotation_rejected():
    with pytest.raises((ValueError, TypeError)):
        SubColliderDef(shape="box", rotation=(0.0, 0.0, 0.0))  # wrong length
