"""Tests for Transform storage, math, and batch access."""

import numpy as np

from engine.ecs.transforms import (
    quat_multiply,
    quat_normalize,
    quat_to_mat3,
    trs_to_mat4,
    TransformStorage,
)
from engine.ecs.world import World


def test_default_transform():
    world = World()
    e = world.create_entity()
    world.add_transform(e)
    tr = world.get_transform(e)
    assert np.allclose(tr.position, [0, 0, 0])
    assert np.allclose(tr.rotation, [0, 0, 0, 1])
    assert np.allclose(tr.scale, [1, 1, 1])


def test_set_trs_and_matrix():
    world = World()
    e = world.create_entity()
    world.set_trs(e, [1, 2, 3], [0, 0, 0, 1], [2, 2, 2])
    world.refresh_transforms()
    tr = world.get_transform(e)
    assert np.allclose(tr.position, [1, 2, 3])
    assert np.allclose(tr.scale, [2, 2, 2])
    m = tr.matrix
    assert m.shape == (4, 4)
    assert m[3, 3] == 1.0


def test_batch_views_contiguous():
    world = World()
    ents = [world.create_entity() for _ in range(5)]
    for i, e in enumerate(ents):
        world.add_transform(e)
        world.set_position(e, [float(i), 0, 0])
    world.refresh_transforms()
    pos = world.positions_view()
    assert pos.shape == (5, 3)
    assert pos.flags["C_CONTIGUOUS"]
    assert pos.dtype == np.float32
    mats = world.matrices_view()
    assert mats.shape == (5, 16)
    assert mats.dtype == np.float32


def test_entity_destruction_removes_transform():
    world = World()
    e = world.create_entity()
    world.add_transform(e)
    assert world.has_transform(e) is True
    world.destroy_entity(e)
    assert world.has_transform(e) is False


def test_quat_normalize_identity():
    q = quat_normalize(np.array([0, 0, 0, 1], dtype=np.float32))
    assert np.allclose(q, [0, 0, 0, 1])


def test_trs_translation_only():
    m = trs_to_mat4([1, 2, 3], [0, 0, 0, 1], [1, 1, 1])
    assert m[0, 3] == 1.0
    assert m[1, 3] == 2.0
    assert m[2, 3] == 3.0


def test_direct_batch_write_requires_dirty_mark():
    world = World()
    e = world.create_entity()
    world.set_trs(e, [1, 2, 3], [0, 0, 0, 1], [1, 1, 1])
    world.refresh_transforms()
    slot = world.transform_slot(e)
    assert slot is not None
    # Physics-style direct write into the contiguous position buffer.
    world.positions_view()[slot] = (4.0, 5.0, 6.0)
    assert world.refresh_transforms() == 0
    assert np.allclose(world.matrices_view()[slot].reshape(4, 4)[:3, 3], [1, 2, 3])
    world.mark_transform_slots_dirty([slot])
    assert world.refresh_transforms() == 1
    assert np.allclose(world.matrices_view()[slot].reshape(4, 4)[:3, 3], [4, 5, 6])


def test_batch_scalar_equivalence():
    world = World()
    ents = [world.create_entity() for _ in range(3)]
    for i, e in enumerate(ents):
        world.set_trs(e, [float(i), 0, 0], [0, 0, 0, 1], [1, 1, 1])
    world.refresh_transforms()
    mats = world.matrices_view()
    for i, e in enumerate(ents):
        tr = world.get_transform(e)
        assert np.allclose(tr.matrix, mats[i].reshape(4, 4))
