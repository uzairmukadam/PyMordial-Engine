"""Tests for entity handles and the sparse/dense allocator."""

from engine.ecs.allocator import EntityAllocator
from engine.ecs.entity import Entity


def test_allocate_and_is_alive():
    alloc = EntityAllocator()
    e = alloc.allocate()
    assert alloc.is_alive(e) is True
    assert alloc.active_count == 1


def test_destroy_and_stale_handle():
    alloc = EntityAllocator()
    e = alloc.allocate()
    assert alloc.free(e) is True
    assert alloc.is_alive(e) is False
    assert alloc.active_count == 0


def test_generation_increment_on_reuse():
    alloc = EntityAllocator()
    e1 = alloc.allocate()
    alloc.free(e1)
    e2 = alloc.allocate()
    # Same index may be reused, but generation differs
    assert e2.index == e1.index
    assert e2.generation == e1.generation + 1
    # Stale handle e1 is not alive
    assert alloc.is_alive(e1) is False


def test_duplicate_destroy_safe():
    alloc = EntityAllocator()
    e = alloc.allocate()
    assert alloc.free(e) is True
    assert alloc.free(e) is False


def test_active_count_and_iteration():
    alloc = EntityAllocator()
    ents = [alloc.allocate() for _ in range(5)]
    assert alloc.active_count == 5
    live = alloc.active_entities()
    assert len(live) == 5
    live_set = { (e.index, e.generation) for e in live }
    for e in ents:
        assert (e.index, e.generation) in live_set


def test_dense_iteration_order():
    alloc = EntityAllocator()
    e1 = alloc.allocate()
    e2 = alloc.allocate()
    alloc.free(e1)
    # e2 remains at slot 0 after swap-and-pop
    live = alloc.active_entities()
    assert live[0].index == e2.index


def test_capacity_growth():
    alloc = EntityAllocator(initial_capacity=4)
    ents = [alloc.allocate() for _ in range(20)]
    assert alloc.active_count == 20
    for e in ents:
        assert alloc.is_alive(e) is True


def test_clear():
    alloc = EntityAllocator()
    ents = [alloc.allocate() for _ in range(5)]
    alloc.clear()
    assert alloc.active_count == 0
    for e in ents:
        assert alloc.is_alive(e) is False


def test_entity_hashable():
    e = Entity(3, 1)
    assert hash(e) == hash(Entity(3, 1))
    assert e == Entity(3, 1)
    assert e != Entity(3, 2)
