"""Tests for generic component storage."""

from engine.ecs.entity import Entity
from engine.ecs.world import World


class Position:
    def __init__(self, x, y):
        self.x = x
        self.y = y


def test_add_get_has_remove():
    world = World()
    e = world.create_entity()
    world.add_component(e, Position, Position(1, 2))
    assert world.has_component(e, Position) is True
    p = world.get_component(e, Position)
    assert p.x == 1 and p.y == 2
    assert world.remove_component(e, Position) is True
    assert world.has_component(e, Position) is False


def test_duplicate_add_replaces():
    world = World()
    e = world.create_entity()
    world.add_component(e, Position, Position(1, 2))
    world.add_component(e, Position, Position(3, 4))
    p = world.get_component(e, Position)
    assert p.x == 3 and p.y == 4
    assert world.component_count(Position) == 1


def test_component_cleanup_on_entity_destroy():
    world = World()
    e = world.create_entity()
    world.add_component(e, Position, Position(1, 2))
    world.destroy_entity(e)
    assert world.is_alive(e) is False
    assert world.has_component(e, Position) is False


def test_stale_entity_rejected():
    world = World()
    e = world.create_entity()
    world.add_component(e, Position, Position(1, 2))
    world.destroy_entity(e)
    e2 = world.create_entity()
    # e2 may reuse e's index with a new generation; stale handle e should not match
    assert world.get_component(e, Position) is None


def test_multi_component_query():
    world = World()
    class Velocity:
        def __init__(self, v): self.v = v
    e1 = world.create_entity()
    world.add_component(e1, Position, Position(1, 2))
    world.add_component(e1, Velocity, Velocity(10))
    e2 = world.create_entity()
    world.add_component(e2, Position, Position(3, 4))
    e3 = world.create_entity()
    world.add_component(e3, Velocity, Velocity(20))

    results = list(world.query(Position, Velocity))
    assert (e1,) in results
    assert len(results) == 1

    pos_results = list(world.query(Position))
    assert {r[0] for r in pos_results} == {e1, e2}
