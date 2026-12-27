"""Generic component storage for the ECS.

Provides O(1)-expected add/get/remove and efficient iteration using a
sparse-set-like structure keyed by entity index. Components are ordinary Python
objects; no base class is required.
"""

from __future__ import annotations

from typing import Generic, Iterator, Optional, TypeVar

from engine.ecs.entity import Entity

T = TypeVar("T")


class ComponentStorage(Generic[T]):
    """Dense storage for a single component type.

    Maps entity index -> dense slot, with a parallel dense array of values and
    a generation check to reject stale handles.
    """

    __slots__ = ("_component_type", "_index_to_slot", "_slots", "_values", "_generations")

    def __init__(self, component_type: type) -> None:
        self._component_type = component_type
        self._index_to_slot: dict[int, int] = {}
        self._slots: list[int] = []          # dense slot -> entity index
        self._values: list[T] = []           # dense slot -> component value
        self._generations: list[int] = []    # dense slot -> entity generation at add time

    @property
    def component_type(self) -> type:
        return self._component_type

    def __len__(self) -> int:
        return len(self._values)

    def add(self, entity: Entity, value: T) -> None:
        """Add a component to an entity. Replaces if already present."""
        index = entity.index
        if index in self._index_to_slot:
            slot = self._index_to_slot[index]
            self._values[slot] = value
            self._generations[slot] = entity.generation
            return
        slot = len(self._values)
        self._index_to_slot[index] = slot
        self._slots.append(index)
        self._values.append(value)
        self._generations.append(entity.generation)

    def get(self, entity: Entity) -> Optional[T]:
        """Return the component value, or None if absent/stale."""
        slot = self._index_to_slot.get(entity.index)
        if slot is None:
            return None
        if self._generations[slot] != entity.generation:
            return None
        return self._values[slot]

    def has(self, entity: Entity) -> bool:
        return self.get(entity) is not None

    def remove(self, entity: Entity) -> bool:
        """Remove a component. Returns False if absent/stale."""
        slot = self._index_to_slot.get(entity.index)
        if slot is None:
            return False
        if self._generations[slot] != entity.generation:
            return False
        last = len(self._values) - 1
        if slot != last:
            last_index = self._slots[last]
            self._slots[slot] = last_index
            self._values[slot] = self._values[last]
            self._generations[slot] = self._generations[last]
            self._index_to_slot[last_index] = slot
        self._index_to_slot.pop(entity.index, None)
        self._slots.pop()
        self._values.pop()
        self._generations.pop()
        return True

    def clear(self) -> None:
        self._index_to_slot.clear()
        self._slots.clear()
        self._values.clear()
        self._generations.clear()

    def items(self) -> Iterator[tuple[Entity, T]]:
        """Yield (entity, value) pairs for all live components."""
        for slot in range(len(self._values)):
            yield Entity(index=self._slots[slot], generation=self._generations[slot]), self._values[slot]

    def raw_items(self) -> Iterator[tuple[int, int, T]]:
        """Yield (index, generation, value) triples without creating Entity objects."""
        for slot in range(len(self._values)):
            yield self._slots[slot], self._generations[slot], self._values[slot]

    def entities(self) -> list[Entity]:
        return [Entity(index=self._slots[s], generation=self._generations[s]) for s in range(len(self._values))]


__all__ = ["ComponentStorage"]
