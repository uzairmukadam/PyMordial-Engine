"""Sparse/dense entity allocator with generational handles.

Active entities are kept densely packed for iteration; a sparse map translates
stable entity indices to dense slots. Freed slots are recycled with an
incremented generation so stale handles are rejected.

Growth policy: controlled growth. The allocator starts at an initial capacity
and doubles when full, keeping hot storage contiguous and growth infrequent.
"""

from __future__ import annotations

from engine.ecs.entity import Entity


class EntityAllocator:
    """Allocates and recycles entity indices with generational safety."""

    def __init__(self, initial_capacity: int = 4096) -> None:
        if initial_capacity <= 0:
            raise ValueError("initial_capacity must be positive")
        self._capacity = initial_capacity
        # sparse[index] = dense slot or -1
        self._sparse = [-1] * self._capacity
        # dense[slot] = index
        self._dense = [0] * self._capacity
        # generation[index] = current generation
        self._generation = [0] * self._capacity
        # free list of indices
        self._free: list[int] = list(range(initial_capacity - 1, -1, -1))
        self._active_count = 0

    def allocate(self) -> Entity:
        """Allocate a new entity. O(1) amortized."""
        if not self._free:
            self._grow()
        index = self._free.pop()
        slot = self._active_count
        self._dense[slot] = index
        self._sparse[index] = slot
        self._active_count += 1
        return Entity(index=index, generation=self._generation[index])

    def free(self, entity: Entity) -> bool:
        """Free an entity. Returns False if the handle is not alive."""
        index = entity.index
        if not (0 <= index < self._capacity):
            return False
        slot = self._sparse[index]
        if slot < 0 or slot >= self._active_count:
            return False
        if self._dense[slot] != index or self._generation[index] != entity.generation:
            return False

        last_slot = self._active_count - 1
        last_index = self._dense[last_slot]
        if slot != last_slot:
            self._dense[slot] = last_index
            self._sparse[last_index] = slot
        self._dense[last_slot] = 0
        self._sparse[index] = -1
        self._generation[index] += 1
        self._free.append(index)
        self._active_count -= 1
        return True

    def is_alive(self, entity: Entity) -> bool:
        """Return True if the handle refers to a live entity."""
        index = entity.index
        if not (0 <= index < self._capacity):
            return False
        slot = self._sparse[index]
        if slot < 0 or slot >= self._active_count:
            return False
        return self._dense[slot] == index and self._generation[index] == entity.generation

    def get_slot(self, entity: Entity) -> int:
        """Return the dense slot for a live entity, or -1 if not alive."""
        index = entity.index
        if not (0 <= index < self._capacity):
            return -1
        slot = self._sparse[index]
        if slot < 0 or slot >= self._active_count:
            return -1
        if self._dense[slot] != index or self._generation[index] != entity.generation:
            return -1
        return slot

    def generation(self, index: int) -> int:
        """Return the current generation for an entity index."""
        if not (0 <= index < self._capacity):
            return 0
        return self._generation[index]

    @property
    def active_count(self) -> int:
        return self._active_count

    def active_entities(self) -> list[Entity]:
        """Return all live entities (dense iteration order)."""
        return [
            Entity(index=self._dense[i], generation=self._generation[self._dense[i]])
            for i in range(self._active_count)
        ]

    def active_indices(self) -> list[int]:
        """Return live entity indices in dense iteration order."""
        return self._dense[: self._active_count]

    def clear(self) -> None:
        """Free all entities."""
        for i in range(self._active_count):
            index = self._dense[i]
            self._sparse[index] = -1
            self._generation[index] += 1
        self._free = list(range(self._capacity - 1, -1, -1))
        self._dense = [0] * self._capacity
        self._active_count = 0

    def _grow(self) -> None:
        new_capacity = self._capacity * 2
        old_dense = self._dense
        old_generation = self._generation
        count = self._active_count
        active_indices = old_dense[:count]
        active_set = set(active_indices)

        dense = [0] * new_capacity
        sparse = [-1] * new_capacity
        generation = [0] * new_capacity
        for slot, index in enumerate(active_indices):
            dense[slot] = index
            sparse[index] = slot
            generation[index] = old_generation[index]
        self._dense = dense
        self._sparse = sparse
        self._generation = generation
        self._free = [
            index for index in range(new_capacity - 1, -1, -1) if index not in active_set
        ]
        self._capacity = new_capacity


__all__ = ["EntityAllocator"]
