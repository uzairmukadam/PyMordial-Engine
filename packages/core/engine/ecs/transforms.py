"""Transform component: contiguous, data-oriented transform storage.

Coordinate convention (right-handed):
    +X right, +Y up, -Z forward.
Quaternions are [x, y, z, w].

Storage is column-major flat float32 matrices (16 floats per entity) suitable
for batch access and future GPU upload. Scalar per-entity access is also
provided.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from engine.ecs.entity import Entity


@dataclass(slots=True)
class TransformView:
    """Friendly per-entity transform access backed by contiguous storage."""

    position: np.ndarray  # (3,) float32
    rotation: np.ndarray  # (4,) float32 quaternion [x,y,z,w]
    scale: np.ndarray     # (3,) float32

    @property
    def matrix(self) -> np.ndarray:
        return trs_to_mat4(self.position, self.rotation, self.scale)


def quat_identity() -> np.ndarray:
    return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)


def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float32)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    norm = np.where(norm < 1e-8, 1.0, norm)
    return (q / norm).astype(np.float32)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float32,
    )


def quat_to_mat3(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    x, y, z, w = q
    x2, y2, z2 = x + x, y + y, z + z
    xx, xy, xz = x * x2, x * y2, x * z2
    yy, yz, zz = y * y2, y * z2, z * z2
    wx, wy, wz = w * x2, w * y2, w * z2
    return np.array(
        [
            [1.0 - (yy + zz), xy - wz, xz + wy],
            [xy + wz, 1.0 - (xx + zz), yz - wx],
            [xz - wy, yz + wx, 1.0 - (xx + yy)],
        ],
        dtype=np.float32,
    )


def trs_to_mat4(
    translation: np.ndarray,
    rotation_quat: np.ndarray,
    scale: np.ndarray,
) -> np.ndarray:
    """Compose a 4x4 column-major float32 matrix from T, R, S."""
    t = np.asarray(translation, dtype=np.float32)
    r = quat_to_mat3(rotation_quat)
    s = np.asarray(scale, dtype=np.float32)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = r[0, 0] * s[0]
    m[1, 0] = r[1, 0] * s[0]
    m[2, 0] = r[2, 0] * s[0]
    m[0, 1] = r[0, 1] * s[1]
    m[1, 1] = r[1, 1] * s[1]
    m[2, 1] = r[2, 1] * s[1]
    m[0, 2] = r[0, 2] * s[2]
    m[1, 2] = r[1, 2] * s[2]
    m[2, 2] = r[2, 2] * s[2]
    m[0, 3] = t[0]
    m[1, 3] = t[1]
    m[2, 3] = t[2]
    m[3, 3] = 1.0
    return m


class TransformStorage:
    """Contiguous transform storage for all entities with transforms.

    Arrays are indexed by dense slot and use capacity doubling so adding
    entities is O(1) amortized. Provides both friendly per-entity access and
    high-throughput batch views.
    """

    __slots__ = (
        "_index_to_slot",
        "_slots",
        "_capacity",
        "_positions",
        "_rotations",
        "_scales",
        "_matrices",
        "_dirty",
    )

    def __init__(self) -> None:
        self._index_to_slot: dict[int, int] = {}
        self._slots: list[int] = []  # dense slot -> entity index
        self._capacity = 0
        self._alloc(0)

    def _alloc(self, capacity: int) -> None:
        self._capacity = int(capacity)
        self._positions = np.zeros((self._capacity, 3), dtype=np.float32)
        self._rotations = np.zeros((self._capacity, 4), dtype=np.float32)
        if self._capacity:
            self._rotations[:, 3] = 1.0
        self._scales = np.ones((self._capacity, 3), dtype=np.float32)
        self._matrices = np.zeros((self._capacity, 16), dtype=np.float32)
        if self._capacity:
            self._matrices[:, [0, 5, 10, 15]] = 1.0
        self._dirty = np.zeros(self._capacity, dtype=bool)

    def _grow(self) -> None:
        new_cap = max(64, self._capacity * 2)
        n = len(self._slots)
        old = (
            self._positions,
            self._rotations,
            self._scales,
            self._matrices,
            self._dirty,
        )
        self._alloc(new_cap)
        if n:
            self._positions[:n] = old[0][:n]
            self._rotations[:n] = old[1][:n]
            self._scales[:n] = old[2][:n]
            self._matrices[:n] = old[3][:n]
            self._dirty[:n] = old[4][:n]

    def __len__(self) -> int:
        return len(self._slots)

    def _ensure(self, entity: Entity) -> int:
        index = entity.index
        slot = self._index_to_slot.get(index)
        if slot is not None:
            return slot
        n = len(self._slots)
        if n >= self._capacity:
            self._grow()
        slot = n
        self._index_to_slot[index] = slot
        self._slots.append(index)
        self._positions[slot] = 0.0
        self._rotations[slot] = (0.0, 0.0, 0.0, 1.0)
        self._scales[slot] = 1.0
        self._matrices[slot] = 0.0
        self._matrices[slot, [0, 5, 10, 15]] = 1.0
        self._dirty[slot] = True
        return slot

    def add(self, entity: Entity) -> None:
        """Ensure a transform exists for the entity (identity if absent)."""
        self._ensure(entity)

    def has(self, entity: Entity) -> bool:
        return entity.index in self._index_to_slot

    def get(self, entity: Entity) -> Optional[TransformView]:
        """Return a friendly view for a live entity with a transform."""
        slot = self._index_to_slot.get(entity.index)
        if slot is None:
            return None
        return TransformView(
            position=self._positions[slot].copy(),
            rotation=self._rotations[slot].copy(),
            scale=self._scales[slot].copy(),
        )

    def write_matrix(self, entity: Entity, out: np.ndarray) -> bool:
        """Write the entity's local TRS matrix into ``out`` (4x4) without copies.

        Returns False if the entity has no transform.
        """
        slot = self._index_to_slot.get(entity.index)
        if slot is None:
            return False
        pos = self._positions[slot]
        rot = self._rotations[slot]
        scl = self._scales[slot]
        x = float(rot[0])
        y = float(rot[1])
        z = float(rot[2])
        w = float(rot[3])
        n = (x * x + y * y + z * z + w * w) ** 0.5
        if n < 1e-8:
            n = 1.0
        x /= n
        y /= n
        z /= n
        w /= n
        x2 = x + x
        y2 = y + y
        z2 = z + z
        xx = x * x2
        xy = x * y2
        xz = x * z2
        yy = y * y2
        yz = y * z2
        zz = z * z2
        wx = w * x2
        wy = w * y2
        wz = w * z2
        sx = float(scl[0])
        sy = float(scl[1])
        sz = float(scl[2])
        out[0, 0] = (1.0 - (yy + zz)) * sx
        out[0, 1] = (xy - wz) * sy
        out[0, 2] = (xz + wy) * sz
        out[0, 3] = float(pos[0])
        out[1, 0] = (xy + wz) * sx
        out[1, 1] = (1.0 - (xx + zz)) * sy
        out[1, 2] = (yz - wx) * sz
        out[1, 3] = float(pos[1])
        out[2, 0] = (xz - wy) * sx
        out[2, 1] = (yz + wx) * sy
        out[2, 2] = (1.0 - (xx + yy)) * sz
        out[2, 3] = float(pos[2])
        out[3, 0] = 0.0
        out[3, 1] = 0.0
        out[3, 2] = 0.0
        out[3, 3] = 1.0
        return True

    def set_position(self, entity: Entity, position) -> None:
        slot = self._require(entity)
        self._positions[slot] = np.asarray(position, dtype=np.float32)
        self._dirty[slot] = True

    def set_rotation(self, entity: Entity, rotation) -> None:
        slot = self._require(entity)
        self._rotations[slot] = quat_normalize(np.asarray(rotation, dtype=np.float32))
        self._dirty[slot] = True

    def set_scale(self, entity: Entity, scale) -> None:
        slot = self._require(entity)
        self._scales[slot] = np.asarray(scale, dtype=np.float32)
        self._dirty[slot] = True

    def set_trs(self, entity: Entity, position, rotation, scale) -> None:
        slot = self._require(entity)
        self._positions[slot] = np.asarray(position, dtype=np.float32)
        self._rotations[slot] = quat_normalize(np.asarray(rotation, dtype=np.float32))
        self._scales[slot] = np.asarray(scale, dtype=np.float32)
        self._dirty[slot] = True

    def _require(self, entity: Entity) -> int:
        slot = self._index_to_slot.get(entity.index)
        if slot is None:
            slot = self._ensure(entity)
        return slot

    def remove(self, entity: Entity) -> bool:
        slot = self._index_to_slot.pop(entity.index, None)
        if slot is None:
            return False
        last = len(self._slots) - 1
        if slot != last:
            last_index = self._slots[last]
            self._slots[slot] = last_index
            self._index_to_slot[last_index] = slot
            self._positions[slot] = self._positions[last]
            self._rotations[slot] = self._rotations[last]
            self._scales[slot] = self._scales[last]
            self._matrices[slot] = self._matrices[last]
            self._dirty[slot] = self._dirty[last]
        self._slots.pop()
        return True

    def refresh_matrices(self) -> int:
        """Compose matrices for all dirty transforms. Returns count updated."""
        n = len(self._slots)
        if n == 0:
            return 0
        dirty = np.flatnonzero(self._dirty[:n])
        if dirty.size == 0:
            return 0
        rot = self._rotations[dirty].astype(np.float64, copy=False)
        norm = np.sqrt(np.sum(rot * rot, axis=1, keepdims=True))
        norm[norm < 1e-8] = 1.0
        q = rot / norm
        x = q[:, 0]
        y = q[:, 1]
        z = q[:, 2]
        w = q[:, 3]
        x2 = x + x
        y2 = y + y
        z2 = z + z
        xx = x * x2
        xy = x * y2
        xz = x * z2
        yy = y * y2
        yz = y * z2
        zz = z * z2
        wx = w * x2
        wy = w * y2
        wz = w * z2
        r00 = 1.0 - (yy + zz)
        r01 = xy - wz
        r02 = xz + wy
        r10 = xy + wz
        r11 = 1.0 - (xx + zz)
        r12 = yz - wx
        r20 = xz - wy
        r21 = yz + wx
        r22 = 1.0 - (xx + yy)

        pos = self._positions[dirty]
        scl = self._scales[dirty]
        sx = scl[:, 0]
        sy = scl[:, 1]
        sz = scl[:, 2]

        out = np.empty((dirty.size, 16), dtype=np.float32)
        out[:, 0] = r00 * sx
        out[:, 1] = r01 * sy
        out[:, 2] = r02 * sz
        out[:, 3] = pos[:, 0]
        out[:, 4] = r10 * sx
        out[:, 5] = r11 * sy
        out[:, 6] = r12 * sz
        out[:, 7] = pos[:, 1]
        out[:, 8] = r20 * sx
        out[:, 9] = r21 * sy
        out[:, 10] = r22 * sz
        out[:, 11] = pos[:, 2]
        out[:, 12] = 0.0
        out[:, 13] = 0.0
        out[:, 14] = 0.0
        out[:, 15] = 1.0
        self._matrices[dirty] = out
        self._dirty[dirty] = False
        return int(dirty.size)

    # ------------------------------------------------------------------ batch views
    def positions_view(self) -> np.ndarray:
        """Return the contiguous (N, 3) float32 position array (slot order)."""
        return self._positions[: len(self._slots)]

    def rotations_view(self) -> np.ndarray:
        """Return the contiguous (N, 4) float32 quaternion array (slot order)."""
        return self._rotations[: len(self._slots)]

    def scales_view(self) -> np.ndarray:
        """Return the contiguous (N, 3) float32 scale array (slot order)."""
        return self._scales[: len(self._slots)]

    def matrices_view(self) -> np.ndarray:
        """Return the contiguous (N, 16) float32 column-major matrix array.

        Callers should call refresh_matrices() first if transforms may be dirty.
        """
        return self._matrices[: len(self._slots)]

    def slot_of(self, entity: Entity) -> Optional[int]:
        """Return the dense slot for an entity with a transform, or None."""
        return self._index_to_slot.get(entity.index)

    def mark_slots_dirty(self, slots) -> None:
        """Mark dense transform slots dirty after direct array mutation."""
        n = len(self._slots)
        if n == 0:
            return
        indices = np.asarray(slots, dtype=np.intp)
        if indices.size == 0:
            return
        self._dirty[indices[(indices >= 0) & (indices < n)]] = True

    def has_dirty_transforms(self) -> bool:
        return bool(np.any(self._dirty[: len(self._slots)]))

    def active_entity_slots(self) -> list[int]:
        """Return entity indices in dense slot order (read-only view)."""
        return self._slots

    def clear(self) -> None:
        self._index_to_slot.clear()
        self._slots.clear()
        self._alloc(0)


__all__ = [
    "TransformView",
    "quat_identity",
    "quat_normalize",
    "quat_multiply",
    "quat_to_mat3",
    "trs_to_mat4",
    "TransformStorage",
]
