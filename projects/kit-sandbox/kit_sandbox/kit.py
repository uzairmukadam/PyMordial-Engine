"""Kit definitions for the Phase 1 kit-sandbox sandbox.

Defines the material-role / piece / socket vocabulary used to describe a
verification layout, plus helpers for checking kit invariants.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class MaterialRole(str, Enum):
    """Semantic material role assigned to a kit piece.

    Roles drive renderer separation (opaque / cutout / emissive) and are the
    unit of the "no ambient leak on void_occluder" invariant.
    """

    AIRLOCK_DOOR = "airlock_door"
    PASSAGE_WALL = "passage_wall"
    PASSAGE_FLOOR = "passage_floor"
    EMISSIVE_MARKER = "emissive_marker"
    REFERENCE_ARCH = "reference_arch"
    REFERENCE_COLONNADE = "reference_colonnade"
    REFERENCE_BASIN = "reference_basin"
    VOID_OCCLUDER = "void_occluder"


class Socket:
    """A named attachment point on a kit piece."""

    __slots__ = ("name", "position", "rotation")

    def __init__(self, name: str, position, rotation=(0.0, 0.0, 0.0, 1.0)) -> None:
        self.name = name
        self.position = np.asarray(position, dtype=np.float32)
        self.rotation = np.asarray(rotation, dtype=np.float32)


@dataclass(slots=True)
class KitPiece:
    """A single instanced kit piece."""

    piece_id: str
    role: MaterialRole
    mesh_key: str
    half_size: tuple[float, float, float]
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rotation: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    sockets: dict[str, Socket] = field(default_factory=dict)

    @property
    def position_array(self) -> np.ndarray:
        return np.asarray(self.position, dtype=np.float32)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (min, max) world-axis-aligned bounds for the piece."""
        half = np.asarray(self.half_size, dtype=np.float32)
        return (self.position_array - half, self.position_array + half)

    def has_nonzero_bounds(self) -> bool:
        half = np.asarray(self.half_size, dtype=np.float32)
        return bool(np.all(half > 0.0))


@dataclass(slots=True)
class KitLayout:
    """A collection of placed kit pieces with named spawn points."""

    pieces: dict[str, KitPiece] = field(default_factory=dict)
    spawn_points: dict[str, tuple[float, float, float]] = field(default_factory=dict)

    def add(self, piece: KitPiece) -> None:
        self.pieces[piece.piece_id] = piece

    def get(self, piece_id: str) -> KitPiece | None:
        return self.pieces.get(piece_id)
