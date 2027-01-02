"""FK pose evaluation and skinning palette generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .skeleton import Skeleton, quat_to_matrix


def local_matrix(translation, rotation, scale) -> np.ndarray:
    """Compose TRS into a 4x4 local matrix."""
    m = np.eye(4, dtype=np.float32)
    rot = quat_to_matrix(rotation)
    s = np.asarray(scale, dtype=np.float32)
    m[:3, :3] = rot * s[None, :]
    m[:3, 3] = np.asarray(translation, dtype=np.float32)
    return m


def compute_global_transforms(skeleton: Skeleton, local_pose) -> list[np.ndarray]:
    """Forward kinematics: resolve local TRS poses to world-space matrices."""
    global_matrices: list[np.ndarray] = []
    for index, bone in enumerate(skeleton.bones):
        translation, rotation, scale = local_pose[index]
        local = local_matrix(translation, rotation, scale)
        if bone.parent >= 0 and bone.parent < len(global_matrices):
            global_matrices.append(global_matrices[bone.parent] @ local)
        else:
            global_matrices.append(local)
    return global_matrices


@dataclass(slots=True)
class Pose:
    """A pose consisting of per-bone local TRS transforms for a skeleton."""

    skeleton: Skeleton
    local_transforms: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.local_transforms:
            self.local_transforms = [
                (
                    np.asarray(bone.rest_translation, dtype=np.float32),
                    np.asarray(bone.rest_rotation, dtype=np.float32),
                    np.asarray(bone.rest_scale, dtype=np.float32),
                )
                for bone in self.skeleton.bones
            ]

    def global_transforms(self) -> list[np.ndarray]:
        return compute_global_transforms(self.skeleton, self.local_transforms)

    def skin_palette(self, palette_size: int | None = None) -> np.ndarray:
        """GPU bone palette: global_pose * inverse_bind_matrix."""
        globals_ = self.global_transforms()
        count = len(self.skeleton.bones) if palette_size is None else int(palette_size)
        palette = np.zeros((count, 16), dtype=np.float32)
        for index in range(min(count, len(globals_))):
            ibm = (
                self.skeleton.inverse_bind_matrices[index]
                if index < len(self.skeleton.inverse_bind_matrices)
                else np.eye(4, dtype=np.float32)
            )
            palette[index] = (globals_[index] @ np.asarray(ibm, dtype=np.float32)).reshape(16)
        return palette


__all__ = ["local_matrix", "compute_global_transforms", "Pose"]
