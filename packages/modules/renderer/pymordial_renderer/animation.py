from __future__ import annotations

import numpy as np


def pose_to_skin_palette(pose, palette_size: int = 64) -> np.ndarray:
    """Convert a renderer-neutral Pose to a GPU-ready bone palette."""
    palette = np.zeros((palette_size, 16), dtype=np.float32)
    palette[:, :16] = np.eye(4, dtype=np.float32).reshape(1, 16)
    if pose is None:
        return palette
    global_pose = pose.evaluate()
    bones = pose.skeleton.bones
    for i, bone in enumerate(bones[:palette_size]):
        transform = global_pose[bone.bone_id]
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, 3] = np.asarray(transform.translation, dtype=np.float32)
        palette[i] = matrix.flatten()
    return palette
