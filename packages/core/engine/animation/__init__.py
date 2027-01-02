"""Core FK animation primitives: skeleton, clips, pose evaluation and glTF import."""

from .clip import AnimationClip, BoneChannel, sample_pose
from .gltf_importer import (
    GltfAnimationData,
    GltfCharacter,
    load_animation_library,
    load_animation_packs,
    load_gltf_animations,
    load_gltf_character,
    parse_gltf_animation,
    retarget_clips_to_skeleton,
)
from .pose import Pose, blend_local_poses, compute_global_transforms, local_matrix
from .skeleton import (
    Bone,
    Skeleton,
    matrix_to_quat,
    quat_normalize,
    quat_slerp,
    quat_to_matrix,
)

__all__ = [
    "Bone",
    "Skeleton",
    "BoneChannel",
    "AnimationClip",
    "sample_pose",
    "Pose",
    "blend_local_poses",
    "compute_global_transforms",
    "local_matrix",
    "quat_normalize",
    "quat_slerp",
    "quat_to_matrix",
    "matrix_to_quat",
    "GltfAnimationData",
    "GltfCharacter",
    "load_gltf_animations",
    "load_gltf_character",
    "load_animation_library",
    "load_animation_packs",
    "retarget_clips_to_skeleton",
    "parse_gltf_animation",
]
