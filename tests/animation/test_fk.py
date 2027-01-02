"""Tests for Core FK animation primitives."""

import numpy as np

from engine.animation import (
    AnimationClip,
    Bone,
    BoneChannel,
    Pose,
    Skeleton,
    compute_global_transforms,
    sample_pose,
)


def _skeleton() -> Skeleton:
    return Skeleton(
        name="test",
        bones=[
            Bone("root", -1),
            Bone("child", 0, rest_translation=(0.0, 1.0, 0.0)),
            Bone("tip", 1, rest_translation=(0.0, 1.0, 0.0)),
        ],
    )


def test_rest_pose_fk():
    skeleton = _skeleton()
    pose = sample_pose(None, skeleton)
    global_m = compute_global_transforms(skeleton, pose)
    assert np.allclose(global_m[0][:3, 3], (0.0, 0.0, 0.0))
    assert np.allclose(global_m[1][:3, 3], (0.0, 1.0, 0.0))
    assert np.allclose(global_m[2][:3, 3], (0.0, 2.0, 0.0))


def test_clip_sampling_and_fk_translation():
    skeleton = _skeleton()
    clip = AnimationClip(
        "move_root",
        duration=1.0,
        channels={
            0: BoneChannel(
                times=np.array([0.0, 1.0]),
                translations=np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
            )
        },
    )
    pose = sample_pose(clip, skeleton, 0.5)
    global_m = compute_global_transforms(skeleton, pose)
    assert np.allclose(global_m[0][:3, 3], (1.0, 0.0, 0.0))
    assert np.allclose(global_m[2][:3, 3], (1.0, 2.0, 0.0))

    # Looping wraps around.
    pose_wrap = sample_pose(clip, skeleton, 1.25)
    global_wrap = compute_global_transforms(skeleton, pose_wrap)
    assert np.allclose(global_wrap[0][:3, 3], (0.5, 0.0, 0.0))


def test_clip_rotation_slerp_and_serialization():
    skeleton = Skeleton("rot", [Bone("root"), Bone("child", 0, rest_translation=(1.0, 0.0, 0.0))])
    half = float(np.sqrt(0.5))
    clip = AnimationClip(
        "spin",
        duration=1.0,
        channels={
            0: BoneChannel(
                times=np.array([0.0, 1.0]),
                rotations=np.array(
                    [[0.0, 0.0, 0.0, 1.0], [0.0, half, 0.0, half]], dtype=np.float32
                ),
            )
        },
    )
    pose = sample_pose(clip, skeleton, 0.5)
    global_m = compute_global_transforms(skeleton, pose)
    child_pos = global_m[1][:3, 3]
    # 45 degrees around Y: (cos45, 0, -sin45)
    assert np.allclose(child_pos, (0.7071, 0.0, -0.7071), atol=1e-3)

    restored = AnimationClip.from_dict(clip.to_dict())
    assert restored.duration == clip.duration
    assert np.allclose(restored.channels[0].rotations, clip.channels[0].rotations)
    skeleton_restored = Skeleton.from_dict(skeleton.to_dict())
    assert [b.name for b in skeleton_restored.bones] == ["root", "child"]


def test_pose_skin_palette_identity_for_rest():
    skeleton = _skeleton()
    pose = Pose(skeleton)
    palette = pose.skin_palette()
    assert palette.shape == (3, 16)
    # With identity inverse bind matrices, rest palette equals global matrices.
    identity = np.eye(4, dtype=np.float32).reshape(16)
    assert np.allclose(palette[0], identity)
