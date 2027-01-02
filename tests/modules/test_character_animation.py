"""Tests for character animation playback, crossfading and blend spaces."""

import numpy as np

from engine.animation import AnimationClip, Bone, BoneChannel, Skeleton
from pymordial_character import AnimationPlayer, BlendSpace1D


def _skeleton():
    return Skeleton("s", [Bone("root")])


def _clip(name, end_x, duration=1.0, events=None, loop=True):
    return AnimationClip(
        name,
        duration=duration,
        loop=loop,
        events=events or [],
        channels={
            0: BoneChannel(
                times=np.array([0.0, duration], dtype=np.float32),
                translations=np.array([[0.0, 0.0, 0.0], [end_x, 0.0, 0.0]], dtype=np.float32),
            )
        },
    )


def test_crossfade_blends_previous_and_current_poses():
    skeleton = _skeleton()
    clip_a = _clip("a", 2.0, loop=False)
    clip_b = _clip("b", 4.0, loop=False)
    player = AnimationPlayer(skeleton, {"a": clip_a, "b": clip_b})
    assert player.play("a") is True
    player.update(0.5)
    assert np.allclose(player.local_pose()[0][0], (1.0, 0.0, 0.0), atol=1e-4)

    # Start crossfade to b over 1 second.
    assert player.play("b", blend=1.0) is True
    # Immediately after switching, previous pose dominates.
    pose0 = player.local_pose()[0][0]
    assert abs(float(pose0[0]) - 1.0) < 1e-3
    player.update(0.5)
    pose_mid = player.local_pose()[0][0]
    # Halfway between faded a-time (1.5) and new b-time (0.5*4=2.0) -> ~1.75
    assert 1.5 < float(pose_mid[0]) < 2.2
    player.update(0.5)
    assert player.previous is None
    pose_end = player.local_pose()[0][0]
    assert float(pose_end[0]) > 2.0


def test_clip_events_and_blend_space():
    skeleton = _skeleton()
    clip_a = _clip("a", 1.0, events=[{"time": 0.5, "name": "footstep"}])
    clip_b = _clip("b", 3.0)
    fired = []
    player = AnimationPlayer(skeleton, {"a": clip_a, "b": clip_b})
    player.on_event("footstep", lambda name, clip: fired.append((name, clip)))
    player.play("a")
    player.update(0.25)
    assert fired == []
    player.update(0.25)
    assert fired == [("footstep", "a")]

    space = BlendSpace1D([(0.0, clip_a), (10.0, clip_b)])
    midpoint = space.sample(skeleton, 5.0, 0.5)
    assert np.allclose(midpoint[0][0], (1.0, 0.0, 0.0), atol=1e-3)
    high = space.sample(skeleton, 10.0, 0.5)
    assert np.allclose(high[0][0], (1.5, 0.0, 0.0), atol=1e-3)
