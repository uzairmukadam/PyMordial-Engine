import numpy as np

from pymordial_animation import (
    Skeleton, SkeletonBone, BoneTransform, Pose,
    AnimationClip, ClipTrack, AnimationEvent, ClipPlayer,
    BlendPlayer, AnimationStateMachine, AnimationTransition,
)


def test_skeleton_validation_bind_and_global_pose():
    skeleton = Skeleton((
        SkeletonBone("root", name="Root"),
        SkeletonBone("child", "root", name="Child"),
    ))
    pose = Pose(skeleton)
    pose.set_local("child", BoneTransform(translation=(2.0, 0.0, 0.0)))
    global_pose = pose.evaluate()
    assert global_pose["child"].translation == (2.0, 0.0, 0.0)
    pose.reset_to_bind()
    assert pose.local["child"].translation == (0.0, 0.0, 0.0)


def test_clip_sampling_loop_playback_events():
    track = ClipTrack(
        "root", [0.0, 1.0],
        [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
        [(0.0, 0.0, 0.0, 1.0), (0.0, 0.0, 0.0, 1.0)],
        [(1.0, 1.0, 1.0), (1.0, 1.0, 1.0)],
    )
    clip = AnimationClip(
        "walk", 1.0, {"root": track},
        events=(AnimationEvent(0.5, "footstep"),),
        loop=True,
    )
    skeleton = Skeleton((SkeletonBone("root"),))
    player = ClipPlayer(skeleton, clip)
    player.speed = 2.0
    player.play()
    pose = player.update(0.25)
    assert 0.0 <= pose.local["root"].translation[0] <= 1.0
    player.time = 0.0
    player.update(0.6)
    assert any(event.name == "footstep" for event in player.events)


def test_non_loop_completion_speed():
    skeleton = Skeleton((SkeletonBone("root"),))
    track = ClipTrack("root", [0.0, 1.0], [(0.0,)*3, (1.0,)*3],
                      [(0.0, 0.0, 0.0, 1.0)]*2, [(1.0,)*3]*2)
    clip = AnimationClip("once", 1.0, {"root": track}, loop=False)
    player = ClipPlayer(skeleton, clip)
    player.speed = 2.0
    player.play()
    player.update(0.6)
    assert player.completed
    assert player.normalized_time == 1.0


def test_rotation_and_blend():
    skeleton = Skeleton((SkeletonBone("root"),))
    a = BoneTransform(rotation=(0.0, 0.0, 0.0, 1.0))
    b = BoneTransform(rotation=(0.0, 1.0, 0.0, 0.0))
    blender = BlendPlayer(skeleton)
    low = Pose(skeleton, {"root": a})
    high = Pose(skeleton, {"root": b})
    result = blender.blend1d(low, high, 0.5)
    q = np.asarray(result.local["root"].rotation)
    assert np.linalg.norm(q) > 0.99


def test_animation_state_transitions():
    machine = AnimationStateMachine("idle")
    machine.add_state("idle", object())
    machine.add_state("walk", object())
    machine.add_transition("idle", AnimationTransition("walk", condition=lambda p: p["speed"] > 0.5))
    assert machine.update({"speed": 1.0}) == "walk"
