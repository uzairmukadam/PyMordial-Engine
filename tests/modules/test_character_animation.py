"""Tests for character animation playback, crossfading and blend spaces."""

import math

import numpy as np

from engine.animation import AnimationClip, Bone, BoneChannel, Skeleton
from pymordial_character import (
    AnimationPlayer,
    BlendSpace1D,
    BlendSpace2D,
    CharacterAnimationController,
)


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


def test_controller_directional_locomotion_and_one_shot_turn():
    skeleton = _skeleton()
    clips = {
        "idle": _clip("idle", 0.0),
        "walk_fwd": _clip("walk_fwd", 1.0, loop=True),
        "walk_bwd": _clip("walk_bwd", -1.0, loop=True),
        "walk_left": _clip("walk_left", -2.0, loop=True),
        "walk_right": _clip("walk_right", 2.0, loop=True),
        "turn_left_90": _clip("turn_left_90", 3.0, duration=0.5, loop=False),
        "turn_right_90": _clip("turn_right_90", 4.0, duration=0.5, loop=False),
    }
    controller = CharacterAnimationController(skeleton, clips)
    controller.blend_duration = 0.0
    controller.update(0.25, local_x=0.0, local_y=1.0, tier="walk", move_speed=6.0)
    controller.update(0.25, local_x=0.0, local_y=1.0, tier="walk", move_speed=6.0)
    assert controller.root_motion_delta[0] > 0.0
    assert abs(controller.playback_scale - 1.0) < 1e-3

    controller.update(0.25, local_x=0.0, local_y=-1.0, tier="walk", move_speed=6.0)
    controller.update(0.25, local_x=0.0, local_y=-1.0, tier="walk", move_speed=6.0)
    assert controller.root_motion_delta[0] < 0.0

    controller.update(0.25, local_x=1.0, local_y=0.0, tier="walk", move_speed=6.0)
    controller.update(0.25, local_x=1.0, local_y=0.0, tier="walk", move_speed=6.0)
    assert controller.root_motion_delta[0] > 0.0

    # Slower movement scales playback time down smoothly.
    controller.playback_scale = 1.0
    controller.update(0.5, local_x=0.0, local_y=1.0, tier="walk", move_speed=3.0)
    assert controller.playback_scale < 0.9

    # One-shot turn: completes and returns to idle instead of looping.
    assert controller.start_turn(math.pi * 0.5) is True
    assert controller.turning is True
    step = controller.turn_yaw_step(0.25)
    assert abs(step) > 0.0
    controller.update(0.25, local_x=0.0, local_y=0.0)
    assert controller.turning is True
    controller.update(0.3, local_x=0.0, local_y=0.0)
    assert controller.turning is False
    assert controller.state == "idle"


def test_controller_jump_land_and_roll_states():
    skeleton = _skeleton()
    clips = {
        "idle": _clip("idle", 0.0),
        "jump_start": _clip("jump_start", 1.0, duration=0.2, loop=False),
        "jump_loop": _clip("jump_loop", 1.0, duration=1.0),
        "jump_land": _clip("jump_land", 1.0, duration=0.2, loop=False),
        "roll": _clip("roll", 1.0, duration=0.5, loop=False),
    }
    controller = CharacterAnimationController(skeleton, clips)
    assert controller.start_jump() is True
    assert controller.state == "jump"
    controller.update(0.1)
    assert controller.state == "jump"
    controller.update(0.2)
    assert controller.jump_phase == "loop"
    assert controller.land() is True
    assert controller.state == "land"
    controller.update(0.3)
    assert controller.state == "idle"

    assert controller.start_roll() is True
    assert controller.state == "roll"
    controller.update(0.3)
    assert controller.state == "roll"
    controller.update(0.3)
    assert controller.state == "idle"


def test_controller_crouch_idle_without_movement():
    skeleton = _skeleton()
    clips = {
        "idle": _clip("idle", 0.0),
        "crouch_idle": _clip("crouch_idle", 0.5, loop=False),
        "crouch_fwd": _clip("crouch_fwd", 0.5),
    }
    controller = CharacterAnimationController(skeleton, clips)
    controller.update(0.5, local_x=0.0, local_y=0.0)
    controller.set_crouching(True)
    controller.blend_duration = 0.0
    controller.update(0.5, local_x=0.0, local_y=0.0, tier="crouch")
    assert controller.state == "idle"
    assert controller.crouching is True
    assert controller._last_pose is not None


def test_root_motion_stays_continuous_across_loop_wrap():
    skeleton = _skeleton()
    clip = _clip("walk_fwd", 1.0, duration=1.0, loop=True)
    controller = CharacterAnimationController(
        skeleton, {"walk_fwd": clip, "idle": _clip("idle", 0.0)}
    )
    controller.blend_duration = 0.0
    controller.update(0.9, local_x=0.0, local_y=1.0, tier="walk", move_speed=6.0)
    controller.update(0.2, local_x=0.0, local_y=1.0, tier="walk", move_speed=6.0)
    dx, _dy, dz = controller.root_motion_delta
    # Crossing the loop boundary must not produce a large negative reset.
    assert dx > 0.0


def test_root_motion_delta_is_extracted():
    skeleton = _skeleton()
    clip = _clip("walk_fwd", 2.0, duration=2.0, loop=False)
    controller = CharacterAnimationController(skeleton, {"walk_fwd": clip, "idle": _clip("idle", 0.0)})
    controller.update(0.5, local_x=0.0, local_y=1.0, tier="walk", move_speed=6.0)
    delta = controller.root_motion_delta
    # First update establishes the baseline; subsequent updates yield movement.
    controller.update(0.25, local_x=0.0, local_y=1.0, tier="walk", move_speed=6.0)
    delta = controller.root_motion_delta
    assert abs(delta[0]) + abs(delta[2]) > 0.0


def test_blend_space_2d_direction_interpolation():
    skeleton = _skeleton()
    fwd = _clip("fwd", 2.0)
    right = _clip("right", 4.0)
    space = BlendSpace2D([(0.0, 1.0, fwd), (1.0, 0.0, right)])
    diagonal = space.sample(skeleton, 1.0, 1.0, 0.5)
    assert 1.0 < float(diagonal[0][0][0]) < 2.5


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
