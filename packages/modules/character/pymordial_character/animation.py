"""Character animation playback, crossfading and 1D blend spaces."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Iterable, Optional

import numpy as np

from engine.animation import (
    AnimationClip,
    Skeleton,
    blend_local_poses,
    sample_pose,
)


@dataclass(slots=True)
class _Playback:
    clip: AnimationClip
    time: float = 0.0
    speed: float = 1.0
    loop: bool | None = None
    weight: float = 1.0


class AnimationPlayer:
    """Plays one clip with optional timed crossfade from the previous clip.

    Features: clip registry, looping/clamping, playback speed, crossfade blend
    between clips, and simple clip event dispatch.
    """

    def __init__(
        self,
        skeleton: Skeleton,
        clips: Optional[dict[str, AnimationClip]] = None,
    ) -> None:
        self.skeleton = skeleton
        self.clips: dict[str, AnimationClip] = dict(clips or {})
        self.current: _Playback | None = None
        self.previous: _Playback | None = None
        self.blend_duration = 0.0
        self.blend_elapsed = 0.0
        self._listeners: dict[str, list[Callable[[str, str], None]]] = {}

    # ------------------------------------------------------------------ library
    def add_clip(self, name: str, clip: AnimationClip) -> None:
        self.clips[str(name)] = clip

    def has_clip(self, name: str) -> bool:
        return str(name) in self.clips

    @property
    def current_name(self) -> str | None:
        if self.current is None:
            return None
        for name, clip in self.clips.items():
            if clip is self.current.clip:
                return name
        return None

    @property
    def time(self) -> float:
        return self.current.time if self.current is not None else 0.0

    @property
    def finished(self) -> bool:
        if self.current is None:
            return True
        if self.current.loop if self.current.loop is not None else self.current.clip.loop:
            return False
        return self.current.time >= self.current.clip.duration

    def set_speed(self, speed: float) -> None:
        if self.current is not None:
            self.current.speed = float(speed)

    # ------------------------------------------------------------------ events
    def on_event(self, name: str, callback: Callable[[str, str], None]) -> None:
        self._listeners.setdefault(str(name), []).append(callback)

    def _dispatch(self, name: str, clip_name: str) -> None:
        for callback in list(self._listeners.get(str(name), ())):
            try:
                callback(str(name), clip_name)
            except Exception:
                continue

    # ------------------------------------------------------------------ playback
    def play(
        self,
        name: str,
        *,
        blend: float = 0.0,
        loop: bool | None = None,
        speed: float = 1.0,
        restart: bool = False,
    ) -> bool:
        clip = self.clips.get(str(name))
        if clip is None:
            return False
        if (
            self.current is not None
            and self.current.clip is clip
            and not restart
        ):
            self.current.loop = loop
            self.current.speed = float(speed)
            return True
        if self.current is not None and blend > 0.0:
            self.previous = self.current
            self.previous.weight = 1.0
            self.blend_duration = float(blend)
            self.blend_elapsed = 0.0
        else:
            self.previous = None
            self.blend_duration = 0.0
            self.blend_elapsed = 0.0
        self.current = _Playback(clip=clip, loop=loop, speed=float(speed))
        return True

    def stop(self) -> None:
        self.current = None
        self.previous = None
        self.blend_duration = 0.0
        self.blend_elapsed = 0.0

    @staticmethod
    def _advance(playback: _Playback, dt: float) -> None:
        clip = playback.clip
        use_loop = playback.loop if playback.loop is not None else clip.loop
        playback.time += dt * playback.speed
        if clip.duration > 0.0:
            if use_loop:
                playback.time %= clip.duration
            else:
                if playback.time > clip.duration:
                    playback.time = clip.duration

    def update(self, dt: float) -> None:
        step = max(0.0, float(dt))
        if self.current is not None:
            prev_time = self.current.time
            self._advance(self.current, step)
            if self.current.clip.events:
                for event in self.current.clip.events:
                    if not isinstance(event, dict):
                        continue
                    event_time = float(event.get("time", -1.0))
                    event_name = event.get("name")
                    if event_name is None or event_time < 0.0:
                        continue
                    end = self.current.time
                    if end >= prev_time:
                        crossed = prev_time <= event_time <= end
                    else:
                        crossed = event_time >= prev_time or event_time <= end
                    if crossed:
                        self._dispatch(str(event_name), self.current_name or "")
        if self.previous is not None:
            self._advance(self.previous, step)
            self.blend_elapsed += step
            if self.blend_elapsed >= self.blend_duration:
                self.previous = None

    def local_pose(self) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Sample the current (and fading previous) clip pose."""
        if self.current is None:
            return sample_pose(None, self.skeleton, 0.0)
        current_pose = sample_pose(
            self.current.clip, self.skeleton, self.current.time
        )
        if self.previous is None or self.blend_duration <= 0.0:
            return current_pose
        alpha = min(1.0, self.blend_elapsed / max(self.blend_duration, 1e-6))
        previous_pose = sample_pose(
            self.previous.clip, self.skeleton, self.previous.time
        )
        return blend_local_poses([previous_pose, current_pose], [1.0 - alpha, alpha])

    def skin_palette(self) -> np.ndarray:
        from engine.animation import Pose

        return Pose(self.skeleton, self.local_pose()).skin_palette()


class BlendSpace1D:
    """Blends clips along a single parameter axis (e.g. speed)."""

    def __init__(self, entries: Iterable[tuple[float, AnimationClip]]) -> None:
        self.entries: list[tuple[float, AnimationClip]] = sorted(
            ((float(value), clip) for value, clip in entries),
            key=lambda item: item[0],
        )

    def sample(
        self, skeleton: Skeleton, value: float, time: float
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not self.entries:
            return sample_pose(None, skeleton, 0.0)
        if value <= self.entries[0][0] or len(self.entries) == 1:
            return sample_pose(self.entries[0][1], skeleton, time)
        if value >= self.entries[-1][0]:
            return sample_pose(self.entries[-1][1], skeleton, time)
        for index in range(len(self.entries) - 1):
            lo_value, lo_clip = self.entries[index]
            hi_value, hi_clip = self.entries[index + 1]
            if lo_value <= value <= hi_value:
                span = max(hi_value - lo_value, 1e-6)
                alpha = (value - lo_value) / span
                pose_a = sample_pose(lo_clip, skeleton, time)
                pose_b = sample_pose(hi_clip, skeleton, time)
                return blend_local_poses([pose_a, pose_b], [1.0 - alpha, alpha])
        return sample_pose(self.entries[-1][1], skeleton, time)


_DIRECTION_VECTORS = (
    ("fwd", (0.0, 1.0)),
    ("fwd_right", (1.0, 1.0)),
    ("right", (1.0, 0.0)),
    ("bwd_right", (1.0, -1.0)),
    ("bwd", (0.0, -1.0)),
    ("bwd_left", (-1.0, -1.0)),
    ("left", (-1.0, 0.0)),
    ("fwd_left", (-1.0, 1.0)),
)


class BlendSpace2D:
    """Directional locomotion blend space (angle-interpolated 8-way clips)."""

    def __init__(self, entries: Iterable[tuple[float, float, AnimationClip]]) -> None:
        items: list[tuple[float, AnimationClip]] = []
        for dx, dy, clip in entries:
            angle = math.atan2(float(dx), float(dy)) % math.tau
            items.append((angle, clip))
        items.sort(key=lambda item: item[0])
        self.entries = items
        self.last_mix: list[tuple[AnimationClip, float]] = []

    def sample(
        self, skeleton: Skeleton, x: float, y: float, time: float
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        if not self.entries:
            self.last_mix = []
            return sample_pose(None, skeleton, 0.0)
        if len(self.entries) == 1:
            self.last_mix = [(self.entries[0][1], 1.0)]
            return sample_pose(self.entries[0][1], skeleton, time)
        angle = math.atan2(float(x), float(y)) % math.tau
        count = len(self.entries)
        # Find the surrounding entries in angular order.
        pair = None
        for index in range(count):
            a0, clip0 = self.entries[index]
            a1, clip1 = self.entries[(index + 1) % count]
            span = (a1 - a0) % math.tau
            offset = (angle - a0) % math.tau
            if offset <= span + 1e-6:
                pair = (a0, clip0, span, offset, clip1)
                break
        if pair is None:
            self.last_mix = [(self.entries[0][1], 1.0)]
            return sample_pose(self.entries[0][1], skeleton, time)
        _a0, clip0, span, offset, clip1 = pair
        alpha = 0.0 if span <= 1e-6 else max(0.0, min(1.0, offset / span))
        self.last_mix = [(clip0, 1.0 - alpha), (clip1, alpha)]
        pose0 = sample_pose(clip0, skeleton, time)
        pose1 = sample_pose(clip1, skeleton, time)
        return blend_local_poses([pose0, pose1], [1.0 - alpha, alpha])


class CharacterAnimationController:
    """Idle / directional locomotion / one-shot turn animation states."""

    def __init__(
        self,
        skeleton: Skeleton,
        clips: dict[str, AnimationClip],
    ) -> None:
        self.skeleton = skeleton
        self.clips = dict(clips)
        self.idle_clip = self.clips.get("idle")
        self.spaces: dict[str, BlendSpace2D] = {}
        for tier in ("walk", "jog", "sprint", "crouch"):
            entries: list[tuple[float, float, AnimationClip]] = []
            for direction, (dx, dy) in _DIRECTION_VECTORS:
                clip = self._resolve_clip(tier, direction)
                if clip is not None:
                    entries.append((dx, dy, clip))
            if entries:
                self.spaces[tier] = BlendSpace2D(entries)
        self.jump_start = self.clips.get("jump_start")
        self.jump_loop = self.clips.get("jump_loop")
        self.jump_land = self.clips.get("jump_land")
        self.roll_clip = self.clips.get("roll")
        self.crouching = False
        self.turn_clips = {
            "left_90": self.clips.get("turn_left_90"),
            "right_90": self.clips.get("turn_right_90"),
            "left_180": self.clips.get("turn_left_180"),
            "right_180": self.clips.get("turn_right_180"),
        }
        self.state = "idle"
        self.time = 0.0
        self.tier = "walk"
        self.local_x = 0.0
        self.local_y = 0.0
        self.blend_duration = 0.2
        self._blend_elapsed = 0.0
        self._previous_pose: list | None = None
        self.turn_duration = 0.0
        self.turn_time = 0.0
        self.turn_delta = 0.0
        self._turn_clip: AnimationClip | None = None
        self._last_pose: list | None = None
        self.jump_phase = "start"
        self.jump_time = 0.0
        self.roll_time = 0.0
        self.roll_duration = float(self.roll_clip.duration) if self.roll_clip else 0.0
        # Reference ground speeds for velocity-synced clip time scaling.
        self.tier_speeds: dict[str, float] = {
            "walk": 6.0,
            "jog": 6.0,
            "sprint": 9.6,
            "crouch": 2.7,
        }
        self.playback_scale = 1.0
        self.move_speed = 0.0
        # Root-motion extraction: local-space root displacement per update.
        self.root_bone_index = 0
        for index, bone in enumerate(skeleton.bones):
            if bone.name == "root":
                self.root_bone_index = index
                break
        self.root_motion_delta: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self._last_root_translation = None

    def _resolve_clip(self, tier: str, direction: str) -> AnimationClip | None:
        order = []
        if tier == "crouch":
            order = [f"crouch_{direction}", "crouch_fwd"]
        elif tier == "sprint":
            order = [
                f"sprint_{direction}",
                f"jog_{direction}",
                f"walk_{direction}",
                "sprint_fwd",
            ]
        elif tier == "jog":
            order = [f"jog_{direction}", f"walk_{direction}", "jog_fwd", "walk_fwd"]
        else:
            order = [f"walk_{direction}", "walk_fwd"]
        for name in order:
            clip = self.clips.get(name)
            if clip is not None:
                return clip
        return None

    # ------------------------------------------------------------------ state
    @property
    def turning(self) -> bool:
        return self.state == "turn"

    def _reset_root_motion(self) -> None:
        self._last_root_translation = None
        self.root_motion_delta = (0.0, 0.0, 0.0)

    def _clip_root_total(self, clip: AnimationClip) -> tuple[float, float, float]:
        channel = clip.channels.get(self.root_bone_index)
        if channel is None or channel.translations is None or len(channel.translations) < 2:
            return (0.0, 0.0, 0.0)
        first = channel.translations[0]
        last = channel.translations[-1]
        return tuple(float(last[i] - first[i]) for i in range(3))

    def _update_root_motion(self, pose, correction=(0.0, 0.0, 0.0)) -> None:
        root = pose[self.root_bone_index]
        translation = tuple(float(v) for v in root[0])
        if self._last_root_translation is None:
            self.root_motion_delta = (0.0, 0.0, 0.0)
        else:
            self.root_motion_delta = tuple(
                translation[i] - self._last_root_translation[i] + float(correction[i])
                for i in range(3)
            )
        self._last_root_translation = translation
        # Strip root translation from the visual pose: motion is applied to the
        # entity instead, so the mesh must stay anchored at the character root.
        rest_translation = self.skeleton.bones[self.root_bone_index].rest_translation
        root_rotation = root[1]
        root_scale = root[2]
        pose[self.root_bone_index] = (
            np.asarray(rest_translation, dtype=np.float32),
            root_rotation,
            root_scale,
        )

    def start_turn(self, delta_radians: float) -> bool:
        """Begin a one-shot turn clip matching the remaining yaw delta."""
        if self.state == "turn" or abs(delta_radians) < 0.05:
            return False
        large = abs(delta_radians) > math.pi * 0.5
        side = "left" if delta_radians > 0.0 else "right"
        clip = self.turn_clips.get(f"{side}_{180 if large else 90}")
        if clip is None:
            return False
        self._previous_pose = self._last_pose
        self._blend_elapsed = 0.0
        self._turn_clip = clip
        self.turn_delta = float(delta_radians)
        self.turn_duration = max(float(clip.duration), 0.1)
        self.turn_time = 0.0
        self.state = "turn"
        self._reset_root_motion()
        return True

    def turn_yaw_step(self, dt: float) -> float:
        if self.state != "turn" or self.turn_duration <= 0.0:
            return 0.0
        return self.turn_delta / self.turn_duration * max(0.0, float(dt))

    def start_jump(self) -> bool:
        if self.jump_start is None and self.jump_loop is None:
            return False
        self._previous_pose = self._last_pose
        self._blend_elapsed = 0.0
        self.state = "jump"
        self.jump_phase = "start"
        self.jump_time = 0.0
        self._reset_root_motion()
        return True

    def land(self) -> bool:
        if self.jump_land is None:
            self.state = "idle"
            return False
        self._previous_pose = self._last_pose
        self._blend_elapsed = 0.0
        self.state = "land"
        self.jump_time = 0.0
        self._reset_root_motion()
        return True

    def start_roll(self) -> bool:
        if self.roll_clip is None or self.state == "roll":
            return False
        self._previous_pose = self._last_pose
        self._blend_elapsed = 0.0
        self.state = "roll"
        self.roll_time = 0.0
        self._reset_root_motion()
        return True

    def set_crouching(self, crouching: bool) -> None:
        crouching = bool(crouching)
        if crouching != self.crouching:
            self._previous_pose = self._last_pose
            self._blend_elapsed = 0.0
        self.crouching = crouching

    def update(
        self,
        dt: float,
        *,
        local_x: float = 0.0,
        local_y: float = 0.0,
        tier: str = "walk",
        move_speed: float | None = None,
        allow_locomotion: bool = True,
    ) -> None:
        step = max(0.0, float(dt))
        self.local_x = float(local_x)
        self.local_y = float(local_y)
        self.tier = tier if tier in self.spaces else "walk"
        if self.state in ("jump", "land", "roll"):
            self._update_action_state(step)
            return
        if move_speed is None:
            self.move_speed = math.hypot(self.local_x, self.local_y)
        else:
            self.move_speed = max(0.0, float(move_speed))
        target_scale = 1.0
        if self.state != "turn" and self.move_speed > 0.05:
            reference = max(self.tier_speeds.get(self.tier, 6.0), 1e-3)
            target_scale = max(0.35, min(2.5, self.move_speed / reference))
        blend = min(1.0, step * 12.0) if step > 0.0 else 1.0
        self.playback_scale += (target_scale - self.playback_scale) * blend
        if self.state == "turn":
            self.turn_time += step
            if self.turn_time >= self.turn_duration:
                self.state = "idle"
                self.time = 0.0
                self._turn_clip = None
                self._previous_pose = self._last_pose
                self._blend_elapsed = 0.0
            else:
                self._last_pose = self._sample_current_pose()
                self._update_root_motion(self._last_pose)
                return
        moving = allow_locomotion and math.hypot(local_x, local_y) > 0.05
        new_state = "locomotion" if moving else "idle"
        if new_state != self.state:
            self._previous_pose = self._last_pose
            self._blend_elapsed = 0.0
            self.state = new_state
            self._reset_root_motion()
            if new_state == "idle":
                self.time = 0.0
        old_time = self.time
        self.time += step * self.playback_scale
        if self.state == "locomotion" and self.tier == "walk" and (local_x or local_y):
            self.tier = tier if tier in self.spaces else "walk"
        current = self._sample_current_pose()
        correction = (0.0, 0.0, 0.0)
        if self.state == "locomotion":
            space = self.spaces.get(self.tier)
            if space is not None and space.last_mix:
                cx = cz = 0.0
                for mix_clip, weight in space.last_mix:
                    duration = float(mix_clip.duration)
                    if duration > 0.0 and int(old_time / duration) != int(self.time / duration):
                        total = self._clip_root_total(mix_clip)
                        cx += total[0] * weight
                        cz += total[2] * weight
                correction = (cx, 0.0, cz)
        if self._previous_pose is not None and self.blend_duration > 0.0:
            self._blend_elapsed += step
            alpha = min(1.0, self._blend_elapsed / self.blend_duration)
            current = blend_local_poses(
                [self._previous_pose, current], [1.0 - alpha, alpha]
            )
            if alpha >= 1.0:
                self._previous_pose = None
        self._last_pose = current
        self._update_root_motion(current, correction)

    def _update_action_state(self, step: float) -> None:
        if self.state == "jump":
            self.jump_time += step
            if self.jump_phase == "start" and self.jump_start is not None:
                if self.jump_time >= self.jump_start.duration:
                    self.jump_phase = "loop"
                    self.jump_time = 0.0
        elif self.state == "land":
            self.jump_time += step
            if self.jump_land is not None and self.jump_time >= self.jump_land.duration:
                self.state = "idle"
                self.time = 0.0
                self._previous_pose = self._last_pose
                self._blend_elapsed = 0.0
        elif self.state == "roll":
            self.roll_time += step
            if self.roll_time >= self.roll_duration:
                self.state = "idle"
                self.time = 0.0
                self._previous_pose = self._last_pose
                self._blend_elapsed = 0.0
        self._last_pose = self._sample_current_pose()
        self._update_root_motion(self._last_pose)

    def _sample_current_pose(self):
        if self.state == "jump":
            clip = (
                self.jump_start
                if self.jump_phase == "start" and self.jump_start is not None
                else self.jump_loop
            )
            if clip is not None:
                jump_pose = sample_pose(
                    clip,
                    self.skeleton,
                    self.jump_time,
                    loop=clip is self.jump_loop,
                )
                # Running jump: blend in directional locomotion from the air
                # velocity so a moving jump reads as a leap, not a pogo.
                speed = min(1.0, math.hypot(self.local_x, self.local_y))
                space = self.spaces.get(self.tier)
                if speed > 0.05 and space is not None:
                    loco_pose = space.sample(
                        self.skeleton, self.local_x, self.local_y, self.time
                    )
                    weight = min(0.45, 0.5 * speed)
                    return blend_local_poses(
                        [jump_pose, loco_pose], [1.0 - weight, weight]
                    )
                return jump_pose
        elif self.state == "land" and self.jump_land is not None:
            return sample_pose(
                self.jump_land, self.skeleton, self.jump_time, loop=False
            )
        elif self.state == "roll" and self.roll_clip is not None:
            return sample_pose(
                self.roll_clip, self.skeleton, self.roll_time, loop=False
            )
        if self.state == "turn" and self._turn_clip is not None:
            return sample_pose(
                self._turn_clip, self.skeleton, self.turn_time, loop=False
            )
        if self.state == "locomotion":
            space = self.spaces.get(self.tier)
            if space is not None:
                return space.sample(
                    self.skeleton, self.local_x, self.local_y, self.time
                )
        if self.state == "idle" and self.crouching:
            crouch_idle = self.clips.get("crouch_idle")
            if crouch_idle is not None:
                return sample_pose(crouch_idle, self.skeleton, self.time)
        if self.idle_clip is not None:
            return sample_pose(self.idle_clip, self.skeleton, self.time)
        return sample_pose(None, self.skeleton, 0.0)

    def skin_palette(self) -> np.ndarray:
        from engine.animation import Pose

        pose = self._last_pose if self._last_pose is not None else self._sample_current_pose()
        return Pose(self.skeleton, pose).skin_palette()


__all__ = [
    "AnimationPlayer",
    "BlendSpace1D",
    "BlendSpace2D",
    "CharacterAnimationController",
]
