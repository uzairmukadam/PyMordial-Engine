"""Character animation playback, crossfading and 1D blend spaces."""

from __future__ import annotations

from dataclasses import dataclass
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


__all__ = ["AnimationPlayer", "BlendSpace1D"]
