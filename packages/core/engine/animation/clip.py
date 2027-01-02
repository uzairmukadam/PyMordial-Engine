"""Animation clips: keyframed bone channels and sampling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from .skeleton import Skeleton, quat_normalize, quat_slerp


@dataclass(slots=True)
class BoneChannel:
    """Per-bone translation/rotation/scale tracks (shared key times per channel)."""

    times: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    translations: np.ndarray | None = None  # (N, 3)
    rotations: np.ndarray | None = None  # (N, 4) xyzw
    scales: np.ndarray | None = None  # (N, 3)

    def __post_init__(self) -> None:
        self.times = np.asarray(self.times, dtype=np.float32).reshape(-1)
        if self.translations is not None:
            self.translations = np.asarray(self.translations, dtype=np.float32).reshape(-1, 3)
        if self.rotations is not None:
            self.rotations = np.asarray(self.rotations, dtype=np.float32).reshape(-1, 4)
        if self.scales is not None:
            self.scales = np.asarray(self.scales, dtype=np.float32).reshape(-1, 3)

    def sample(self, t: float):
        n = len(self.times)
        if n == 0:
            return None, None, None
        if n == 1 or t <= float(self.times[0]):
            i0 = i1 = 0
            alpha = 0.0
        elif t >= float(self.times[-1]):
            i0 = i1 = n - 1
            alpha = 0.0
        else:
            i1 = int(np.searchsorted(self.times, t, side="right"))
            i0 = max(0, i1 - 1)
            t0 = float(self.times[i0])
            t1 = float(self.times[i1])
            alpha = 0.0 if t1 <= t0 else (t - t0) / (t1 - t0)
        translation = None
        if self.translations is not None:
            translation = self.translations[i0] * (1.0 - alpha) + self.translations[i1] * alpha
            if i0 == i1:
                translation = self.translations[i0]
        rotation = None
        if self.rotations is not None:
            rotation = np.asarray(
                quat_slerp(self.rotations[i0], self.rotations[i1], alpha),
                dtype=np.float32,
            )
            if i0 == i1:
                rotation = np.asarray(quat_normalize(self.rotations[i0]), dtype=np.float32)
        scale = None
        if self.scales is not None:
            scale = self.scales[i0] * (1.0 - alpha) + self.scales[i1] * alpha
            if i0 == i1:
                scale = self.scales[i0]
        return translation, rotation, scale

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"times": self.times.tolist()}
        if self.translations is not None:
            data["translations"] = self.translations.tolist()
        if self.rotations is not None:
            data["rotations"] = self.rotations.tolist()
        if self.scales is not None:
            data["scales"] = self.scales.tolist()
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "BoneChannel":
        return cls(
            times=np.asarray(data.get("times") or (), dtype=np.float32),
            translations=(
                np.asarray(data["translations"], dtype=np.float32)
                if data.get("translations") is not None
                else None
            ),
            rotations=(
                np.asarray(data["rotations"], dtype=np.float32)
                if data.get("rotations") is not None
                else None
            ),
            scales=(
                np.asarray(data["scales"], dtype=np.float32)
                if data.get("scales") is not None
                else None
            ),
        )


@dataclass(slots=True)
class AnimationClip:
    """A named animation clip with per-bone keyframes."""

    name: str
    duration: float = 0.0
    channels: dict[int, BoneChannel] = field(default_factory=dict)
    loop: bool = True
    events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.channels:
            max_t = 0.0
            for channel in self.channels.values():
                if len(channel.times):
                    max_t = max(max_t, float(channel.times[-1]))
            if self.duration <= 0.0:
                self.duration = max_t

    def wrap_time(self, time: float, loop: bool | None = None) -> float:
        use_loop = self.loop if loop is None else bool(loop)
        if self.duration <= 0.0:
            return 0.0
        if use_loop:
            return float(time) % self.duration
        return max(0.0, min(self.duration, float(time)))

    def sample(self, time: float, *, loop: bool | None = None):
        """Sample local channel values at ``time`` (dict bone_index -> tuple)."""
        t = self.wrap_time(time, loop)
        result = {}
        for bone_index, channel in self.channels.items():
            result[bone_index] = channel.sample(t)
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "duration": self.duration,
            "loop": self.loop,
            "events": list(self.events),
            "channels": {
                str(bone_index): channel.to_dict()
                for bone_index, channel in self.channels.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AnimationClip":
        return cls(
            name=str(data.get("name", "clip")),
            duration=float(data.get("duration", 0.0) or 0.0),
            loop=bool(data.get("loop", True)),
            events=list(data.get("events") or ()),
            channels={
                int(index): BoneChannel.from_dict(entry)
                for index, entry in (data.get("channels") or {}).items()
            },
        )


def sample_pose(clip: AnimationClip | None, skeleton: Skeleton, time: float = 0.0, *, loop: bool | None = None):
    """FK local pose (bone index -> (T, R, S)) with rest-pose fallback."""
    local = {}
    if clip is not None:
        local = clip.sample(time, loop=loop)
    pose = []
    for index, bone in enumerate(skeleton.bones):
        base_t = np.asarray(bone.rest_translation, dtype=np.float32)
        base_r = np.asarray(bone.rest_rotation, dtype=np.float32)
        base_s = np.asarray(bone.rest_scale, dtype=np.float32)
        channel = local.get(index)
        if channel is None:
            pose.append((base_t, base_r, base_s))
            continue
        translation, rotation, scale = channel
        pose.append(
            (
                base_t if translation is None else np.asarray(translation, dtype=np.float32),
                base_r if rotation is None else np.asarray(rotation, dtype=np.float32),
                base_s if scale is None else np.asarray(scale, dtype=np.float32),
            )
        )
    return pose


__all__ = ["BoneChannel", "AnimationClip", "sample_pose"]
