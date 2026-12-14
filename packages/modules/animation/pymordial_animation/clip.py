from __future__ import annotations

from dataclasses import dataclass
import bisect
import numpy as np

from .model import BoneTransform


@dataclass(frozen=True, slots=True)
class AnimationEvent:
    time: float
    name: str
    payload: dict[str, object] | None = None


@dataclass(slots=True)
class ClipTrack:
    bone_id: str
    times: list[float]
    translations: list[tuple[float, float, float]]
    rotations: list[tuple[float, float, float, float]]
    scales: list[tuple[float, float, float]]

    def sample(self, time: float) -> BoneTransform:
        if not self.times:
            return BoneTransform()
        index = bisect.bisect_right(self.times, time) - 1
        index = max(0, min(index, len(self.times) - 1))
        if index >= len(self.times) - 1 or abs(self.times[index] - time) < 1e-8:
            return BoneTransform(
                self.translations[index],
                self.rotations[index],
                self.scales[index],
            )
        t0, t1 = self.times[index], self.times[index + 1]
        f = (time - t0) / max(t1 - t0, 1e-8)
        translation = tuple(
            a + (b-a)*f for a, b in zip(self.translations[index], self.translations[index+1])
        )
        scale = tuple(
            a + (b-a)*f for a, b in zip(self.scales[index], self.scales[index+1])
        )
        q0 = np.asarray(self.rotations[index], dtype=np.float32)
        q1 = np.asarray(self.rotations[index + 1], dtype=np.float32)
        if float(np.dot(q0, q1)) < 0:
            q1 = -q1
        dot = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
        angle = float(np.arccos(dot))
        sin_angle = float(np.sin(angle))
        if sin_angle < 1e-6:
            q = q0
        else:
            q = (np.sin((1-f)*angle)/sin_angle)*q0 + (np.sin(f*angle)/sin_angle)*q1
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        return BoneTransform(translation, tuple(float(v) for v in q), scale)


@dataclass(slots=True)
class AnimationClip:
    name: str
    duration: float
    tracks: dict[str, ClipTrack]
    events: tuple[AnimationEvent, ...] = ()
    loop: bool = True

    def sample(self, time: float) -> dict[str, BoneTransform]:
        if self.loop and self.duration > 0:
            time = time % self.duration
        else:
            time = max(0.0, min(time, self.duration))
        return {bone_id: track.sample(time) for bone_id, track in self.tracks.items()}
