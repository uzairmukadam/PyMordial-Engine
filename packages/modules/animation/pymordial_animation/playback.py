from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .clip import AnimationClip
from .model import BoneTransform, Pose, Skeleton


class ClipPlayer:
    def __init__(self, skeleton: Skeleton, clip: AnimationClip | None = None) -> None:
        self.skeleton = skeleton
        self.clip = clip
        self.time = 0.0
        self.speed = 1.0
        self.playing = False
        self.completed = False
        self._last_event_cycle = -1
        self.events: list[object] = []

    def play(self, clip: AnimationClip | None = None) -> None:
        if clip is not None:
            self.clip = clip
            self.time = 0.0
            self.completed = False
        self.playing = True

    def pause(self) -> None:
        self.playing = False

    def stop(self, reset: bool = True) -> None:
        self.playing = False
        if reset:
            self.time = 0.0
            self.completed = False

    def update(self, dt: float) -> Pose:
        pose = Pose(self.skeleton)
        if not self.playing or self.clip is None:
            pose.reset_to_bind()
            return pose
        previous = self.time
        raw_time = self.time + max(0.0, dt) * self.speed
        if self.clip.loop and self.clip.duration > 0:
            self.time = raw_time % self.clip.duration
        elif raw_time >= self.clip.duration:
            self.time = self.clip.duration
            self.completed = True
            self.playing = False
        else:
            self.time = raw_time
        local = self.clip.sample(self.time)
        pose = Pose(self.skeleton, local)
        pose.evaluate()
        self.events = self._crossed_events(previous, raw_time)
        return pose

    def _crossed_events(self, previous: float, current: float) -> list[object]:
        if self.clip is None:
            return []
        found = []
        for event in sorted(self.clip.events, key=lambda e: e.time):
            t = max(0.0, min(event.time, self.clip.duration))
            crossed = previous <= t < current
            if self.clip.loop and self.clip.duration > 0 and previous > current:
                crossed = crossed or (previous <= t <= self.clip.duration) or (0.0 <= t < current)
            if crossed:
                found.append(event)
        return found

    @property
    def normalized_time(self) -> float:
        if self.clip is None or self.clip.duration <= 0:
            return 0.0
        return max(0.0, min(1.0, self.time / self.clip.duration))


def lerp_transform(a: BoneTransform, b: BoneTransform, t: float) -> BoneTransform:
    t = max(0.0, min(1.0, t))
    translation = tuple(x + (y-x)*t for x, y in zip(a.translation, b.translation))
    scale = tuple(x + (y-x)*t for x, y in zip(a.scale, b.scale))
    qa = np.asarray(a.rotation, dtype=np.float32)
    qb = np.asarray(b.rotation, dtype=np.float32)
    if float(np.dot(qa, qb)) < 0:
        qb = -qb
    dot = float(np.clip(np.dot(qa, qb), -1.0, 1.0))
    angle = float(np.arccos(dot))
    sin_angle = float(np.sin(angle))
    if sin_angle < 1e-6:
        q = qa
    else:
        q = (np.sin((1-t)*angle)/sin_angle)*qa + (np.sin(t*angle)/sin_angle)*qb
    q = q / max(float(np.linalg.norm(q)), 1e-8)
    return BoneTransform(translation, tuple(float(v) for v in q), scale)


class BlendPlayer:
    def __init__(self, skeleton: Skeleton) -> None:
        self.skeleton = skeleton
        self.from_pose: Pose | None = None
        self.to_pose: Pose | None = None
        self.progress = 0.0
        self.duration = 0.25

    def start(self, from_pose: Pose, to_pose: Pose, duration: float = 0.25) -> None:
        self.from_pose = from_pose
        self.to_pose = to_pose
        self.progress = 0.0
        self.duration = max(0.0001, duration)

    def update(self, dt: float) -> Pose:
        if self.from_pose is None or self.to_pose is None:
            return Pose(self.skeleton)
        self.progress = min(1.0, self.progress + max(0.0, dt)/self.duration)
        local = {}
        for bone in self.skeleton.bones:
            a = self.from_pose.local[bone.bone_id]
            b = self.to_pose.local[bone.bone_id]
            local[bone.bone_id] = lerp_transform(a, b, self.progress)
        pose = Pose(self.skeleton, local)
        pose.evaluate()
        return pose

    def blend1d(self, low: Pose, high: Pose, amount: float) -> Pose:
        local = {
            bone.bone_id: lerp_transform(
                low.local[bone.bone_id],
                high.local[bone.bone_id],
                amount,
            )
            for bone in self.skeleton.bones
        }
        pose = Pose(self.skeleton, local)
        pose.evaluate()
        return pose


@dataclass(slots=True)
class AnimationTransition:
    to_state: str
    duration: float = 0.25
    condition: object | None = None


class AnimationStateMachine:
    def __init__(self, initial: str) -> None:
        self.current = initial
        self.states: dict[str, AnimationClip | BlendPlayer | object] = {}
        self.transitions: dict[str, list[AnimationTransition]] = {}

    def add_state(self, name: str, value: object) -> None:
        self.states[name] = value

    def add_transition(self, from_state: str, transition: AnimationTransition) -> None:
        self.transitions.setdefault(from_state, []).append(transition)

    def update(self, parameters: dict[str, object]) -> str:
        for transition in self.transitions.get(self.current, []):
            condition = transition.condition
            matched = condition(parameters) if callable(condition) else bool(parameters.get(transition.to_state, False))
            if matched:
                self.current = transition.to_state
                break
        return self.current
