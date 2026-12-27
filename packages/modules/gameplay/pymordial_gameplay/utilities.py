from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable


@dataclass(frozen=True, slots=True)
class InteractionContext:
    actor: object
    target: object
    metadata: dict[str, object] | None = None


class Interactable:
    def __init__(
        self,
        name: str,
        *,
        prompt: str = "",
        available: Callable[[InteractionContext], bool] | None = None,
        on_interact: Callable[[InteractionContext], object] | None = None,
    ) -> None:
        self.name = name
        self.prompt = prompt
        self.available = available
        self.on_interact = on_interact
        self.enabled = True

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled

    def can_interact(self, context: InteractionContext) -> bool:
        if not self.enabled:
            return False
        return True if self.available is None else bool(self.available(context))

    def interact(self, context: InteractionContext) -> object:
        if not self.can_interact(context):
            return None
        return self.on_interact(context) if self.on_interact is not None else None


class TriggerKind(str, Enum):
    ENTER = "enter"
    EXIT = "exit"
    STAY = "stay"


@dataclass(slots=True)
class TriggerVolume:
    name: str
    filter: Callable[[object], bool] | None = None
    enabled: bool = True
    occupied: set[int] = None

    def __post_init__(self) -> None:
        if self.occupied is None:
            self.occupied = set()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if not enabled:
            self.occupied.clear()

    def enter(self, entity: object) -> bool:
        if not self.enabled:
            return False
        identity = getattr(entity, "index", id(entity))
        if identity in self.occupied:
            return False
        if self.filter is not None and not self.filter(entity):
            return False
        self.occupied.add(identity)
        return True

    def exit(self, entity: object) -> bool:
        identity = getattr(entity, "index", id(entity))
        if identity not in self.occupied:
            return False
        self.occupied.remove(identity)
        return True

    def stay(self) -> tuple[int, ...]:
        return tuple(sorted(self.occupied))

    def update_sensor_events(self, physics, sensor_handle) -> tuple[TriggerKind, object, object]:
        # This method provides a provider-neutral adapter over Core sensor events.
        events = physics.poll_sensor_events()
        for event in events:
            if event.sensor != sensor_handle:
                continue
            yield TriggerKind.ENTER if event.started else TriggerKind.EXIT, event.other_body, event.other


class Timer:
    def __init__(self, duration: float, *, repeat: bool = False) -> None:
        self.duration = max(0.0, float(duration))
        self.repeat = repeat
        self.elapsed = 0.0
        self.running = False
        self.completed = False

    def start(self) -> None:
        self.elapsed = 0.0
        self.running = True
        self.completed = False

    def stop(self) -> None:
        self.running = False

    def reset(self) -> None:
        self.elapsed = 0.0
        self.completed = False
        self.running = False

    def update(self, dt: float) -> bool:
        if not self.running:
            return False
        self.elapsed += max(0.0, float(dt))
        if self.elapsed + 1e-8 < self.duration:
            return False
        self.completed = True
        if self.repeat and self.duration > 0:
            self.elapsed %= self.duration
        else:
            self.elapsed = self.duration
            self.running = False
        return True

    @property
    def remaining(self) -> float:
        return max(0.0, self.duration - self.elapsed)

    @property
    def progress(self) -> float:
        return 1.0 if self.duration <= 0 else max(0.0, min(1.0, self.elapsed/self.duration))


class Cooldown:
    def __init__(self, duration: float) -> None:
        self.duration = max(0.0, float(duration))
        self.remaining_time = 0.0

    @property
    def ready(self) -> bool:
        return self.remaining_time <= 0.0

    def trigger(self) -> bool:
        if not self.ready:
            return False
        self.remaining_time = self.duration
        return True

    def reset(self) -> None:
        self.remaining_time = 0.0

    def update(self, dt: float) -> None:
        self.remaining_time = max(0.0, self.remaining_time - max(0.0, float(dt)))

    @property
    def progress(self) -> float:
        if self.duration <= 0:
            return 1.0
        return max(0.0, min(1.0, 1.0-self.remaining_time/self.duration))


class SimpleStateMachine:
    def __init__(self, initial: str) -> None:
        self.current = initial
        self.transitions: dict[str, dict[str, str]] = {}
        self.enter_callbacks: dict[str, Callable[[], object] | None] = {}
        self.exit_callbacks: dict[str, Callable[[], object] | None] = {}

    def add_transition(self, from_state: str, event: str, to_state: str) -> None:
        self.transitions.setdefault(from_state, {})[event] = to_state

    def set_enter(self, state: str, callback: Callable[[], object]) -> None:
        self.enter_callbacks[state] = callback

    def set_exit(self, state: str, callback: Callable[[], object]) -> None:
        self.exit_callbacks[state] = callback

    def transition(self, event: str) -> str:
        target = self.transitions.get(self.current, {}).get(event)
        if target is None:
            return self.current
        if target == self.current:
            return self.current
        exit_callback = self.exit_callbacks.get(self.current)
        if exit_callback is not None:
            exit_callback()
        previous = self.current
        self.current = target
        enter_callback = self.enter_callbacks.get(target)
        if enter_callback is not None:
            enter_callback()
        return previous
