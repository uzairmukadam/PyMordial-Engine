"""Generic event system for the engine core.

Provides typed event objects, subscribe/unsubscribe, immediate publish, queued
publish, and a main-thread flush. Listener order is deterministic (priority then
registration order). Listener removal is safe during iteration. Subscriptions
are owned by the subscriber and removed explicitly via ``unsubscribe``.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, TypeVar

T = TypeVar("T", bound="Event")
EventHandler = Callable[[T], None]


@dataclass(slots=True)
class Event:
    """Base class for all engine events."""

    timestamp: float = field(default_factory=__import__("time").time)
    handled: bool = False

    def stop_propagation(self) -> None:
        """Mark the event as handled, halting dispatch to remaining listeners."""
        self.handled = True


class EventBus:
    """Type-safe publish-subscribe bus with immediate and queued delivery."""

    __slots__ = ("_subscribers", "_queue", "_lock", "_insertion_counter", "_snapshots")

    def __init__(self) -> None:
        # event_type -> list of (priority, insertion_index, handler)
        self._subscribers: dict[type[Event], list[tuple[int, int, EventHandler[Any]]]] = {}
        # event_type -> cached immutable handler tuple (invalidated on change)
        self._snapshots: dict[type[Event], tuple[EventHandler[Any], ...]] = {}
        self._queue: deque[Event] = deque()
        self._lock = threading.Lock()
        self._insertion_counter = 0

    def subscribe(
        self,
        event_type: type[T],
        handler: EventHandler[T],
        priority: int = 0,
    ) -> None:
        """Register a listener for ``event_type``.

        Higher priority numbers execute earlier. Ties preserve registration order.
        """
        with self._lock:
            listeners = self._subscribers.setdefault(event_type, [])
            self._insertion_counter += 1
            listeners.append((priority, self._insertion_counter, handler))
            listeners.sort(key=lambda item: (-item[0], item[1]))
            self._snapshots.pop(event_type, None)

    def unsubscribe(self, event_type: type[Event], handler: EventHandler[Any]) -> bool:
        """Remove a previously registered listener. Returns True if removed."""
        with self._lock:
            listeners = self._subscribers.get(event_type)
            if not listeners:
                return False
            initial = len(listeners)
            self._subscribers[event_type] = [item for item in listeners if item[2] is not handler]
            self._snapshots.pop(event_type, None)
            return len(self._subscribers[event_type]) < initial

    def publish(self, event: T) -> None:
        """Immediately dispatch ``event`` synchronously to all registered listeners."""
        event_type = type(event)
        handlers = self._snapshots.get(event_type)
        if handlers is None:
            with self._lock:
                handlers = self._snapshots.get(event_type)
                if handlers is None:
                    handlers = tuple(
                        handler for _, _, handler in self._subscribers.get(event_type, ())
                    )
                    self._snapshots[event_type] = handlers
        for handler in handlers:
            if event.handled:
                break
            try:
                handler(event)  # type: ignore[arg-type]
            except Exception:
                # A listener exception must not abort the remaining listeners.
                pass

    def queue(self, event: Event) -> None:
        """Enqueue ``event`` for deferred dispatch via :meth:`flush`."""
        with self._lock:
            self._queue.append(event)

    def flush(self) -> int:
        """Dispatch all queued events in FIFO order. Returns the count dispatched."""
        with self._lock:
            batch = list(self._queue)
            self._queue.clear()
        for ev in batch:
            self.publish(ev)
        return len(batch)

    def clear(self) -> None:
        """Remove all subscribers and queued events."""
        with self._lock:
            self._subscribers.clear()
            self._snapshots.clear()
            self._queue.clear()


# Module-level default bus used by convenience functions and shared code.
_DEFAULT_BUS = EventBus()


def get_event_bus() -> EventBus:
    """Return the module-level default event bus."""
    return _DEFAULT_BUS


def subscribe_event(event_type: type[T], handler: EventHandler[T], priority: int = 0) -> None:
    _DEFAULT_BUS.subscribe(event_type, handler, priority)


def unsubscribe_event(event_type: type[Event], handler: EventHandler[Any]) -> bool:
    return _DEFAULT_BUS.unsubscribe(event_type, handler)


def publish_event(event: T) -> None:
    _DEFAULT_BUS.publish(event)


def queue_event(event: Event) -> None:
    _DEFAULT_BUS.queue(event)


def flush_events() -> int:
    return _DEFAULT_BUS.flush()


__all__ = [
    "Event",
    "EventBus",
    "get_event_bus",
    "subscribe_event",
    "unsubscribe_event",
    "publish_event",
    "queue_event",
    "flush_events",
]
