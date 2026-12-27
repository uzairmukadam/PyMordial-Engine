"""Shared engine infrastructure: events, configuration, logging, time, diagnostics."""

from engine.shared.config import CVar, ConfigRegistry
from engine.shared.diagnostics import Counter, Diagnostics, Scope, TimingScope
from engine.shared.events import (
    Event,
    EventBus,
    flush_events,
    get_event_bus,
    publish_event,
    queue_event,
    subscribe_event,
    unsubscribe_event,
)
from engine.shared.logging import (
    LogEntry,
    LogLevel,
    LogSink,
    ConsoleSink,
    RingBufferSink,
    Logger,
)
from engine.shared.time import Stopwatch, Time

__all__ = [
    # config
    "CVar",
    "ConfigRegistry",
    # diagnostics
    "Counter",
    "Diagnostics",
    "Scope",
    "TimingScope",
    # events
    "Event",
    "EventBus",
    "flush_events",
    "get_event_bus",
    "publish_event",
    "queue_event",
    "subscribe_event",
    "unsubscribe_event",
    # logging
    "LogEntry",
    "LogLevel",
    "LogSink",
    "ConsoleSink",
    "RingBufferSink",
    "Logger",
    # time
    "Stopwatch",
    "Time",
]
