"""Lightweight structured logger for the engine core.

Provides severity levels, named channels, a console sink, an optional in-memory
ring buffer, and a configurable minimum level. Intentionally dependency-free so
importing ``engine`` never starts threads or opens files.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import IntEnum


class LogLevel(IntEnum):
    """Severity levels for engine logging."""

    TRACE = 0
    DEBUG = 1
    INFO = 2
    WARN = 3
    ERROR = 4
    FATAL = 5


@dataclass(frozen=True, slots=True)
class LogEntry:
    """A single immutable log record."""

    timestamp: float
    level: LogLevel
    channel: str
    message: str


class LogSink:
    """Base class for log output destinations."""

    def __init__(self, min_level: LogLevel = LogLevel.DEBUG) -> None:
        self.min_level = min_level

    def emit(self, entry: LogEntry) -> None:
        """Emit a single log entry."""
        raise NotImplementedError

    def flush(self) -> None:
        """Flush buffered records, if any."""
        return None

    def close(self) -> None:
        """Close the sink and release resources."""
        return None


class ConsoleSink(LogSink):
    """Writes formatted log records to stdout/stderr."""

    LEVEL_COLORS = {
        LogLevel.TRACE: "\033[90m",
        LogLevel.DEBUG: "\033[36m",
        LogLevel.INFO: "\033[32m",
        LogLevel.WARN: "\033[33m",
        LogLevel.ERROR: "\033[31m",
        LogLevel.FATAL: "\033[41;97m",
    }
    RESET = "\033[0m"

    __slots__ = ("min_level", "use_colors", "_lock")

    def __init__(self, min_level: LogLevel = LogLevel.DEBUG, use_colors: bool = True) -> None:
        super().__init__(min_level)
        self.use_colors = use_colors and sys.stdout.isatty()
        self._lock = threading.Lock()

    def emit(self, entry: LogEntry) -> None:
        if entry.level < self.min_level:
            return
        lvl_name = entry.level.name.ljust(5)
        if self.use_colors:
            color = self.LEVEL_COLORS.get(entry.level, self.RESET)
            text = f"{color}[{lvl_name}]{self.RESET} [{entry.channel}] {entry.message}"
        else:
            text = f"[{lvl_name}] [{entry.channel}] {entry.message}"
        stream = sys.stderr if entry.level >= LogLevel.ERROR else sys.stdout
        with self._lock:
            print(text, file=stream)

    def flush(self) -> None:
        sys.stdout.flush()
        sys.stderr.flush()


class RingBufferSink(LogSink):
    """Fixed-capacity in-memory ring buffer for diagnostics/debug consoles."""

    __slots__ = ("capacity", "_buffer", "_lock")

    def __init__(self, capacity: int = 1000, min_level: LogLevel = LogLevel.TRACE) -> None:
        super().__init__(min_level)
        self.capacity = capacity
        self._buffer: deque[LogEntry] = deque(maxlen=capacity)
        self._lock = threading.Lock()

    def emit(self, entry: LogEntry) -> None:
        if entry.level < self.min_level:
            return
        with self._lock:
            self._buffer.append(entry)

    def get_entries(
        self,
        min_level: LogLevel | None = None,
        channel: str | None = None,
        count: int | None = None,
    ) -> list[LogEntry]:
        with self._lock:
            entries = list(self._buffer)
        if min_level is not None:
            entries = [e for e in entries if e.level >= min_level]
        if channel is not None:
            entries = [e for e in entries if e.channel.lower() == channel.lower()]
        if count is not None and count > 0:
            entries = entries[-count:]
        return entries

    def clear(self) -> None:
        with self._lock:
            self._buffer.clear()


class Logger:
    """Coordinates sinks with a configurable minimum level."""

    __slots__ = ("_sinks", "_min_level", "_ring_buffer", "_lock")

    def __init__(
        self,
        console: bool = True,
        ring_buffer: bool = True,
        min_level: LogLevel = LogLevel.DEBUG,
    ) -> None:
        self._sinks: list[LogSink] = []
        self._min_level = min_level
        self._ring_buffer: RingBufferSink | None = None
        self._lock = threading.Lock()
        if console:
            self._sinks.append(ConsoleSink(min_level=min_level))
        if ring_buffer:
            self._ring_buffer = RingBufferSink(capacity=1000, min_level=LogLevel.TRACE)
            self._sinks.append(self._ring_buffer)

    @property
    def min_level(self) -> LogLevel:
        return self._min_level

    @min_level.setter
    def min_level(self, value: LogLevel) -> None:
        self._min_level = value

    @property
    def ring_buffer(self) -> RingBufferSink | None:
        return self._ring_buffer

    def add_sink(self, sink: LogSink) -> None:
        with self._lock:
            if sink not in self._sinks:
                self._sinks.append(sink)

    def remove_sink(self, sink: LogSink) -> None:
        with self._lock:
            if sink in self._sinks:
                self._sinks.remove(sink)
                sink.close()

    def log(self, level: LogLevel, channel: str, message: str) -> None:
        if level < self._min_level:
            return
        entry = LogEntry(timestamp=time.time(), level=level, channel=channel, message=str(message))
        with self._lock:
            sinks = list(self._sinks)
        for sink in sinks:
            sink.emit(entry)

    def trace(self, channel: str, message: str) -> None:
        self.log(LogLevel.TRACE, channel, message)

    def debug(self, channel: str, message: str) -> None:
        self.log(LogLevel.DEBUG, channel, message)

    def info(self, channel: str, message: str) -> None:
        self.log(LogLevel.INFO, channel, message)

    def warn(self, channel: str, message: str) -> None:
        self.log(LogLevel.WARN, channel, message)

    def error(self, channel: str, message: str) -> None:
        self.log(LogLevel.ERROR, channel, message)

    def fatal(self, channel: str, message: str) -> None:
        self.log(LogLevel.FATAL, channel, message)

    def flush(self) -> None:
        with self._lock:
            sinks = list(self._sinks)
        for sink in sinks:
            sink.flush()

    def shutdown(self) -> None:
        with self._lock:
            sinks = list(self._sinks)
            self._sinks.clear()
            self._ring_buffer = None
        for sink in sinks:
            sink.flush()
            sink.close()


__all__ = [
    "LogLevel",
    "LogEntry",
    "LogSink",
    "ConsoleSink",
    "RingBufferSink",
    "Logger",
]
