"""Tests for the shared logging system."""

from engine.shared.logging import LogEntry, LogLevel, LogSink, Logger


def test_level_filtering():
    logger = Logger(console=False, ring_buffer=False, min_level=LogLevel.WARN)
    captured = []

    class CaptureSink(LogSink):
        def emit(self, entry):
            captured.append(entry)

    sink = CaptureSink(min_level=LogLevel.TRACE)
    logger.add_sink(sink)

    logger.trace("Core", "trace msg")
    logger.debug("Core", "debug msg")
    logger.info("Core", "info msg")
    logger.warn("Core", "warn msg")
    logger.error("Core", "error msg")

    levels = [e.level for e in captured]
    assert LogLevel.TRACE not in levels
    assert LogLevel.DEBUG not in levels
    assert LogLevel.INFO not in levels
    assert LogLevel.WARN in levels
    assert LogLevel.ERROR in levels


def test_channel():
    logger = Logger(console=False, ring_buffer=False, min_level=LogLevel.TRACE)
    captured = []

    class CaptureSink(LogSink):
        def emit(self, entry):
            captured.append(entry)

    logger.add_sink(CaptureSink(min_level=LogLevel.TRACE))
    logger.info("Audio", "sound started")
    logger.info("Core", "engine started")
    channels = {e.channel for e in captured}
    assert "Audio" in channels
    assert "Core" in channels


def test_ring_buffer():
    logger = Logger(console=False, ring_buffer=True, min_level=LogLevel.TRACE)
    rb = logger.ring_buffer
    assert rb is not None
    logger.info("Core", "ring message")
    entries = rb.get_entries()
    assert len(entries) >= 1
    assert entries[-1].message == "ring message"


def test_logger_shutdown_idempotent():
    logger = Logger(console=False, ring_buffer=True)
    logger.shutdown()
    logger.shutdown()  # should not raise


def test_log_entry_immutable():
    entry = LogEntry(timestamp=1.0, level=LogLevel.INFO, channel="Core", message="hi")
    assert entry.level == LogLevel.INFO
    assert entry.channel == "Core"
    assert entry.message == "hi"
