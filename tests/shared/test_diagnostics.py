"""Tests for the shared diagnostics system."""

from engine.shared.diagnostics import Diagnostics


def test_timing_scope_records():
    diag = Diagnostics(enabled=True)
    with diag.scope("test.scope"):
        pass
    snap = diag.snapshot()
    assert "test.scope" in snap["scopes"]
    assert snap["scopes"]["test.scope"]["call_count"] >= 1


def test_timing_scope_accumulates():
    diag = Diagnostics(enabled=True)
    for _ in range(5):
        with diag.scope("test.scope"):
            pass
    snap = diag.snapshot()
    assert snap["scopes"]["test.scope"]["call_count"] == 5


def test_counter():
    diag = Diagnostics(enabled=True)
    diag.increment("test.counter")
    diag.increment("test.counter", 3)
    assert diag.get_counter("test.counter") == 4


def test_set_and_get_counter():
    diag = Diagnostics(enabled=True)
    diag.set_counter("test.counter", 10)
    assert diag.get_counter("test.counter") == 10
    assert diag.get_counter("missing") == 0


def test_reset():
    diag = Diagnostics(enabled=True)
    diag.increment("test.counter")
    with diag.scope("test.scope"):
        pass
    diag.reset()
    assert diag.get_counter("test.counter") == 0
    assert diag.snapshot()["scopes"] == {}


def test_disabled_path():
    diag = Diagnostics(enabled=False)
    with diag.scope("test.scope"):
        pass
    diag.increment("test.counter")
    assert diag.get_counter("test.counter") == 0
    assert diag.snapshot()["scopes"] == {}
