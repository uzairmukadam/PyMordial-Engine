"""Tests for the shared time system."""

from engine.shared.time import Stopwatch, Time


def test_monotonic_progression():
    t = Time(fixed_dt=1 / 60, max_delta_time=0.2)
    t.tick(0.016)
    assert t.real_time > 0
    assert t.game_time > 0
    assert t.frame_count == 1


def test_time_scaling():
    t = Time(fixed_dt=1 / 60, max_delta_time=0.2)
    t.set_time_scale(0.5)
    t.tick(0.02)
    assert t.game_delta_time == 0.01
    assert t.game_time == 0.01


def test_pause():
    t = Time(fixed_dt=1 / 60, max_delta_time=0.2)
    t.pause()
    t.tick(0.02)
    assert t.game_delta_time == 0.0
    assert t.game_time == 0.0
    t.resume()
    t.tick(0.02)
    assert t.game_time > 0


def test_max_delta_clamping():
    t = Time(fixed_dt=1 / 60, max_delta_time=0.05)
    _, dt = t.tick(1.0)  # huge hitch
    assert dt == 0.05


def test_fixed_tick():
    t = Time(fixed_dt=1 / 60, max_delta_time=0.2)
    t.step_fixed_tick()
    t.step_fixed_tick()
    assert t.fixed_tick_count == 2
    assert abs(t.fixed_time - 2 / 60) < 1e-9


def test_stopwatch():
    sw = Stopwatch()
    sw.start()
    sw.stop()
    assert sw.elapsed_seconds >= 0
    sw.reset()
    assert sw.elapsed_seconds == 0


def test_toggle_pause():
    t = Time()
    assert t.toggle_pause() is True
    assert t.toggle_pause() is False
