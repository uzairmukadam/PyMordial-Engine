"""Focused tests for the semantic input value processors.

These tests are fully deterministic and require no physical devices: they feed
values straight through the processor pipeline.
"""

from __future__ import annotations

import pytest

from engine.input.processors import Clamp, DeadZone, Invert, Processor, Scale, Sensitivity


def test_base_processor_is_identity() -> None:
    p = Processor()
    assert p.process_1d(0.5) == 0.5
    assert p.process_2d(0.25, -0.75) == (0.25, -0.75)


def test_scale_scalar() -> None:
    assert Scale(2.0).process_1d(0.5) == pytest.approx(1.0)
    assert Scale(-1.0).process_1d(0.5) == pytest.approx(-0.5)


def test_scale_2d_per_axis() -> None:
    p = Scale(2.0, 3.0)
    assert p.process_2d(0.5, 0.5) == pytest.approx((1.0, 1.5))
    # A single scalar applies to both axes.
    assert Scale(2.0).process_2d(0.5, 0.5) == pytest.approx((1.0, 1.0))


def test_invert_x_only() -> None:
    p = Invert(invert_x=True, invert_y=False)
    assert p.process_2d(0.5, 0.5) == pytest.approx((-0.5, 0.5))


def test_invert_y_only() -> None:
    p = Invert(invert_x=False, invert_y=True)
    assert p.process_2d(0.5, 0.5) == pytest.approx((0.5, -0.5))


def test_invert_1d() -> None:
    assert Invert(invert_x=True).process_1d(0.4) == pytest.approx(-0.4)
    assert Invert(invert_x=False).process_1d(0.4) == pytest.approx(0.4)


def test_deadzone_1d() -> None:
    p = DeadZone(0.2)
    assert p.process_1d(0.1) == 0.0
    assert p.process_1d(-0.1) == 0.0
    # Just outside the dead zone rescales from zero.
    assert p.process_1d(0.2) == pytest.approx(0.0)
    assert p.process_1d(1.0) == pytest.approx(1.0)
    assert p.process_1d(0.6) == pytest.approx((0.6 - 0.2) / (1.0 - 0.2))


def test_deadzone_2d_radial() -> None:
    p = DeadZone(0.2, radial=True)
    # Inside the radial dead zone -> zero vector.
    assert p.process_2d(0.1, 0.1) == pytest.approx((0.0, 0.0))
    # Full deflection stays full.
    x, y = p.process_2d(1.0, 0.0)
    assert (x, y) == pytest.approx((1.0, 0.0))


def test_deadzone_2d_per_axis() -> None:
    p = DeadZone(0.2, radial=False)
    assert p.process_2d(0.1, 0.5) == pytest.approx((0.0, (0.5 - 0.2) / 0.8))


def test_sensitivity() -> None:
    p = Sensitivity(0.002)
    assert p.process_1d(100.0) == pytest.approx(0.2)
    assert p.process_2d(100.0, -50.0) == pytest.approx((0.2, -0.1))


def test_clamp() -> None:
    p = Clamp(-1.0, 1.0)
    assert p.process_1d(5.0) == 1.0
    assert p.process_1d(-5.0) == -1.0
    assert p.process_2d(2.0, -3.0) == pytest.approx((1.0, -1.0))


def test_multiple_processors_order_matters() -> None:
    """Declaration order changes the result: invert-then-scale != scale-then-invert
    is false for linear ops, so use dead zone + scale to prove ordering."""
    # deadzone then scale: 0.5 -> (0.5-0.2)/0.8 = 0.375 -> *2 = 0.75
    a = DeadZone(0.2)
    b = Scale(2.0)
    value = 0.5
    value = a.process_1d(value)
    value = b.process_1d(value)
    assert value == pytest.approx(0.75)

    # scale then deadzone: 0.5*2 = 1.0 -> (1.0-0.2)/0.8 = 1.0
    value = 0.5
    value = b.process_1d(value)
    value = a.process_1d(value)
    assert value == pytest.approx(1.0)


def test_invert_then_sensitivity_composition() -> None:
    """A realistic look pipeline: invert Y then apply sensitivity."""
    invert = Invert(invert_x=False, invert_y=True)
    sens = Sensitivity(0.01)
    x, y = invert.process_2d(10.0, -20.0)
    x, y = sens.process_2d(x, y)
    assert (x, y) == pytest.approx((0.1, 0.2))
