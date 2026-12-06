"""Composable value processors for the semantic Input Action layer.

Processors transform a binding's raw contribution *before* it is aggregated into
a semantic action. They are deliberately small, immutable, configuration-like
objects that never poll devices. A binding owns an ordered list of processors
that execute in declaration order::

    raw value -> processor 1 -> processor 2 -> ... -> binding contribution

Each processor implements ``process_1d`` (scalar) and ``process_2d`` (vector).
The same processor therefore works for ``AXIS_1D`` and ``AXIS_2D`` bindings.
"""

from __future__ import annotations

import math


class Processor:
    """Base class for a value processor. Identity by default."""

    __slots__ = ()

    def process_1d(self, value: float) -> float:
        return value

    def process_2d(self, x: float, y: float) -> tuple[float, float]:
        return (x, y)


class Scale(Processor):
    """Multiply a value by a scalar (1D) or per-axis scalars (2D)."""

    __slots__ = ("scale_x", "scale_y")

    def __init__(self, scale_x: float, scale_y: float | None = None) -> None:
        self.scale_x = float(scale_x)
        self.scale_y = float(scale_x) if scale_y is None else float(scale_y)

    def process_1d(self, value: float) -> float:
        return value * self.scale_x

    def process_2d(self, x: float, y: float) -> tuple[float, float]:
        return (x * self.scale_x, y * self.scale_y)


class Invert(Processor):
    """Negate selected axes. For 2D, X and Y invert independently."""

    __slots__ = ("invert_x", "invert_y")

    def __init__(self, invert_x: bool = True, invert_y: bool = True) -> None:
        self.invert_x = bool(invert_x)
        self.invert_y = bool(invert_y)

    def process_1d(self, value: float) -> float:
        return -value if self.invert_x else value

    def process_2d(self, x: float, y: float) -> tuple[float, float]:
        return (-x if self.invert_x else x, -y if self.invert_y else y)


class DeadZone(Processor):
    """Zero small analog values and rescale the remainder to the full range.

    ``radial=True`` treats a 2D value as a vector (magnitude dead zone), which is
    the correct behaviour for analog sticks. ``radial=False`` applies the dead
    zone per axis.
    """

    __slots__ = ("deadzone", "radial")

    def __init__(self, deadzone: float, radial: bool = True) -> None:
        self.deadzone = float(deadzone)
        self.radial = bool(radial)

    def process_1d(self, value: float) -> float:
        if self.deadzone <= 0.0:
            return value
        magnitude = abs(value)
        if magnitude <= self.deadzone:
            return 0.0
        sign = 1.0 if value > 0.0 else -1.0
        return sign * (magnitude - self.deadzone) / (1.0 - self.deadzone)

    def process_2d(self, x: float, y: float) -> tuple[float, float]:
        if self.deadzone <= 0.0:
            return (x, y)
        if not self.radial:
            return (self.process_1d(x), self.process_1d(y))
        magnitude = math.hypot(x, y)
        if magnitude <= self.deadzone:
            return (0.0, 0.0)
        rescale = (magnitude - self.deadzone) / (1.0 - self.deadzone) / magnitude
        return (x * rescale, y * rescale)


class Sensitivity(Processor):
    """Scale a look-style value by a sensitivity factor (scalar for both axes)."""

    __slots__ = ("sensitivity",)

    def __init__(self, sensitivity: float) -> None:
        self.sensitivity = float(sensitivity)

    def process_1d(self, value: float) -> float:
        return value * self.sensitivity

    def process_2d(self, x: float, y: float) -> tuple[float, float]:
        return (x * self.sensitivity, y * self.sensitivity)


class Clamp(Processor):
    """Constrain values to ``[min_value, max_value]`` (per component for 2D)."""

    __slots__ = ("min_value", "max_value")

    def __init__(self, min_value: float = -1.0, max_value: float = 1.0) -> None:
        self.min_value = float(min_value)
        self.max_value = float(max_value)

    def process_1d(self, value: float) -> float:
        return max(self.min_value, min(self.max_value, value))

    def process_2d(self, x: float, y: float) -> tuple[float, float]:
        return (self.process_1d(x), self.process_1d(y))


__all__ = [
    "Clamp",
    "DeadZone",
    "Invert",
    "Processor",
    "Scale",
    "Sensitivity",
]
