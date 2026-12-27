"""Backend-neutral spatialization math for Core audio.

Given a listener state, a source position and spatial settings, compute a
distance attenuation gain and a stereo pan value. The mixer backend turns these
into per-channel left/right gains. A future native/3D backend may replace this
with true spatial mixing while keeping the same contract.
"""

from __future__ import annotations

import math
from typing import Optional

from engine.audio.types import ListenerState, SpatialSettings


def _normalize(v: tuple[float, float, float]) -> tuple[float, float, float]:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    length = math.sqrt(x * x + y * y + z * z)
    if length < 1e-12:
        return (0.0, 0.0, 0.0)
    return (x / length, y / length, z / length)


def _cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _dot(a, b) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _clamp(value: float, lo: float, hi: float) -> float:
    return lo if value < lo else hi if value > hi else value


def compute_spatial_gain_pan(
    listener: ListenerState,
    source_position: tuple[float, float, float],
    spatial: Optional[SpatialSettings] = None,
) -> tuple[float, float]:
    """Return ``(gain, pan)`` for a source relative to a listener.

    ``gain`` is a distance attenuation in ``[0, 1]``; ``pan`` is in
    ``[-1, 1]`` where ``-1`` is fully left and ``+1`` is fully right.
    """
    settings = spatial or SpatialSettings()
    dx = float(source_position[0]) - float(listener.position[0])
    dy = float(source_position[1]) - float(listener.position[1])
    dz = float(source_position[2]) - float(listener.position[2])
    distance = math.sqrt(dx * dx + dy * dy + dz * dz)

    min_distance = max(0.0, float(settings.min_distance))
    max_distance = max(min_distance + 1e-6, float(settings.max_distance))
    rolloff = max(0.0, float(settings.rolloff))
    model = str(settings.model or "inverse").strip().lower()

    if model == "linear":
        if distance <= min_distance:
            gain = 1.0
        else:
            gain = 1.0 - (distance - min_distance) / (max_distance - min_distance)
    elif model == "logarithmic":
        ratio = max(distance / max(min_distance, 1e-6), 1.000001)
        gain = 1.0 / (1.0 + rolloff * math.log(ratio))
    else:  # inverse
        if distance <= min_distance:
            gain = 1.0
        else:
            gain = min_distance / (min_distance + rolloff * (distance - min_distance))
    if distance > max_distance:
        gain = 0.0
    gain = _clamp(gain, 0.0, 1.0)

    forward = _normalize(listener.forward)
    up = _normalize(listener.up)
    if forward == (0.0, 0.0, 0.0):
        forward = (0.0, 0.0, -1.0)
    if up == (0.0, 0.0, 0.0):
        up = (0.0, 1.0, 0.0)
    right = _normalize(_cross(forward, up))
    if distance > 1e-9:
        direction = (dx / distance, dy / distance, dz / distance)
        pan = _clamp(_dot(direction, right) * float(settings.pan_strength), -1.0, 1.0)
    else:
        pan = 0.0
    return gain, pan


def compute_left_right_gains(gain: float, pan: float) -> tuple[float, float]:
    """Convert ``(gain, pan)`` into per-channel ``(left, right)`` gains."""
    g = _clamp(float(gain), 0.0, 1.0)
    p = _clamp(float(pan), -1.0, 1.0)
    if p >= 0.0:
        return g * (1.0 - p), g
    return g, g * (1.0 + p)


__all__ = [
    "compute_spatial_gain_pan",
    "compute_left_right_gains",
]
