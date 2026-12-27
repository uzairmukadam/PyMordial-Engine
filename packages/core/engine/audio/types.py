"""Audio Core types.

Backend-neutral audio concepts. Application code uses these identifiers rather
than backend-specific sound/channel objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Sound:
    """A playable audio sound resource.

    ``source`` is backend-neutral source data (e.g. raw PCM bytes or a backend
    handle held privately by the backend). The backend translates it into a
    backend-specific sound object.
    """

    source: object  # bytes | numpy.ndarray
    format: str = "wav"  # backend-neutral format hint


@dataclass(slots=True)
class PlaybackHandle:
    """An opaque handle to an in-progress playback."""

    id: int = -1
    generation: int = 0

    @property
    def is_null(self) -> bool:
        return self.id < 0


NULL_SOUND = Sound(source=b"", format="wav")
NULL_PLAYBACK = PlaybackHandle()


@dataclass(slots=True)
class ListenerState:
    """Core listener state for basic spatial audio."""

    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    forward: tuple[float, float, float] = (0.0, 0.0, -1.0)
    up: tuple[float, float, float] = (0.0, 1.0, 0.0)


@dataclass(frozen=True, slots=True)
class SpatialSettings:
    """Per-source spatialization parameters."""

    min_distance: float = 1.0
    max_distance: float = 100.0
    rolloff: float = 1.0
    model: str = "inverse"  # "linear", "inverse", "logarithmic"
    pan_strength: float = 1.0


@dataclass(frozen=True, slots=True)
class AudioCapabilities:
    """Read-only audio backend capabilities."""

    backend: str = "audio"
    spatial_mode: str = "2d"  # "2d", "stereo", "spatial3d"
    hrtf: bool = False
    reverb: bool = False
    streaming: bool = False
    max_voices: int = 0


__all__ = [
    "Sound",
    "PlaybackHandle",
    "NULL_SOUND",
    "NULL_PLAYBACK",
    "ListenerState",
    "SpatialSettings",
    "AudioCapabilities",
]
