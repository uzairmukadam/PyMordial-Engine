"""Audio device contract.

The AudioDevice is the internal surface between the high-level Audio API and
the backend. It expresses audio concepts, not renamed backend calls. Backend
objects remain private to the backend module.
"""

from __future__ import annotations

from typing import Optional

from engine.audio.types import (
    AudioCapabilities,
    ListenerState,
    NULL_PLAYBACK,
    PlaybackHandle,
    Sound,
    SpatialSettings,
)


class AudioDeviceError(Exception):
    """Raised for audio device/backend failures."""


class AudioDevice:
    """Audio device contract.

    A concrete backend implements these methods. Higher layers hold an
    AudioDevice and never touch backend objects directly.
    """

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        """Initialize the audio backend."""
        raise NotImplementedError

    def shutdown(self) -> None:
        """Release audio backend resources."""
        raise NotImplementedError

    def is_started(self) -> bool:
        """Return True if the backend is initialized."""
        raise NotImplementedError

    def capabilities(self) -> AudioCapabilities:
        """Return read-only backend capabilities."""
        raise NotImplementedError

    def available_devices(self) -> tuple[str, ...]:
        """Return names of available output devices (may be empty)."""
        return ()

    # ------------------------------------------------------------------ buses
    def set_bus_volume(self, bus: str, volume: float) -> None:
        raise NotImplementedError

    def get_bus_volume(self, bus: str) -> float:
        raise NotImplementedError

    def set_bus_muted(self, bus: str, muted: bool) -> None:
        raise NotImplementedError

    def is_bus_muted(self, bus: str) -> bool:
        raise NotImplementedError

    # ------------------------------------------------------------------ sounds
    def load_sound(self, sound: Sound) -> None:
        """Load a sound resource into the backend."""
        raise NotImplementedError

    def unload_sound(self, sound: Sound) -> None:
        """Unload a sound resource from the backend."""
        raise NotImplementedError

    # ------------------------------------------------------------------ playback
    def play(
        self,
        sound: Sound,
        *,
        volume: float = 1.0,
        looping: bool = False,
        position: Optional[tuple[float, float, float]] = None,
        bus: str = "sfx",
        spatial: Optional[SpatialSettings] = None,
        velocity: Optional[tuple[float, float, float]] = None,
    ) -> PlaybackHandle:
        """Play a sound and return a playback handle."""
        raise NotImplementedError

    def play_music(
        self,
        sound: Sound,
        *,
        volume: float = 1.0,
        looping: bool = True,
        bus: str = "music",
    ) -> PlaybackHandle:
        """Start streaming music playback and return a handle."""
        raise NotImplementedError

    def stop_all(self) -> None:
        """Stop every active playback."""
        raise NotImplementedError

    def stop(self, handle: PlaybackHandle) -> None:
        """Stop a playback."""
        raise NotImplementedError

    def pause(self, handle: PlaybackHandle) -> None:
        """Pause a playback."""
        raise NotImplementedError

    def resume(self, handle: PlaybackHandle) -> None:
        """Resume a paused playback."""
        raise NotImplementedError

    def is_playing(self, handle: PlaybackHandle) -> bool:
        """Return True if the playback is currently active."""
        raise NotImplementedError

    # ------------------------------------------------------------------ properties
    def set_volume(self, handle: PlaybackHandle, volume: float) -> None:
        """Set the playback volume (0.0 to 1.0)."""
        raise NotImplementedError

    def get_volume(self, handle: PlaybackHandle) -> float:
        """Return the playback volume."""
        raise NotImplementedError

    def set_looping(self, handle: PlaybackHandle, looping: bool) -> None:
        """Set whether the playback loops."""
        raise NotImplementedError

    # ------------------------------------------------------------------ spatial sources
    def set_source_position(
        self, handle: PlaybackHandle, position: tuple[float, float, float]
    ) -> None:
        raise NotImplementedError

    def set_source_velocity(
        self, handle: PlaybackHandle, velocity: tuple[float, float, float]
    ) -> None:
        raise NotImplementedError

    def set_source_attenuation(
        self, handle: PlaybackHandle, spatial: SpatialSettings
    ) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------ listener
    def set_listener(self, state: ListenerState) -> None:
        """Set the audio listener state for spatial audio."""
        raise NotImplementedError

    def get_listener(self) -> ListenerState:
        """Return the current listener state."""
        raise NotImplementedError

    # ------------------------------------------------------------------ frame
    def update(self, dt: float) -> None:
        """Per-frame update (refresh spatial audio, recycle finished voices)."""
        raise NotImplementedError


__all__ = [
    "AudioDevice",
    "AudioDeviceError",
]
