"""Audio device contract (NC-4B).

The AudioDevice is the internal surface between the high-level Audio API and
the backend. It expresses audio concepts, not renamed backend calls. Backend
objects remain private to the backend module.
"""

from __future__ import annotations

from typing import Optional

from engine.audio.types import Sound, PlaybackHandle, NULL_PLAYBACK, ListenerState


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
    ) -> PlaybackHandle:
        """Play a sound and return a playback handle."""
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
