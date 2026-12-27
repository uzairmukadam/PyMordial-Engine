"""High-level Audio API.

Audio owns an audio device and provides the public audio API. Sounds are
referenced through Sound resources and playback through opaque PlaybackHandle
instances. Application owns Audio and wires it into the frame loop. Audio is
optional and lazy: app.start_audio() initializes it only when needed.
"""

from __future__ import annotations

from typing import Optional

from engine.audio.device import AudioDevice
from engine.audio.types import AudioCapabilities, ListenerState, PlaybackHandle, Sound, SpatialSettings
from engine.runtime.composition import create_default_device


class Audio:
    """High-level audio service.

    Owns an AudioDevice and provides the public audio API. Sounds and playback
    are referenced through backend-neutral identifiers.
    """

    def __init__(self, device: Optional[AudioDevice] = None) -> None:
        if device is not None and not isinstance(device, AudioDevice):
            raise TypeError("Audio device must implement AudioDevice")
        if device is None:
            device = create_default_device("audio")
        self._device: AudioDevice = device
        self._started = False

    # ------------------------------------------------------------------ lifecycle
    @property
    def device(self) -> AudioDevice:
        return self._device

    def start(self) -> None:
        if self._started:
            return
        self._device.start()
        self._started = True

    def shutdown(self) -> None:
        if not self._started:
            return
        self._device.shutdown()
        self._started = False

    def is_started(self) -> bool:
        return self._started

    @property
    def capabilities(self) -> AudioCapabilities:
        return self._device.capabilities()

    def available_devices(self) -> tuple[str, ...]:
        return self._device.available_devices()

    # ------------------------------------------------------------------ buses
    def set_bus_volume(self, bus: str, volume: float) -> None:
        self._device.set_bus_volume(bus, volume)

    def get_bus_volume(self, bus: str) -> float:
        return self._device.get_bus_volume(bus)

    def set_bus_muted(self, bus: str, muted: bool) -> None:
        self._device.set_bus_muted(bus, muted)

    def is_bus_muted(self, bus: str) -> bool:
        return self._device.is_bus_muted(bus)

    # ------------------------------------------------------------------ sounds
    def load_sound(self, sound: Sound) -> None:
        """Load a sound resource into the backend."""
        self._device.load_sound(sound)

    def unload_sound(self, sound: Sound) -> None:
        """Unload a sound resource from the backend."""
        self._device.unload_sound(sound)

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
        return self._device.play(
            sound,
            volume=volume,
            looping=looping,
            position=position,
            bus=bus,
            spatial=spatial,
            velocity=velocity,
        )

    def play_music(
        self,
        sound: Sound,
        *,
        volume: float = 1.0,
        looping: bool = True,
        bus: str = "music",
    ) -> PlaybackHandle:
        """Start streaming music playback and return a handle."""
        return self._device.play_music(
            sound, volume=volume, looping=looping, bus=bus
        )

    def stop_all(self) -> None:
        """Stop every active playback."""
        self._device.stop_all()

    def stop(self, handle: PlaybackHandle) -> None:
        """Stop a playback."""
        self._device.stop(handle)

    def pause(self, handle: PlaybackHandle) -> None:
        """Pause a playback."""
        self._device.pause(handle)

    def resume(self, handle: PlaybackHandle) -> None:
        """Resume a paused playback."""
        self._device.resume(handle)

    def is_playing(self, handle: PlaybackHandle) -> bool:
        """Return True if the playback is currently active."""
        return self._device.is_playing(handle)

    # ------------------------------------------------------------------ properties
    def set_volume(self, handle: PlaybackHandle, volume: float) -> None:
        """Set the playback volume (0.0 to 1.0)."""
        self._device.set_volume(handle, volume)

    def get_volume(self, handle: PlaybackHandle) -> float:
        """Return the playback volume."""
        return self._device.get_volume(handle)

    def set_looping(self, handle: PlaybackHandle, looping: bool) -> None:
        """Set whether the playback loops."""
        self._device.set_looping(handle, looping)

    # ------------------------------------------------------------------ spatial sources
    def set_source_position(
        self, handle: PlaybackHandle, position: tuple[float, float, float]
    ) -> None:
        self._device.set_source_position(handle, position)

    def set_source_velocity(
        self, handle: PlaybackHandle, velocity: tuple[float, float, float]
    ) -> None:
        self._device.set_source_velocity(handle, velocity)

    def set_source_attenuation(
        self, handle: PlaybackHandle, spatial: SpatialSettings
    ) -> None:
        self._device.set_source_attenuation(handle, spatial)

    # ------------------------------------------------------------------ listener
    def set_listener(self, state: ListenerState) -> None:
        """Set the audio listener state for spatial audio."""
        self._device.set_listener(state)

    def get_listener(self) -> ListenerState:
        """Return the current listener state."""
        return self._device.get_listener()

    # ------------------------------------------------------------------ frame
    def update(self, dt: float) -> None:
        """Per-frame update (refresh spatial audio, recycle finished voices)."""
        self._device.update(dt)


__all__ = ["Audio"]
