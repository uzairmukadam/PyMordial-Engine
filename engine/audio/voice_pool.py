"""Channel Allocation and Voice Pooling Manager for PyMordial Engine.

Provides a fixed-size pool of ``pygame.mixer.Channel`` backings wrapped in
:class:`ActiveVoice` instances. Each voice carries an explicit playback-state
contract and a generation token so that playback handles remain stable across
pool reuse.

The pool is preallocated at construction (default 32 channels) and never
allocates per-playback objects. A linear scan across the pool is used for
allocation and stealing, which is acceptable at this channel count.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import pygame

from engine.audio.bus import AudioBus, AudioMixer
from engine.audio.sound import SoundCue
from engine.audio.spatial import (
    AudioListener,
    calculate_spatial_pan_and_attenuation,
)


class PlaybackState(IntEnum):
    """Explicit playback-state contract for a pooled voice."""

    IDLE = 0        # Not playing; available for allocation.
    PLAYING = 1     # Backend channel is actively playing.
    PAUSED = 2      # Backend channel is paused; still busy.
    FINISHED = 3    # Backend channel completed naturally; awaiting reset.
    STOPPED = 4     # Explicitly stopped; awaiting reset.


@dataclass(frozen=True, slots=True)
class PlaybackHandle:
    """Immutable, lightweight playback handle.

    References a specific channel plus a generation token. The generation
    increments every time the underlying pooled voice is reused, so a stale
    handle can never accidentally control a newly allocated playback on the
    same channel.
    """

    channel_id: int
    generation: int


class ActiveVoice:
    """Tracks an actively playing audio channel and its 3D spatial properties."""

    __slots__ = (
        "channel_id",
        "channel",
        "cue",
        "bus",
        "position",
        "is_3d",
        "priority",
        "base_volume",
        "is_looping",
        "state",
        "generation",
    )

    def __init__(self, channel_id: int, channel: pygame.mixer.Channel) -> None:
        self.channel_id = channel_id
        self.channel = channel
        self.cue: SoundCue | None = None
        self.bus: AudioBus | None = None
        self.position: np.ndarray | None = None
        self.is_3d: bool = False
        self.priority: int = 0
        self.base_volume: float = 1.0
        self.is_looping: bool = False
        self.state: PlaybackState = PlaybackState.IDLE
        self.generation: int = 0

    @property
    def is_busy(self) -> bool:
        """True while the voice is playing or paused (not allocatable)."""
        return self.state in (PlaybackState.PLAYING, PlaybackState.PAUSED)

    def reset(self) -> None:
        """Fully reset the voice to idle, clearing all playback metadata."""
        self.channel.stop()
        self.cue = None
        self.bus = None
        self.position = None
        self.is_3d = False
        self.priority = 0
        self.base_volume = 1.0
        self.is_looping = False
        self.state = PlaybackState.IDLE

    def stop(self) -> None:
        """Stop backend playback and clear all playback metadata.

        Safe to call when already stopped or idle.
        """
        self.channel.stop()
        self.cue = None
        self.bus = None
        self.position = None
        self.is_3d = False
        self.priority = 0
        self.base_volume = 1.0
        self.is_looping = False
        self.state = PlaybackState.STOPPED

    def release(self) -> None:
        """Return the voice to the idle pool state, clearing metadata."""
        self.cue = None
        self.bus = None
        self.position = None
        self.is_3d = False
        self.priority = 0
        self.base_volume = 1.0
        self.is_looping = False
        self.state = PlaybackState.IDLE

    def pause(self) -> bool:
        """Pause playback if currently playing. Returns True on success."""
        if self.state != PlaybackState.PLAYING:
            return False
        self.channel.pause()
        self.state = PlaybackState.PAUSED
        return True

    def resume(self) -> bool:
        """Resume playback if currently paused. Returns True on success."""
        if self.state != PlaybackState.PAUSED:
            return False
        self.channel.unpause()
        self.state = PlaybackState.PLAYING
        return True


class VoicePool:
    """Allocates, steals, and dynamically updates 3D spatial channels."""

    __slots__ = ("_voices", "max_channels", "mixer")

    def __init__(self, mixer: AudioMixer, max_channels: int = 32) -> None:
        self.mixer = mixer
        self.max_channels = max_channels
        self._voices: list[ActiveVoice] = []

        # Ensure pygame.mixer has enough hardware channels
        try:
            pygame.mixer.set_num_channels(max_channels)
            for i in range(max_channels):
                ch = pygame.mixer.Channel(i)
                self._voices.append(ActiveVoice(i, ch))
        except Exception:
            pass

    # ------------------------------------------------------------------ #
    # Allocation
    # ------------------------------------------------------------------ #

    def allocate_voice(self, priority: int = 0) -> ActiveVoice | None:
        """Find an idle voice or steal the lowest-priority busy voice.

        Stealing policy: a busy voice is stolen only when its priority is
        strictly lower than the requested ``priority``. Voices with priority
        equal to or higher than the request are protected and never stolen.
        If the pool is full and no voice has strictly lower priority,
        allocation returns ``None`` (no voice is stolen for an equal-priority
        request). This makes the policy deterministic and protects
        equal-priority in-flight playback from being preempted.

        The selected voice is fully reset, its generation incremented, and its
        state set to :attr:`PlaybackState.PLAYING` before being returned.
        """
        # 1. Look for a free (idle) channel.
        for v in self._voices:
            if v.state == PlaybackState.IDLE:
                v.reset()
                v.generation += 1
                v.state = PlaybackState.PLAYING
                v.priority = priority
                return v

        # 2. Voice stealing: steal the lowest-priority busy voice.
        lowest_voice: ActiveVoice | None = None
        lowest_priority = priority

        for v in self._voices:
            if v.state in (
                PlaybackState.PLAYING,
                PlaybackState.PAUSED,
                PlaybackState.STOPPED,
                PlaybackState.FINISHED,
            ) and v.priority < lowest_priority:
                lowest_priority = v.priority
                lowest_voice = v

        if lowest_voice is None:
            return None

        lowest_voice.stop()
        lowest_voice.reset()
        lowest_voice.generation += 1
        lowest_voice.state = PlaybackState.PLAYING
        lowest_voice.priority = priority
        return lowest_voice

    # ------------------------------------------------------------------ #
    # Ownership validation
    # ------------------------------------------------------------------ #

    def owns_voice(self, handle: PlaybackHandle) -> bool:
        """Return True if ``handle`` refers to a live voice in this pool."""
        if not (0 <= handle.channel_id < len(self._voices)):
            return False
        voice = self._voices[handle.channel_id]
        return voice.generation == handle.generation and voice.state != PlaybackState.IDLE

    # ------------------------------------------------------------------ #
    # Per-voice control
    # ------------------------------------------------------------------ #

    def stop_voice(self, handle: PlaybackHandle) -> bool:
        """Stop the voice referenced by ``handle`` if it is still valid.

        Returns False for unknown, foreign, or already-idle handles. Idempotent.
        """
        if not self.owns_voice(handle):
            return False
        voice = self._voices[handle.channel_id]
        voice.stop()
        voice.release()
        return True

    def stop_voices_using_cue(self, cue: SoundCue) -> int:
        """Stop every voice currently playing the given cue.

        Returns the number of voices stopped. Used by cue unload so no voice
        retains a reference to an unregistered cue.
        """
        stopped = 0
        for v in self._voices:
            if v.cue is cue and v.state in (
                PlaybackState.PLAYING,
                PlaybackState.PAUSED,
            ):
                v.stop()
                v.release()
                stopped += 1
        return stopped

    def pause_voice(self, handle: PlaybackHandle) -> bool:
        """Pause the voice referenced by ``handle`` if it is playing."""
        if not self.owns_voice(handle):
            return False
        return self._voices[handle.channel_id].pause()

    def resume_voice(self, handle: PlaybackHandle) -> bool:
        """Resume the voice referenced by ``handle`` if it is paused."""
        if not self.owns_voice(handle):
            return False
        return self._voices[handle.channel_id].resume()

    def release_voice(self, handle: PlaybackHandle) -> bool:
        """Return the voice referenced by ``handle`` to the idle pool."""
        if not self.owns_voice(handle):
            return False
        self._voices[handle.channel_id].release()
        return True

    # ------------------------------------------------------------------ #
    # Lifecycle maintenance
    # ------------------------------------------------------------------ #

    def update_completed_voices(self) -> None:
        """Mark naturally-finished voices as idle and clear their metadata.

        Called once per frame (from :meth:`AudioEngine.update`) so that
        one-shots that have run to completion are deterministically recycled
        without leaking cue/bus/spatial state.
        """
        for v in self._voices:
            if v.state == PlaybackState.PLAYING and not v.channel.get_busy():
                v.state = PlaybackState.FINISHED
                v.release()

    def stop_all(self) -> None:
        """Immediately halt playback on all channels and reset every voice."""
        for v in self._voices:
            v.stop()
            v.release()

    # ------------------------------------------------------------------ #
    # Spatial update
    # ------------------------------------------------------------------ #

    def update_spatial_voices(
        self,
        listener: AudioListener,
        *,
        spatial_enabled: bool = True,
    ) -> None:
        """Updates left/right volume balance on all active 3D voices.

        When ``spatial_enabled`` is False, 3D voices are mixed as centered
        stereo with no distance attenuation while retaining cue/bus/source
        volume.
        """
        for v in self._voices:
            if not v.is_busy:
                continue

            bus_vol = v.bus.get_effective_volume() if v.bus is not None else 1.0
            if bus_vol <= 0.0:
                v.channel.set_volume(0.0, 0.0)
                continue

            if v.is_3d and v.position is not None and v.cue is not None and spatial_enabled:
                l_vol, r_vol, _ = calculate_spatial_pan_and_attenuation(
                    listener=listener,
                    source_position=v.position,
                    min_distance=v.cue.min_distance,
                    max_distance=v.cue.max_distance,
                    attenuation_model=v.cue.attenuation_model,
                )
                final_l = l_vol * v.base_volume * bus_vol
                final_r = r_vol * v.base_volume * bus_vol
                v.channel.set_volume(final_l, final_r)
            else:
                eff = v.base_volume * bus_vol
                v.channel.set_volume(eff, eff)
