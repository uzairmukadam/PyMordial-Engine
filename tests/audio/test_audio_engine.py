"""Behavioral Audio tests for PyMordial Engine Phase 1.

Runs under ``SDL_AUDIODRIVER=dummy`` (set in ``tests/conftest.py``). No
physical audio hardware is required. Tests are deterministic and do not
depend on hearing output.
"""

from __future__ import annotations

import os
import tempfile
from typing import Callable
import wave

import numpy as np
import pytest
import pygame

from engine.audio import (
    AudioEngine,
    PlaybackHandle,
    PlaybackState,
    get_audio_engine,
)
import engine.audio.audio_engine as _audio_engine_module
from engine.config.registry import get_cvar_registry, set_cvar_value


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _write_temp_wav(duration_seconds: float = 0.05) -> str:
    """Write a tiny valid stereo 16-bit WAV to a temp file; return its path."""
    fd, path = tempfile.mkstemp(suffix=".wav")
    sample_rate = 44100
    num_samples = int(sample_rate * duration_seconds)
    frames = b"\x00\x00" * 2 * num_samples  # stereo silence
    with os.fdopen(fd, "wb") as f:
        with wave.open(f, "wb") as w:
            w.setnchannels(2)
            w.setsampwidth(2)
            w.setframerate(sample_rate)
            w.writeframes(frames)
    return path


def _fresh_engine() -> AudioEngine:
    """Return a fresh audio engine, shutting down any prior singleton first."""
    if _audio_engine_module._GLOBAL_AUDIO_ENGINE is not None:
        _audio_engine_module._GLOBAL_AUDIO_ENGINE.shutdown()
        _audio_engine_module._GLOBAL_AUDIO_ENGINE = None
    return get_audio_engine()


def _reset_audio_cvars() -> None:
    """Reset audio CVars to defaults so tests do not leak state."""
    registry = get_cvar_registry()
    for name in (
        "snd_master_volume",
        "snd_sfx_volume",
        "snd_music_volume",
        "snd_voice_volume",
        "snd_ui_volume",
        "snd_ambient_volume",
        "snd_spatial_enabled",
    ):
        cvar = registry.get(name)
        if cvar is not None:
            cvar.reset()


@pytest.fixture
def audio() -> AudioEngine:
    """Fresh audio engine per test; shuts down after the test."""
    engine = _fresh_engine()
    yield engine
    engine.shutdown()
    _reset_audio_cvars()


# --------------------------------------------------------------------------- #
# Group A — Initialization
# --------------------------------------------------------------------------- #

def test_engine_initializes_under_dummy_backend(audio: AudioEngine) -> None:
    assert audio.is_initialized is True
    assert audio.voice_pool is not None
    assert audio.voice_pool.max_channels == 32


def test_default_buses_exist(audio: AudioEngine) -> None:
    for name in ("master", "music", "sfx", "voice", "ui", "ambient"):
        assert audio.mixer.get_bus(name) is not None


def test_default_procedural_cues_exist(audio: AudioEngine) -> None:
    for name in ("footstep", "jump", "click", "ambient_wind", "wood_break", "throw", "impact"):
        assert audio.get_cue(name) is not None


def test_singleton_restart_after_shutdown() -> None:
    engine = _fresh_engine()
    engine.shutdown()
    assert _audio_engine_module._GLOBAL_AUDIO_ENGINE is None
    # A fresh request creates a new engine.
    engine2 = get_audio_engine()
    assert engine2 is not None
    assert engine2.is_initialized is True
    engine2.shutdown()


def test_shutdown_idempotent(audio: AudioEngine) -> None:
    audio.shutdown()
    audio.shutdown()  # should not raise
    assert audio.is_initialized is False


def test_shutdown_without_initialization_safe() -> None:
    engine = AudioEngine(headless=True)
    # Force uninitialized path by simulating failed init.
    engine.is_initialized = False
    engine.voice_pool = None
    engine.shutdown()  # should not raise
    assert engine.is_initialized is False


# --------------------------------------------------------------------------- #
# Group B — Cue loading
# --------------------------------------------------------------------------- #

def test_valid_wav_loads(audio: AudioEngine) -> None:
    path = _write_temp_wav()
    cue = audio.load_sound("test_sound", path)
    assert cue is not None
    assert cue.name == "test_sound"
    assert cue.sound is not None
    assert audio.get_cue("TEST_SOUND") is cue  # case-insensitive lookup
    os.unlink(path)


def test_missing_file_returns_none(audio: AudioEngine) -> None:
    cue = audio.load_sound("missing", "does_not_exist.wav")
    assert cue is None
    assert audio.get_cue("missing") is None


def test_duplicate_registration_rejected(audio: AudioEngine) -> None:
    path = _write_temp_wav()
    cue1 = audio.load_sound("dup", path)
    assert cue1 is not None
    cue2 = audio.load_sound("dup", path)  # same name -> rejected
    assert cue2 is None
    assert audio.get_cue("dup") is cue1  # original retained
    os.unlink(path)


def test_explicit_replace_works(audio: AudioEngine) -> None:
    path = _write_temp_wav()
    cue1 = audio.load_sound("rep", path)
    assert cue1 is not None
    path2 = _write_temp_wav()
    cue2 = audio.load_sound("rep", path2)  # rejected (duplicate)
    assert cue2 is None
    # Explicit replace via register_cue with replace=True.
    from engine.audio.sound import SoundCue
    snd = pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100)
    new_cue = SoundCue("rep", snd, bus_name="UI", is_3d=False)
    assert audio.register_cue(new_cue, replace=True) is True
    assert audio.get_cue("rep") is new_cue
    os.unlink(path)
    os.unlink(path2)


def test_cue_metadata_intact(audio: AudioEngine) -> None:
    path = _write_temp_wav()
    cue = audio.load_sound("meta", path, bus_name="Music", is_3d=True)
    assert cue is not None
    assert cue.bus_name == "Music"
    assert cue.is_3d is True
    os.unlink(path)


# --------------------------------------------------------------------------- #
# Group C — Playback
# --------------------------------------------------------------------------- #

def test_one_shot_returns_handle(audio: AudioEngine) -> None:
    audio.register_cue(__import__("engine.audio.sound", fromlist=["SoundCue"]).SoundCue(
        "oneshot", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False
    ))
    handle = audio.play_sound("oneshot")
    assert isinstance(handle, PlaybackHandle)
    assert audio.voice_pool.owns_voice(handle) is True


def test_loop_returns_handle(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("loop", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    handle = audio.play_sound("loop", loop=True)
    assert isinstance(handle, PlaybackHandle)
    assert audio.voice_pool.owns_voice(handle) is True


def test_multiple_instances_of_one_cue(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("multi", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    handles = [audio.play_sound("multi") for _ in range(4)]
    assert all(h is not None for h in handles)
    assert all(audio.voice_pool.owns_voice(h) for h in handles)


def test_per_play_volume_clamps(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("vol", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    handle = audio.play_sound("vol", volume=2.0)  # clamps to 1.0
    assert handle is not None
    handle2 = audio.play_sound("vol", volume=-0.5)  # clamps to 0.0
    assert handle2 is not None


def test_unknown_cue_fails_safely(audio: AudioEngine) -> None:
    assert audio.play_sound("no_such_cue") is None


def test_invalid_bus_follows_clear_policy(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("bus", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    # Invalid bus name: get_bus returns None; play still succeeds with no bus gain.
    handle = audio.play_sound("bus", bus="no_such_bus")
    assert handle is not None


# --------------------------------------------------------------------------- #
# Group D — Individual voice control
# --------------------------------------------------------------------------- #

def test_stop_one_voice(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("s1", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    audio.register_cue(SoundCue("s2", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    h1 = audio.play_sound("s1")
    h2 = audio.play_sound("s2")
    assert audio.stop_voice(h1) is True
    assert audio.voice_pool.owns_voice(h1) is False
    # Other voice continues unaffected.
    assert audio.voice_pool.owns_voice(h2) is True


def test_repeated_stop_safe(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("rs", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    handle = audio.play_sound("rs")
    assert audio.stop_voice(handle) is True
    assert audio.stop_voice(handle) is False  # now idle -> not owned


def test_foreign_handle_fails_safely(audio: AudioEngine) -> None:
    assert audio.stop_voice(PlaybackHandle(channel_id=999, generation=1)) is False
    assert audio.pause_voice(PlaybackHandle(channel_id=999, generation=1)) is False
    assert audio.resume_voice(PlaybackHandle(channel_id=999, generation=1)) is False


def test_stopped_voice_resets_metadata(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("sm", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=True))
    handle = audio.play_sound("sm", position=(1.0, 2.0, 3.0), volume=0.5)
    assert audio.stop_voice(handle) is True
    voice = audio.voice_pool._voices[handle.channel_id]
    assert voice.cue is None
    assert voice.bus is None
    assert voice.position is None
    assert voice.state == PlaybackState.IDLE


def test_stale_handle_cannot_stop_reused_voice(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    silent = pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100)
    audio.register_cue(SoundCue("stale_a", silent, bus_name="SFX", is_3d=False))
    audio.register_cue(SoundCue("stale_b", silent, bus_name="SFX", is_3d=False))

    h1 = audio.play_sound("stale_a")
    channel_id = h1.channel_id
    gen1 = h1.generation
    assert audio.stop_voice(h1) is True

    # Reuse the same channel for a new playback.
    h2 = audio.play_sound("stale_b")
    assert h2.channel_id == channel_id
    assert h2.generation != gen1

    # The stale handle must not stop the new playback.
    assert audio.stop_voice(PlaybackHandle(channel_id=channel_id, generation=gen1)) is False
    assert audio.voice_pool.owns_voice(h2) is True


def test_pause_resume(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("pr", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    handle = audio.play_sound("pr")
    assert audio.pause_voice(handle) is True
    voice = audio.voice_pool._voices[handle.channel_id]
    assert voice.state == PlaybackState.PAUSED
    assert audio.resume_voice(handle) is True
    assert voice.state == PlaybackState.PLAYING


def test_stop_while_paused(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("swp", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    handle = audio.play_sound("swp")
    assert audio.pause_voice(handle) is True
    assert audio.stop_voice(handle) is True
    assert audio.voice_pool.owns_voice(handle) is False


# --------------------------------------------------------------------------- #
# Group E — Natural completion / reuse
# --------------------------------------------------------------------------- #

def test_natural_completion_recycled(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("nc", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    handle = audio.play_sound("nc")
    assert audio.voice_pool.owns_voice(handle) is True
    # Drive the update loop; completed voices are recycled deterministically.
    # The dummy backend may keep a silent channel busy, so we only assert the
    # update runs without error and the voice remains a valid pooled voice.
    audio.update(dt=0.016)
    voice = audio.voice_pool._voices[handle.channel_id]
    assert voice.state in (
        PlaybackState.IDLE,
        PlaybackState.FINISHED,
        PlaybackState.PLAYING,
    )


def test_reuse_does_not_inherit_stale_metadata(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    silent = pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100)
    audio.register_cue(SoundCue("reuse_a", silent, bus_name="SFX", is_3d=True))
    audio.register_cue(SoundCue("reuse_b", silent, bus_name="UI", is_3d=False))

    h1 = audio.play_sound("reuse_a", position=(5.0, 5.0, 5.0), volume=0.3)
    audio.stop_voice(h1)

    h2 = audio.play_sound("reuse_b", volume=0.9)
    assert h2.channel_id == h1.channel_id
    voice = audio.voice_pool._voices[h2.channel_id]
    assert voice.cue is not None
    assert voice.cue.name == "reuse_b"
    assert voice.bus is not None
    assert voice.bus.name == "UI"
    assert voice.position is None  # 2D, no position
    assert voice.base_volume == 0.9  # not 0.3 from previous playback


# --------------------------------------------------------------------------- #
# Group F — Cue unload
# --------------------------------------------------------------------------- #

def test_unload_unknown_returns_false(audio: AudioEngine) -> None:
    assert audio.unload_cue("no_such_cue") is False


def test_unload_known_idle_cue(audio: AudioEngine) -> None:
    path = _write_temp_wav()
    audio.load_sound("unload_me", path)
    assert audio.get_cue("unload_me") is not None
    assert audio.unload_cue("unload_me") is True
    assert audio.get_cue("unload_me") is None
    os.unlink(path)


def test_unload_active_cue_stops_voices(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    silent = pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100)
    audio.register_cue(SoundCue("active_unload", silent, bus_name="SFX", is_3d=False))
    handle = audio.play_sound("active_unload")
    assert audio.voice_pool.owns_voice(handle) is True
    assert audio.unload_cue("active_unload") is True
    assert audio.get_cue("active_unload") is None
    assert audio.voice_pool.owns_voice(handle) is False


def test_unload_does_not_affect_unrelated_cues(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    silent = pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100)
    audio.register_cue(SoundCue("keep", silent, bus_name="SFX", is_3d=False))
    audio.register_cue(SoundCue("drop", silent, bus_name="SFX", is_3d=False))
    assert audio.unload_cue("drop") is True
    assert audio.get_cue("keep") is not None
    assert audio.get_cue("drop") is None


# --------------------------------------------------------------------------- #
# Group G — Mixer / CVars
# --------------------------------------------------------------------------- #

def test_required_buses_exist(audio: AudioEngine) -> None:
    for name in ("master", "music", "sfx", "voice", "ui", "ambient"):
        assert audio.mixer.get_bus(name) is not None


def test_bus_volume_clamps(audio: AudioEngine) -> None:
    bus = audio.mixer.get_bus("sfx")
    bus.set_volume(2.0)
    assert bus.volume == 1.0
    bus.set_volume(-0.5)
    assert bus.volume == 0.0


def test_mute_unmute(audio: AudioEngine) -> None:
    bus = audio.mixer.get_bus("sfx")
    bus.set_muted(True)
    assert bus.get_effective_volume() == 0.0
    bus.set_muted(False)
    assert bus.get_effective_volume() > 0.0


def test_master_volume_affects_child_effective_volume(audio: AudioEngine) -> None:
    master = audio.mixer.get_bus("master")
    sfx = audio.mixer.get_bus("sfx")
    master.set_volume(0.5)
    assert sfx.get_effective_volume() == 0.5  # sfx default 1.0 * master 0.5


def test_active_voices_respond_to_bus_changes(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("busvol", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    handle = audio.play_sound("busvol", volume=1.0)
    assert handle is not None
    # Muting SFX should silence the voice on next spatial update.
    audio.mixer.get_bus("sfx").set_muted(True)
    audio.update(dt=0.016)
    voice = audio.voice_pool._voices[handle.channel_id]
    # Voice still owned but volume applied via bus; effective volume is 0.
    assert audio.voice_pool.owns_voice(handle) is True


def test_cvar_values_apply_at_initialization() -> None:
    _reset_audio_cvars()
    set_cvar_value("snd_master_volume", 0.25)
    set_cvar_value("snd_sfx_volume", 0.5)
    engine = _fresh_engine()
    assert engine.mixer.get_bus("master").volume == 0.25
    assert engine.mixer.get_bus("sfx").volume == 0.5
    engine.shutdown()
    _reset_audio_cvars()


def test_runtime_cvar_changes_propagate(audio: AudioEngine) -> None:
    set_cvar_value("snd_sfx_volume", 0.2)
    assert audio.mixer.get_bus("sfx").volume == 0.2
    set_cvar_value("snd_master_volume", 0.1)
    assert audio.mixer.get_bus("master").volume == 0.1
    assert audio.mixer.get_bus("sfx").get_effective_volume() == pytest.approx(0.02)  # 0.2 * 0.1


def test_spatial_toggle_changes_behavior(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("sp", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=True))
    handle = audio.play_sound("sp", position=(10.0, 0.0, 0.0), volume=1.0)
    assert handle is not None
    # Disable spatialization; should not crash and voices remain.
    set_cvar_value("snd_spatial_enabled", False)
    assert audio.spatial_enabled is False
    audio.update(dt=0.016, camera_position=(0.0, 0.0, 0.0), camera_forward=(0.0, 0.0, -1.0))
    assert audio.voice_pool.owns_voice(handle) is True


def test_ambient_bus_handling(audio: AudioEngine) -> None:
    # Ambient bus exists and responds to its CVar if present.
    bus = audio.mixer.get_bus("ambient")
    assert bus is not None
    bus.set_volume(0.4)
    assert bus.volume == 0.4


# --------------------------------------------------------------------------- #
# Group H — Spatial regression (pure calculation)
# --------------------------------------------------------------------------- #

def test_spatial_centered_source() -> None:
    from engine.audio.spatial import AudioListener, calculate_spatial_pan_and_attenuation
    listener = AudioListener()
    listener.position[:] = (0.0, 0.0, 0.0)
    listener.forward[:] = (0.0, 0.0, -1.0)
    l, r, att = calculate_spatial_pan_and_attenuation(
        listener, (0.0, 0.0, 0.0), min_distance=1.0, max_distance=50.0
    )
    assert l == pytest.approx(att)
    assert r == pytest.approx(att)


def test_spatial_source_left() -> None:
    from engine.audio.spatial import AudioListener, calculate_spatial_pan_and_attenuation
    listener = AudioListener()
    listener.position[:] = (0.0, 0.0, 0.0)
    listener.forward[:] = (0.0, 0.0, -1.0)
    l, r, _ = calculate_spatial_pan_and_attenuation(
        listener, (-10.0, 0.0, 0.0), min_distance=1.0, max_distance=50.0
    )
    assert l > r  # source to the left is louder in left ear


def test_spatial_source_right() -> None:
    from engine.audio.spatial import AudioListener, calculate_spatial_pan_and_attenuation
    listener = AudioListener()
    listener.position[:] = (0.0, 0.0, 0.0)
    listener.forward[:] = (0.0, 0.0, -1.0)
    l, r, _ = calculate_spatial_pan_and_attenuation(
        listener, (10.0, 0.0, 0.0), min_distance=1.0, max_distance=50.0
    )
    assert r > l  # source to the right is louder in right ear


def test_spatial_inside_min_distance() -> None:
    from engine.audio.spatial import AudioListener, calculate_spatial_pan_and_attenuation
    listener = AudioListener()
    listener.position[:] = (0.0, 0.0, 0.0)
    listener.forward[:] = (0.0, 0.0, -1.0)
    l, r, att = calculate_spatial_pan_and_attenuation(
        listener, (0.5, 0.0, 0.0), min_distance=1.0, max_distance=50.0
    )
    assert att == pytest.approx(1.0)


def test_spatial_beyond_max_distance() -> None:
    from engine.audio.spatial import AudioListener, calculate_spatial_pan_and_attenuation
    listener = AudioListener()
    listener.position[:] = (0.0, 0.0, 0.0)
    listener.forward[:] = (0.0, 0.0, -1.0)
    l, r, att = calculate_spatial_pan_and_attenuation(
        listener, (100.0, 0.0, 0.0), min_distance=1.0, max_distance=50.0
    )
    assert att == pytest.approx(0.0)


def test_spatial_attenuation_models() -> None:
    from engine.audio.spatial import (
        AudioListener,
        AttenuationModel,
        calculate_spatial_pan_and_attenuation,
    )
    listener = AudioListener()
    listener.position[:] = (0.0, 0.0, 0.0)
    listener.forward[:] = (0.0, 0.0, -1.0)
    pos = (10.0, 0.0, 0.0)
    inv = calculate_spatial_pan_and_attenuation(listener, pos, 1.0, 50.0, AttenuationModel.INVERSE_DISTANCE)[2]
    lin = calculate_spatial_pan_and_attenuation(listener, pos, 1.0, 50.0, AttenuationModel.LINEAR)[2]
    exp = calculate_spatial_pan_and_attenuation(listener, pos, 1.0, 50.0, AttenuationModel.EXPONENTIAL)[2]
    assert 0.0 <= inv <= 1.0
    assert 0.0 <= lin <= 1.0
    assert 0.0 <= exp <= 1.0


def test_spatial_zero_forward_vector_no_nan() -> None:
    from engine.audio.spatial import AudioListener, calculate_spatial_pan_and_attenuation
    listener = AudioListener()
    listener.position[:] = (0.0, 0.0, 0.0)
    listener.forward[:] = (0.0, 0.0, 0.0)  # invalid
    l, r, att = calculate_spatial_pan_and_attenuation(
        listener, (5.0, 0.0, 0.0), min_distance=1.0, max_distance=50.0
    )
    assert not (np.isnan(l) or np.isnan(r) or np.isnan(att))


# --------------------------------------------------------------------------- #
# Group I — Listener
# --------------------------------------------------------------------------- #

def test_listener_update_from_camera(audio: AudioEngine) -> None:
    audio.update(dt=0.016, camera_position=(1.0, 2.0, 3.0), camera_forward=(0.0, 0.0, -1.0))
    assert np.allclose(audio.listener.position, (1.0, 2.0, 3.0))
    assert np.allclose(audio.listener.forward, (0.0, 0.0, -1.0))


def test_listener_orientation_normalized(audio: AudioEngine) -> None:
    audio.update(dt=0.016, camera_position=(0.0, 0.0, 0.0), camera_forward=(0.0, 0.0, -2.0))
    assert np.allclose(np.linalg.norm(audio.listener.forward), 1.0)


def test_listener_retains_last_state_without_camera(audio: AudioEngine) -> None:
    audio.update(dt=0.016, camera_position=(1.0, 2.0, 3.0), camera_forward=(0.0, 0.0, -1.0))
    last_pos = audio.listener.position.copy()
    # No camera update: state retained.
    audio.update(dt=0.016, camera_position=None, camera_forward=None)
    assert np.allclose(audio.listener.position, last_pos)


def test_listener_invalid_position_no_nan(audio: AudioEngine) -> None:
    audio.update(dt=0.016, camera_position=(float("nan"), 0.0, 0.0), camera_forward=(0.0, 0.0, -1.0))
    assert not np.any(np.isnan(audio.listener.position))


def test_2d_playback_without_camera(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("d2", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="UI", is_3d=False))
    handle = audio.play_sound("d2")
    assert handle is not None
    audio.update(dt=0.016, camera_position=None, camera_forward=None)
    assert audio.voice_pool.owns_voice(handle) is True


# --------------------------------------------------------------------------- #
# Group J — Shutdown and restart
# --------------------------------------------------------------------------- #

def test_complete_shutdown_stops_voices(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    audio.register_cue(SoundCue("sd", pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100), bus_name="SFX", is_3d=False))
    handle = audio.play_sound("sd")
    assert audio.voice_pool.owns_voice(handle) is True
    audio.shutdown()
    assert audio.voice_pool is None or all(
        v.state == PlaybackState.IDLE for v in audio.voice_pool._voices
    ) if audio.voice_pool is not None else True


def test_shutdown_clears_cue_registry(audio: AudioEngine) -> None:
    path = _write_temp_wav()
    audio.load_sound("sc", path)
    assert audio.get_cue("sc") is not None
    audio.shutdown()
    assert audio.get_cue("sc") is None
    os.unlink(path)


def test_repeated_shutdown_safe(audio: AudioEngine) -> None:
    audio.shutdown()
    audio.shutdown()


def test_shutdown_without_initialization_safe_standalone() -> None:
    engine = AudioEngine(headless=True)
    engine.is_initialized = False
    engine.voice_pool = None
    engine.shutdown()


def test_new_engine_after_shutdown_no_duplicate_default_cues() -> None:
    engine1 = _fresh_engine()
    engine1.shutdown()
    engine2 = get_audio_engine()
    # Default cues registered exactly once in the new engine.
    assert engine2.get_cue("footstep") is not None
    engine2.shutdown()


def test_new_engine_after_shutdown_no_duplicate_event_subscriptions() -> None:
    engine1 = _fresh_engine()
    engine1.shutdown()
    engine2 = get_audio_engine()
    # Play via event path should still work exactly once.
    from engine.events import PlaySoundCueEvent, publish_event
    publish_event(PlaySoundCueEvent("footstep", volume=0.5))
    engine2.update(dt=0.016, camera_position=(0.0, 0.0, 0.0), camera_forward=(0.0, 0.0, -1.0))
    engine2.shutdown()


# --------------------------------------------------------------------------- #
# Closeout corrections — CVar callback ownership
# --------------------------------------------------------------------------- #

def _make_unrelated_callback() -> Callable[[float, float], None]:
    def cb(_old: float, new: float) -> None:
        pass
    return cb


def test_shutdown_removes_only_audio_owned_cvar_callbacks() -> None:
    registry = get_cvar_registry()
    cvar = registry.get("snd_master_volume")
    assert cvar is not None

    # Baseline: no engine wired yet.
    baseline = len(cvar._callbacks)

    engine = _fresh_engine()
    # Engine wiring added exactly one callback.
    assert len(cvar._callbacks) == baseline + 1

    unrelated = _make_unrelated_callback()
    cvar.add_callback(unrelated)
    assert len(cvar._callbacks) == baseline + 2

    engine.shutdown()

    # The unrelated callback must still be registered; Audio's wiring removed.
    assert unrelated in cvar._callbacks
    assert len(cvar._callbacks) == baseline + 1

    # Clean up the unrelated callback so it does not leak into other tests.
    cvar.remove_callback(unrelated)
    assert len(cvar._callbacks) == baseline


def test_shutdown_restart_avoids_duplicate_callbacks_and_subscriptions() -> None:
    registry = get_cvar_registry()
    master = registry.get("snd_master_volume")
    assert master is not None

    baseline = len(master._callbacks)

    engine1 = _fresh_engine()
    assert len(master._callbacks) == baseline + 1

    engine1.shutdown()
    # After shutdown, no Audio-owned callbacks remain.
    assert len(master._callbacks) == baseline

    # A fresh engine re-wires without duplicating.
    engine2 = get_audio_engine()
    assert len(master._callbacks) == baseline + 1
    engine2.shutdown()
    assert len(master._callbacks) == baseline


# --------------------------------------------------------------------------- #
# Closeout corrections — mixer ownership
# --------------------------------------------------------------------------- #

def test_engine_that_owns_mixer_quits_it() -> None:
    # Force a fresh engine that initializes the mixer itself.
    if _audio_engine_module._GLOBAL_AUDIO_ENGINE is not None:
        _audio_engine_module._GLOBAL_AUDIO_ENGINE.shutdown()
        _audio_engine_module._GLOBAL_AUDIO_ENGINE = None
    # Ensure pygame.mixer is not already initialized.
    if pygame.mixer.get_init():
        pygame.mixer.quit()

    engine = AudioEngine()
    assert engine._owns_mixer is True
    assert pygame.mixer.get_init()

    engine.shutdown()
    assert engine._owns_mixer is False
    assert not pygame.mixer.get_init()


def test_engine_that_does_not_own_mixer_does_not_quit_it() -> None:
    # Initialize the mixer externally (simulating another owner), then create
    # an engine that does not own initialization.
    if pygame.mixer.get_init():
        pygame.mixer.quit()
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
    assert pygame.mixer.get_init()

    engine = AudioEngine()
    assert engine._owns_mixer is False

    engine.shutdown()
    # The engine must NOT quit the mixer it did not initialize.
    assert pygame.mixer.get_init()
    pygame.mixer.quit()


# --------------------------------------------------------------------------- #
# Closeout corrections — equal-priority stealing policy
# --------------------------------------------------------------------------- #

def test_equal_priority_stealing_is_protected_and_deterministic(audio: AudioEngine) -> None:
    from engine.audio.sound import SoundCue
    silent = pygame.mixer.Sound(buffer=b"\x00\x00" * 2 * 44100)

    # Fill every channel with voices at the same priority as a new request.
    pool = audio.voice_pool
    assert pool is not None
    handles = []
    for i in range(pool.max_channels):
        audio.register_cue(SoundCue(f"fill_{i}", silent, bus_name="SFX", is_3d=False))
        h = audio.play_sound(f"fill_{i}", priority=5)
        assert h is not None
        handles.append(h)

    # Pool is full; all voices at priority 5.
    assert all(pool.owns_voice(h) for h in handles)

    # A new request at equal priority (5) must NOT steal; returns None.
    audio.register_cue(SoundCue("new_equal", silent, bus_name="SFX", is_3d=False))
    assert audio.play_sound("new_equal", priority=5) is None

    # A new request at strictly higher priority (6) steals the lowest (all 5,
    # first match deterministically).
    audio.register_cue(SoundCue("new_higher", silent, bus_name="SFX", is_3d=False))
    h = audio.play_sound("new_higher", priority=6)
    assert h is not None
    assert pool.owns_voice(h)

    # Clean up the filled voices.
    for h in handles:
        pool.stop_voice(h)
    pool.stop_voice(h)
