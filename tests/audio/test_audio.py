"""Audio Core tests (NC-4B).

Tests the Audio API deterministically without requiring physical audio output.
Playback state transitions are observable through the is_playing() API.
"""

import numpy as np
import engine
from engine.audio import Audio, Sound, PlaybackHandle, NULL_PLAYBACK


def _make_sound() -> Sound:
    sample_rate = 44100
    duration = 0.1
    t = np.linspace(0, duration, int(sample_rate * duration), False)
    wave = np.sin(440 * 2 * np.pi * t)
    wave_stereo = np.column_stack([wave, wave]).astype(np.int16)
    return Sound(source=wave_stereo, format="wav")


def test_audio_initialization():
    audio = Audio()
    audio.start()
    assert audio.is_started() is True
    audio.shutdown()
    assert audio.is_started() is False


def test_audio_optional_unused():
    """Audio must not need to initialize when unused."""
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    assert app.audio is None
    app.start()
    app.shutdown()


def test_audio_load_and_unload_sound():
    audio = Audio()
    audio.start()
    try:
        sound = _make_sound()
        audio.load_sound(sound)
        audio.unload_sound(sound)
    finally:
        audio.shutdown()


def test_audio_play_and_stop():
    audio = Audio()
    audio.start()
    try:
        sound = _make_sound()
        audio.load_sound(sound)
        handle = audio.play(sound, volume=0.5, looping=False)
        assert handle is not NULL_PLAYBACK
        # Volume was applied (pygame quantizes to 8-bit).
        assert abs(audio.get_volume(handle) - 0.5) < 0.01
        audio.stop(handle)
        assert audio.is_playing(handle) is False
    finally:
        audio.shutdown()


def test_audio_playback_state_transitions():
    audio = Audio()
    audio.start()
    try:
        sound = _make_sound()
        audio.load_sound(sound)
        handle = audio.play(sound, looping=False)
        assert handle is not NULL_PLAYBACK
        assert audio.is_playing(handle) is True
        # Pause does not stop get_busy() in pygame; the channel remains busy.
        audio.pause(handle)
        audio.resume(handle)
        assert audio.is_playing(handle) is True
        audio.stop(handle)
        assert audio.is_playing(handle) is False
    finally:
        audio.shutdown()


def test_audio_volume():
    audio = Audio()
    audio.start()
    try:
        sound = _make_sound()
        audio.load_sound(sound)
        handle = audio.play(sound, volume=0.3)
        assert abs(audio.get_volume(handle) - 0.3) < 0.01
        audio.set_volume(handle, 0.7)
        assert abs(audio.get_volume(handle) - 0.7) < 0.01
    finally:
        audio.shutdown()


def test_audio_looping():
    audio = Audio()
    audio.start()
    try:
        sound = _make_sound()
        audio.load_sound(sound)
        handle = audio.play(sound, looping=True)
        assert handle is not NULL_PLAYBACK
        audio.set_looping(handle, False)
        audio.stop(handle)
    finally:
        audio.shutdown()


def test_audio_multiple_sounds():
    audio = Audio()
    audio.start()
    try:
        sounds = []
        handles = []
        for i in range(5):
            sound = _make_sound()
            audio.load_sound(sound)
            sounds.append(sound)
            handle = audio.play(sound, volume=0.5)
            handles.append(handle)
        assert all(h is not NULL_PLAYBACK for h in handles)
        for h in handles:
            audio.stop(h)
    finally:
        audio.shutdown()


def test_audio_listener():
    audio = Audio()
    audio.start()
    try:
        state = engine.audio.ListenerState(
            position=(1.0, 2.0, 3.0),
            forward=(0.0, 0.0, -1.0),
            up=(0.0, 1.0, 0.0),
        )
        audio.set_listener(state)
        got = audio.get_listener()
        assert got.position == (1.0, 2.0, 3.0)
        assert got.forward == (0.0, 0.0, -1.0)
        assert got.up == (0.0, 1.0, 0.0)
    finally:
        audio.shutdown()


def test_audio_update():
    audio = Audio()
    audio.start()
    try:
        audio.update(1.0 / 60.0)  # should not raise
    finally:
        audio.shutdown()


def test_audio_app_lifecycle():
    app = engine.Application(engine.AppConfig(name="test", max_frames=0))
    assert app.audio is None
    audio = app.start_audio()
    assert audio is app.audio
    app.start()
    app.step(frame_time=1.0 / 60.0)
    app.shutdown()
    assert app.audio is None


def test_audio_restart():
    app1 = engine.Application(engine.AppConfig(name="a", max_frames=0))
    app1.start_audio()
    app1.shutdown()
    app2 = engine.Application(engine.AppConfig(name="b", max_frames=0))
    app2.start_audio()
    app2.shutdown()


def test_audio_null_playback():
    audio = Audio()
    audio.start()
    try:
        # Operations on null playback are no-ops.
        audio.stop(NULL_PLAYBACK)
        audio.pause(NULL_PLAYBACK)
        audio.resume(NULL_PLAYBACK)
        assert audio.is_playing(NULL_PLAYBACK) is False
        assert audio.get_volume(NULL_PLAYBACK) == 0.0
    finally:
        audio.shutdown()
