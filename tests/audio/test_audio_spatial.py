"""Phase 4 audio tests: spatial math, buses, streaming, capabilities."""

import io
import wave

import numpy as np
import pytest

from engine.audio import (
    Audio,
    ListenerState,
    Sound,
    SpatialSettings,
    compute_left_right_gains,
    compute_spatial_gain_pan,
)


def _wav_bytes() -> bytes:
    sample_rate = 44100
    t = np.linspace(0, 0.1, int(sample_rate * 0.1), False)
    samples = (np.sin(2 * np.pi * 440 * t) * 10000).astype(np.int16)
    buf = io.BytesIO()
    w = wave.open(buf, "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(sample_rate)
    w.writeframes(samples.tobytes())
    w.close()
    return buf.getvalue()


def _make_sound() -> Sound:
    sample_rate = 44100
    t = np.linspace(0, 0.1, int(sample_rate * 0.1), False)
    wave_data = np.sin(440 * 2 * np.pi * t)
    stereo = np.column_stack([wave_data, wave_data]).astype(np.int16)
    return Sound(source=stereo, format="wav")


def test_spatial_gain_and_pan_directions():
    listener = ListenerState(
        position=(0.0, 0.0, 0.0),
        forward=(0.0, 0.0, -1.0),
        up=(0.0, 1.0, 0.0),
    )
    gain, pan = compute_spatial_gain_pan(listener, (0.0, 0.0, -5.0))
    assert gain == pytest.approx(0.2)
    assert pan == pytest.approx(0.0, abs=1e-6)

    _gain_r, pan_right = compute_spatial_gain_pan(listener, (5.0, 0.0, 0.0))
    assert pan_right == pytest.approx(1.0)
    _gain_l, pan_left = compute_spatial_gain_pan(listener, (-5.0, 0.0, 0.0))
    assert pan_left == pytest.approx(-1.0)

    far_gain, _ = compute_spatial_gain_pan(listener, (0.0, 0.0, -1000.0))
    assert far_gain == 0.0


def test_spatial_attenuation_models():
    listener = ListenerState()
    linear = SpatialSettings(model="linear", min_distance=1.0, max_distance=100.0)
    gain, _ = compute_spatial_gain_pan(listener, (0.0, 0.0, -50.0), linear)
    assert gain == pytest.approx(1.0 - (50.0 - 1.0) / 99.0, abs=1e-4)

    log = SpatialSettings(model="logarithmic", min_distance=1.0, max_distance=1000.0)
    gain_log, _ = compute_spatial_gain_pan(listener, (0.0, 0.0, -10.0), log)
    assert 0.0 < gain_log < 1.0


def test_left_right_gain_balance():
    assert compute_left_right_gains(1.0, 0.0) == (1.0, 1.0)
    assert compute_left_right_gains(1.0, 1.0) == (0.0, 1.0)
    assert compute_left_right_gains(1.0, -1.0) == (1.0, 0.0)


def test_audio_capabilities_and_buses():
    audio = Audio()
    audio.start()
    try:
        caps = audio.capabilities
        assert caps.backend == "pygame.mixer"
        assert caps.spatial_mode == "stereo"
        assert caps.streaming is True
        assert isinstance(audio.available_devices(), tuple)

        audio.set_bus_volume("sfx", 0.4)
        assert audio.get_bus_volume("sfx") == pytest.approx(0.4)
        audio.set_bus_muted("sfx", True)
        assert audio.is_bus_muted("sfx") is True
        audio.set_bus_muted("sfx", False)
        assert audio.is_bus_muted("sfx") is False
    finally:
        audio.shutdown()


def test_audio_spatial_source_updates():
    audio = Audio()
    audio.start()
    try:
        sound = _make_sound()
        audio.load_sound(sound)
        handle = audio.play(
            sound,
            volume=0.8,
            position=(5.0, 0.0, 0.0),
            spatial=SpatialSettings(min_distance=1.0, max_distance=20.0),
            velocity=(0.0, 0.0, 0.0),
        )
        assert not handle.is_null
        audio.set_source_position(handle, (0.0, 0.0, -3.0))
        audio.set_source_velocity(handle, (0.0, 0.0, -1.0))
        audio.set_source_attenuation(handle, SpatialSettings(model="linear"))
        audio.set_listener(ListenerState(position=(0.0, 0.0, 0.0)))
        audio.update(1.0 / 60.0)
        assert audio.is_playing(handle) is True
        assert audio.get_volume(handle) == pytest.approx(0.8)
        audio.stop(handle)
    finally:
        audio.shutdown()


def test_audio_music_streaming_and_stop_all():
    audio = Audio()
    audio.start()
    try:
        music = Sound(source=_wav_bytes(), format="wav")
        handle = audio.play_music(music, volume=0.5, looping=True)
        assert not handle.is_null
        assert audio.is_playing(handle) is True
        audio.set_volume(handle, 0.25)
        assert audio.get_volume(handle) == pytest.approx(0.25)
        audio.pause(handle)
        audio.resume(handle)
        audio.stop_all()
        assert audio.is_playing(handle) is False
    finally:
        audio.shutdown()
