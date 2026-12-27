"""Audio format loaders (WAV / OGG / MP3 raw containers).

The loader validates WAV containers and returns a Core ``Sound`` whose source is
the raw audio bytes and whose format hint is derived from the key path. The
mixer backend decodes the container.
"""

from __future__ import annotations

import io
import wave

from engine.audio.types import Sound

_KNOWN_FORMATS = {"wav", "ogg", "mp3", "flac"}


def load_audio(data: bytes, key=None) -> Sound:
    ext = ""
    if key is not None:
        ext = str(getattr(key, "path", "")).rsplit(".", 1)[-1].lower()
    if ext not in _KNOWN_FORMATS:
        if data[:4] == b"RIFF" and data[8:12] == b"WAVE":
            ext = "wav"
        elif data[:4] == b"OggS":
            ext = "ogg"
        elif data[:3] == b"ID3" or data[:2] in (b"\xff\xfb", b"\xff\xf3"):
            ext = "mp3"
        else:
            raise ValueError("Unrecognized audio format")
    if ext == "wav":
        try:
            with wave.open(io.BytesIO(data), "rb") as handle:
                handle.getnchannels()
        except Exception as exc:
            raise ValueError(f"Invalid WAV data: {exc}") from exc
    return Sound(source=bytes(data), format=ext)


__all__ = ["load_audio"]
