"""Minimal CPU texture binary format for round-trip fixtures.

A small, explicitly versioned format used to prove loader registration,
sync/async load, cache deduplication, unload, and error handling.

Format (little-endian):
  Header: 4s magic "PMCT" + I version + I width + I height
          + H format_len + format_bytes + I mip_count
  Per mip: I width + I height + I byte_length + pixel_bytes
"""

from __future__ import annotations

import struct
from typing import Optional

import numpy as np

from engine.resources.texture import CpuTexture, MipLevel

CPU_TEXTURE_MAGIC = b"PMCT"
CPU_TEXTURE_VERSION = 1


def serialize_texture(texture: CpuTexture) -> bytes:
    """Serialize a CpuTexture into the CPU texture binary format."""
    fmt_bytes = texture.format.encode("utf-8")
    parts = [
        struct.pack(
            "<4sIIIHI",
            CPU_TEXTURE_MAGIC,
            CPU_TEXTURE_VERSION,
            texture.width,
            texture.height,
            len(fmt_bytes),
            len(texture.mip_levels),
        ),
        fmt_bytes,
    ]
    for mip in texture.mip_levels:
        data = np.ascontiguousarray(mip.data, dtype=np.uint8)
        parts.append(struct.pack("<III", mip.width, mip.height, len(data)))
        parts.append(data.tobytes())
    return b"".join(parts)


def deserialize_texture(data: bytes | memoryview, key) -> CpuTexture:
    """Deserialize a CPU texture binary buffer into a CpuTexture."""
    if not isinstance(data, memoryview):
        mv = memoryview(data)
    else:
        mv = data

    if len(mv) < 20:
        raise ValueError("CPU texture data smaller than minimum header")

    magic, version, width, height, fmt_len, mip_count = struct.unpack("<4sIIIHI", mv[:20])
    if magic != CPU_TEXTURE_MAGIC:
        raise ValueError(f"Invalid CPU texture magic: {magic!r}")
    if version != CPU_TEXTURE_VERSION:
        raise ValueError(f"Unsupported CPU texture version: {version}")

    pos = 20
    if pos + fmt_len > len(mv):
        raise ValueError("Truncated CPU texture format string")
    fmt = mv[pos : pos + fmt_len].decode("utf-8")
    pos += fmt_len

    mip_levels = []
    for i in range(mip_count):
        if pos + 12 > len(mv):
            raise ValueError(f"Truncated CPU texture mip {i} descriptor")
        mip_w, mip_h, byte_len = struct.unpack("<III", mv[pos : pos + 12])
        pos += 12
        if pos + byte_len > len(mv):
            raise ValueError(f"Truncated CPU texture mip {i} pixel data")
        raw = mv[pos : pos + byte_len]
        pos += byte_len
        # Determine channels from byte length and dimensions
        channels = len(fmt)
        if mip_w * mip_h * channels != byte_len:
            # Try common channel counts
            for c in (1, 2, 3, 4):
                if mip_w * mip_h * c == byte_len:
                    channels = c
                    break
            else:
                raise ValueError(f"Cannot determine channel count for mip {i}")
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(mip_h, mip_w, channels)
        mip_levels.append(MipLevel(width=mip_w, height=mip_h, data=np.array(arr, copy=True)))

    return CpuTexture(width=width, height=height, format=fmt, mip_levels=mip_levels)


def build_cpu_texture(
    width: int,
    height: int,
    pixels: np.ndarray,
    format: str = "rgba8",
) -> CpuTexture:
    """Build a CpuTexture from a (h, w, channels) uint8 array."""
    pixels = np.asarray(pixels, dtype=np.uint8)
    if pixels.ndim == 2:
        pixels = pixels[:, :, None]
    return CpuTexture(
        width=width,
        height=height,
        format=format,
        mip_levels=[MipLevel(width=width, height=height, data=np.array(pixels, copy=True))],
    )


__all__ = [
    "CPU_TEXTURE_MAGIC",
    "CPU_TEXTURE_VERSION",
    "serialize_texture",
    "deserialize_texture",
    "build_cpu_texture",
]
