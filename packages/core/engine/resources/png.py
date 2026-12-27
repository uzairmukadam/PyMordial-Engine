"""PNG texture decoder (8-bit, non-interlaced)."""

from __future__ import annotations

import struct
import zlib

import numpy as np

from engine.resources.texture import CpuTexture, MipLevel

_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _unfilter(raw: bytes, width: int, height: int, channels: int) -> np.ndarray:
    stride = width * channels
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.int32)
    offset = 0
    for y in range(height):
        filter_type = raw[offset]
        offset += 1
        line = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=offset).astype(np.int32).copy()
        offset += stride
        if filter_type == 0:
            recon = line
        elif filter_type == 1:
            recon = line.copy()
            for i in range(channels, stride):
                recon[i] = (recon[i] + recon[i - channels]) & 0xFF
        elif filter_type == 2:
            recon = (line + prev) & 0xFF
        elif filter_type == 3:
            recon = line.copy()
            for i in range(stride):
                left = recon[i - channels] if i >= channels else 0
                recon[i] = (recon[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif filter_type == 4:
            recon = line.copy()
            for i in range(stride):
                a = recon[i - channels] if i >= channels else 0
                b = prev[i]
                c = prev[i - channels] if i >= channels else 0
                recon[i] = (recon[i] + _paeth(a, b, c)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type {filter_type}")
        out[y] = recon.astype(np.uint8)
        prev = recon
    return out


def decode_png(data: bytes, key=None) -> CpuTexture:
    """Decode an 8-bit RGB/RGBA/grayscale PNG into a ``CpuTexture``."""
    if not data.startswith(_PNG_SIG):
        raise ValueError("Invalid PNG signature")
    pos = 8
    width = height = color_type = None
    idat = bytearray()
    while pos + 8 <= len(data):
        length = struct.unpack_from(">I", data, pos)[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(
                ">IIBBBBB", chunk
            )
            if bit_depth != 8:
                raise ValueError("Only 8-bit PNG images are supported")
            if interlace != 0:
                raise ValueError("Interlaced PNG images are not supported")
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break
    if width is None or height is None or color_type is None:
        raise ValueError("PNG missing IHDR")
    channels = {0: 1, 2: 3, 4: 2, 6: 4}.get(color_type)
    if channels is None:
        raise ValueError(f"Unsupported PNG color type {color_type}")
    raw = zlib.decompress(bytes(idat))
    pixels = _unfilter(raw, width, height, channels)
    array = pixels.reshape(height, width, channels)
    fmt = {1: "r8", 2: "rg8", 3: "rgb8", 4: "rgba8"}[channels]
    return CpuTexture(
        width=width,
        height=height,
        format=fmt,
        mip_levels=[MipLevel(width=width, height=height, data=np.ascontiguousarray(array))],
    )


__all__ = ["decode_png"]
