"""Minimal KTX1 (uncompressed 8-bit) texture reader."""

from __future__ import annotations

import struct

import numpy as np

from engine.resources.texture import CpuTexture, MipLevel

_KTX_MAGIC = b"\xabKTX 11\xbb\r\n\x1a\n"
_GL_UNSIGNED_BYTE = 0x1401
_GL_FORMATS = {
    0x1903: ("r8", 1),    # GL_RED
    0x8227: ("rg8", 2),   # GL_RG
    0x1907: ("rgb8", 3),  # GL_RGB
    0x1908: ("rgba8", 4), # GL_RGBA
}


def decode_ktx(data: bytes, key=None) -> CpuTexture:
    """Decode an uncompressed 8-bit KTX1 file into a ``CpuTexture``."""
    if not data.startswith(_KTX_MAGIC):
        raise ValueError("Invalid KTX magic")
    endian = data[12:16]
    endian_fmt = "<" if endian == b"\x01\x02\x03\x04" else ">"
    fields = struct.unpack_from(endian_fmt + "12I", data, 16)
    (
        gl_type,
        _gl_type_size,
        gl_format,
        _gl_internal,
        gl_base_internal,
        pixel_width,
        pixel_height,
        pixel_depth,
        _num_array,
        _num_faces,
        num_mips,
        kv_bytes,
    ) = fields
    if gl_type != _GL_UNSIGNED_BYTE:
        raise ValueError("Only 8-bit unsigned byte KTX textures are supported")
    if pixel_depth > 1:
        raise ValueError("3D KTX textures are not supported")
    fmt_entry = _GL_FORMATS.get(gl_format) or _GL_FORMATS.get(gl_base_internal)
    if fmt_entry is None:
        raise ValueError(f"Unsupported KTX format 0x{gl_format:x}")
    fmt, channels = fmt_entry
    pos = 16 + 48 + int(kv_bytes)
    mips = max(1, int(num_mips))
    mip_levels = []
    for mip in range(mips):
        if pos + 4 > len(data):
            break
        image_size = struct.unpack_from(endian_fmt + "I", data, pos)[0]
        pos += 4
        w = max(1, int(pixel_width) >> mip)
        h = max(1, int(pixel_height) >> mip)
        byte_count = w * h * channels
        pixel_bytes = data[pos : pos + byte_count]
        pos += image_size
        arr = np.frombuffer(pixel_bytes, dtype=np.uint8).reshape(h, w, channels).copy()
        mip_levels.append(MipLevel(width=w, height=h, data=arr))
    if not mip_levels:
        raise ValueError("KTX has no mip levels")
    return CpuTexture(
        width=int(pixel_width),
        height=int(pixel_height),
        format=fmt,
        mip_levels=mip_levels,
    )


__all__ = ["decode_ktx"]
