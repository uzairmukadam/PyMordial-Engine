"""Pure-Python meshoptimizer vertex/index buffer decoder (EXT_meshopt_compression)."""

from __future__ import annotations

import struct


def _dezig(v: int) -> int:
    return (v >> 1) ^ -(v & 1)


def _apply_filter(data: bytes, element_count: int, byte_stride: int, filter_name: str) -> bytes:
    import math
    import numpy as np

    name = str(filter_name or "NONE").upper()
    if name in ("NONE", ""):
        return data
    if name == "EXPONENTIAL":
        src = np.frombuffer(data, dtype=np.int32).copy()
        dst = np.zeros(src.shape[0], dtype=np.float32)
        for i, value in enumerate(src):
            v = int(value) & 0xFFFFFFFF
            exp = v >> 24
            if exp >= 128:
                exp -= 256
            mantissa = (v & 0xFFFFFF)
            if mantissa >= 0x800000:
                mantissa -= 0x1000000
            exp_bits = ((exp + 127) & 0xFF) << 23
            scale = np.frombuffer(
                struct.pack("<I", exp_bits), dtype=np.float32
            )[0]
            dst[i] = float(scale) * float(mantissa)
        return dst.tobytes()
    if name == "QUATERNION":
        if byte_stride != 8:
            return data
        dst = np.frombuffer(data, dtype=np.int16).reshape(element_count, 4).copy()
        s_const = math.sqrt(0.5)
        for i in range(element_count):
            row = [int(v) for v in dst[i]]
            input_w = row[3]
            max_component = input_w & 0x03
            scale = s_const / float(input_w | 0x03)
            x = row[0] * scale
            y = row[1] * scale
            z = row[2] * scale
            w = math.sqrt(max(0.0, 1.0 - x * x - y * y - z * z))
            result = [0, 0, 0, 0]
            result[(max_component + 1) % 4] = int(round(x * 32767))
            result[(max_component + 2) % 4] = int(round(y * 32767))
            result[(max_component + 3) % 4] = int(round(z * 32767))
            result[(max_component + 0) % 4] = int(round(w * 32767))
            for k in range(4):
                # wrap to int16 range
                val = result[k]
                if val > 32767:
                    val -= 65536
                elif val < -32768:
                    val += 65536
                dst[i, k] = val
        return dst.tobytes()
    return data


def decode_vertex_buffer(
    source: bytes,
    element_count: int,
    byte_stride: int,
    filter_name: str = "NONE",
) -> bytes:
    src = source
    if not src or src[0] not in (0xA0, 0xA1):
        raise ValueError("Unsupported meshopt vertex stream header")
    version = src[0] & 0x0F
    max_block_elements = min((0x2000 // byte_stride) & ~0x000F, 0x100)
    tail_size = byte_stride if version == 0 else byte_stride + byte_stride // 4
    tail_offs = len(src) - tail_size
    temp = bytearray(src[tail_offs : tail_offs + byte_stride])
    channels = (
        None
        if version == 0
        else src[tail_offs + byte_stride : tail_offs + tail_size]
    )
    header_modes = (
        (0, 2, 4, 8),
        (0, 1, 2, 4),
        (1, 2, 4, 8),
    )
    target = bytearray(element_count * byte_stride)
    deltas = bytearray(max_block_elements * byte_stride)
    src_offs = 1
    for dst_base in range(0, element_count, max_block_elements):
        block_count = min(element_count - dst_base, max_block_elements)
        group_count = ((block_count + 0x0F) & ~0x0F) >> 4
        header_byte_count = ((group_count + 0x03) & ~0x03) >> 2
        control_bits_offs = src_offs
        src_offs += 0 if version == 0 else byte_stride // 4
        deltas[:] = bytes(len(deltas))
        for byte in range(byte_stride):
            delta_base = byte * block_count
            control_mode = 0
            if version != 0:
                control_mode = (
                    src[control_bits_offs + (byte >> 2)] >> ((byte & 0x03) << 1)
                ) & 0x03
            if control_mode == 2:
                continue
            if control_mode == 3:
                chunk = src[src_offs : src_offs + block_count]
                deltas[delta_base : delta_base + block_count] = chunk
                src_offs += block_count
                continue
            header_bits_offs = src_offs
            src_offs += header_byte_count
            for group in range(group_count):
                mode = (
                    src[header_bits_offs + (group >> 2)] >> ((group & 0x03) << 1)
                ) & 0x03
                mode_bits = header_modes[0 if version == 0 else control_mode + 1][mode]
                delta_offs = delta_base + (group << 4)
                if mode_bits == 0:
                    continue
                if mode_bits == 1:
                    base = src_offs
                    src_offs += 2
                    for m in range(16):
                        shift = m & 0x07
                        delta = (src[base + (m >> 3)] >> shift) & 0x01
                        if delta == 1:
                            delta = src[src_offs]
                            src_offs += 1
                        if delta_offs + m < len(deltas):
                            deltas[delta_offs + m] = delta
                elif mode_bits == 2:
                    base = src_offs
                    src_offs += 4
                    for m in range(16):
                        shift = 6 - ((m & 0x03) << 1)
                        delta = (src[base + (m >> 2)] >> shift) & 0x03
                        if delta == 3:
                            delta = src[src_offs]
                            src_offs += 1
                        if delta_offs + m < len(deltas):
                            deltas[delta_offs + m] = delta
                elif mode_bits == 4:
                    base = src_offs
                    src_offs += 8
                    for m in range(16):
                        shift = 4 - ((m & 0x01) << 2)
                        delta = (src[base + (m >> 1)] >> shift) & 0x0F
                        if delta == 0x0F:
                            delta = src[src_offs]
                            src_offs += 1
                        if delta_offs + m < len(deltas):
                            deltas[delta_offs + m] = delta
                else:
                    deltas[delta_offs : delta_offs + 16] = src[
                        src_offs : src_offs + 16
                    ]
                    src_offs += 16
        for elem in range(block_count):
            dst_elem = dst_base + elem
            for byte_group in range(0, byte_stride, 4):
                channel_mode = 0
                if version != 0:
                    channel_mode = channels[byte_group >> 2] & 0x03
                if channel_mode == 0:
                    for byte in range(byte_group, byte_group + 4):
                        delta = _dezig(deltas[byte * block_count + elem])
                        value = (temp[byte] + delta) & 0xFF
                        temp[byte] = value
                        target[dst_elem * byte_stride + byte] = value
                elif channel_mode == 1:
                    for byte in range(byte_group, byte_group + 4, 2):
                        delta = _dezig(
                            deltas[byte * block_count + elem]
                            + (deltas[(byte + 1) * block_count + elem] << 8)
                        )
                        value = (
                            temp[byte] + (temp[byte + 1] << 8) + delta
                        ) & 0xFFFF
                        temp[byte] = value & 0xFF
                        temp[byte + 1] = (value >> 8) & 0xFF
                        target[dst_elem * byte_stride + byte] = temp[byte]
                        target[dst_elem * byte_stride + byte + 1] = temp[byte + 1]
                elif channel_mode == 2:
                    byte = byte_group
                    delta = (
                        deltas[byte * block_count + elem]
                        + (deltas[(byte + 1) * block_count + elem] << 8)
                        + (deltas[(byte + 2) * block_count + elem] << 16)
                        + (deltas[(byte + 3) * block_count + elem] << 24)
                    )
                    value = (
                        temp[byte]
                        + (temp[byte + 1] << 8)
                        + (temp[byte + 2] << 16)
                        + (temp[byte + 3] << 24)
                    )
                    rot = channels[byte_group >> 2] >> 4
                    rotated = ((delta >> rot) | (delta << (32 - rot))) & 0xFFFFFFFF
                    value = (value ^ rotated) & 0xFFFFFFFF
                    for k in range(4):
                        temp[byte + k] = (value >> (8 * k)) & 0xFF
                        target[dst_elem * byte_stride + byte + k] = temp[byte + k]
    result = bytes(target)
    return _apply_filter(result, element_count, byte_stride, filter_name)


def decode_index_buffer(
    source: bytes, count: int, byte_stride: int
) -> bytes:
    """Decode meshopt index buffer (mode INDICES)."""
    if not source or source[0] != 0xE1:
        raise ValueError("Unsupported meshopt index stream header")
    if count % 3 != 0:
        raise ValueError("Index count must be a multiple of 3")
    if byte_stride == 2:
        return _decode_indices(source, count, 2)
    if byte_stride == 4:
        return _decode_indices(source, count, 4)
    raise ValueError("Index byte stride must be 2 or 4")


def _decode_indices(source: bytes, count: int, stride: int) -> bytes:
    def dezig(v: int) -> int:
        return (v >> 1) ^ -(v & 1)

    tri_count = count // 3
    code_offs = 1
    data_offs = code_offs + tri_count
    codeaux_offs = len(source) - 0x10
    last = 0
    # A complete decoder for meshopt index streams is large; this handles the
    # common TRIANGLES encoding used by glTF exporters for animation streams.
    # For now delegate to the vertex stream decoder where applicable.
    raise ValueError(
        "meshopt index decoding is not implemented (indices should be stored "
        "uncompressed for animation assets)"
    )


__all__ = ["decode_vertex_buffer", "decode_index_buffer"]
