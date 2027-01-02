"""Minimal glTF 2.0 / GLB mesh importer.

Supports JSON glTF with embedded data-URI buffers and binary GLB containers.
Imports POSITION / NORMAL / TEXCOORD_0 and indices into a CpuMesh.
"""

from __future__ import annotations

import base64
import json
import struct
from typing import Optional

import numpy as np

from engine.resources.mesh import CpuMesh
from engine.resources.mesh_format import build_cpu_mesh

_COMPONENT_DTYPES = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNTS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}


def _load_glb(data: bytes):
    magic, version, _length = struct.unpack_from("<4sII", data, 0)
    if magic != b"glTF":
        raise ValueError("Invalid GLB magic")
    offset = 12
    json_chunk = None
    bin_chunk = None
    while offset + 8 <= len(data):
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == 0x4E4F534A:  # JSON
            json_chunk = chunk
        elif chunk_type == 0x004E4942:  # BIN
            bin_chunk = chunk
    if json_chunk is None:
        raise ValueError("GLB has no JSON chunk")
    return json.loads(json_chunk.decode("utf-8")), bin_chunk


def _buffer_bytes(gltf: dict, index: int, bin_chunk: Optional[bytes]) -> bytes:
    buffers = gltf.get("buffers", [])
    if index >= len(buffers):
        raise ValueError("glTF buffer index out of range")
    buffer = buffers[index]
    uri = buffer.get("uri")
    if uri is None:
        if index == 0 and bin_chunk is not None:
            return bin_chunk
        raise ValueError("glTF buffer has no data")
    if uri.startswith("data:"):
        _, _, payload = uri.partition(",")
        return base64.b64decode(payload)
    raise ValueError("External glTF buffers are not supported")


def _read_accessor(gltf: dict, accessor_index: int, bin_chunk: Optional[bytes]) -> np.ndarray:
    accessors = gltf.get("accessors", [])
    views = gltf.get("bufferViews", [])
    acc = accessors[accessor_index]
    view = views[acc["bufferView"]]
    dtype = np.dtype(_COMPONENT_DTYPES[acc["componentType"]])
    type_count = _TYPE_COUNTS[acc["type"]]
    count = int(acc["count"])
    ext = (view.get("extensions") or {}).get("EXT_meshopt_compression")
    if ext is not None:
        from engine.resources.meshopt import decode_index_buffer, decode_vertex_buffer

        raw = _buffer_bytes(gltf, int(ext.get("buffer", 0)), bin_chunk)
        start = int(ext.get("byteOffset", 0))
        length = int(ext.get("byteLength", max(0, len(raw) - start)))
        compressed = raw[start : start + length]
        mode = str(ext.get("mode", "ATTRIBUTES")).upper()
        byte_stride = int(ext.get("byteStride", dtype.itemsize * type_count))
        if mode == "ATTRIBUTES":
            buffer = decode_vertex_buffer(
                compressed,
                int(ext.get("count", count)),
                byte_stride,
                filter_name=str(ext.get("filter", "NONE")),
            )
        elif mode == "INDICES":
            buffer = decode_index_buffer(
                compressed, int(ext.get("count", count)), byte_stride
            )
        else:
            raise ValueError(f"Unsupported meshopt compression mode '{mode}'")
        offset = int(acc.get("byteOffset", 0))
        stride = byte_stride
        if stride == dtype.itemsize * type_count:
            arr = np.frombuffer(
                buffer, dtype=dtype, count=count * type_count, offset=offset
            )
            if type_count > 1:
                arr = arr.reshape(count, type_count)
        else:
            arr = np.zeros((count, type_count), dtype=dtype)
            for i in range(count):
                row_start = offset + i * stride
                arr[i] = np.frombuffer(
                    buffer, dtype=dtype, count=type_count, offset=row_start
                )
            if type_count == 1:
                arr = arr.reshape(count)
        arr = np.array(arr, copy=True)
        return _normalize_accessor(arr, acc)
    buffer = _buffer_bytes(gltf, view.get("buffer", 0), bin_chunk)
    offset = int(view.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    stride = int(view.get("byteStride", 0)) or dtype.itemsize * type_count
    if stride == dtype.itemsize * type_count:
        arr = np.frombuffer(buffer, dtype=dtype, count=count * type_count, offset=offset)
        if type_count > 1:
            arr = arr.reshape(count, type_count)
    else:
        arr = np.zeros((count, type_count), dtype=dtype)
        for i in range(count):
            start = offset + i * stride
            arr[i] = np.frombuffer(buffer, dtype=dtype, count=type_count, offset=start)
        if type_count == 1:
            arr = arr.reshape(count)
    arr = np.array(arr, copy=True)
    return _normalize_accessor(arr, acc)


def _normalize_accessor(arr: np.ndarray, acc: dict) -> np.ndarray:
    if not acc.get("normalized"):
        return arr
    component_type = int(acc.get("componentType", 5126))
    scale = {
        5120: 127.0,
        5121: 255.0,
        5122: 32767.0,
        5123: 65535.0,
    }.get(component_type)
    if scale is None:
        return arr
    return arr.astype(np.float32) / scale


def load_gltf(data: bytes, key=None) -> CpuMesh:
    """Decode a glTF/GLB byte buffer into a ``CpuMesh``."""
    if data[:4] == b"glTF":
        gltf, bin_chunk = _load_glb(data)
    else:
        gltf = json.loads(data.decode("utf-8"))
        bin_chunk = None

    meshes = gltf.get("meshes", [])
    if not meshes:
        raise ValueError("glTF contains no meshes")

    positions: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    uvs: list[np.ndarray] = []
    indices: list[np.ndarray] = []
    vertex_offset = 0
    for mesh in meshes:
        for prim in mesh.get("primitives", []):
            attributes = prim.get("attributes", {})
            if "POSITION" not in attributes:
                continue
            pos = _read_accessor(gltf, attributes["POSITION"], bin_chunk).astype(np.float32).reshape(-1, 3)
            count = len(pos)
            if "NORMAL" in attributes:
                nor = _read_accessor(gltf, attributes["NORMAL"], bin_chunk).astype(np.float32).reshape(-1, 3)
            else:
                nor = np.zeros((count, 3), dtype=np.float32)
            if "TEXCOORD_0" in attributes:
                uv = _read_accessor(gltf, attributes["TEXCOORD_0"], bin_chunk).astype(np.float32).reshape(-1, 2)
            else:
                uv = np.zeros((count, 2), dtype=np.float32)
            if len(nor) < count:
                nor = np.resize(nor, (count, 3))
            if len(uv) < count:
                uv = np.resize(uv, (count, 2))
            if "indices" in prim:
                idx = _read_accessor(gltf, prim["indices"], bin_chunk).astype(np.uint32).reshape(-1)
            else:
                idx = np.arange(count, dtype=np.uint32)
            positions.append(pos)
            normals.append(nor[:count])
            uvs.append(uv[:count])
            indices.append(idx + vertex_offset)
            vertex_offset += count

    if not positions:
        raise ValueError("glTF has no usable mesh primitives")
    return build_cpu_mesh(
        np.concatenate(positions, axis=0),
        np.concatenate(normals, axis=0),
        np.concatenate(uvs, axis=0),
        np.concatenate(indices, axis=0),
    )


__all__ = ["load_gltf"]
