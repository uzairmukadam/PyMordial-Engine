"""Phase 5 asset importer tests (glTF, PNG, WAV/OGG)."""

import base64
import json
import struct
import wave
import zlib
from types import SimpleNamespace

import numpy as np

import engine
from engine.resources.gltf import load_gltf
from engine.resources.png import decode_png
from engine.resources.audio_format import load_audio


def _minimal_gltf_bytes() -> bytes:
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
    indices = np.array([0, 1, 2], dtype=np.uint16)
    blob = positions.tobytes() + indices.tobytes()
    uri = "data:application/octet-stream;base64," + base64.b64encode(blob).decode()
    gltf = {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": uri, "byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": positions.nbytes},
            {"buffer": 0, "byteOffset": positions.nbytes, "byteLength": indices.nbytes},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
    }
    return json.dumps(gltf).encode("utf-8")


def _png_chunk(ctype: bytes, data: bytes) -> bytes:
    return (
        struct.pack(">I", len(data))
        + ctype
        + data
        + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)
    )


def _minimal_png_bytes() -> bytes:
    # 1x1 RGBA red pixel.
    raw = bytes([0, 255, 0, 0, 255])
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw))
        + _png_chunk(b"IEND", b"")
    )


def _minimal_wav_bytes() -> bytes:
    import io

    sample_rate = 8000
    t = np.linspace(0, 0.05, int(sample_rate * 0.05), False)
    samples = (np.sin(2 * np.pi * 440 * t) * 5000).astype(np.int16)
    buf = io.BytesIO()
    w = wave.open(buf, "wb")
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(sample_rate)
    w.writeframes(samples.tobytes())
    w.close()
    return buf.getvalue()


def test_gltf_importer_builds_cpu_mesh():
    mesh = load_gltf(_minimal_gltf_bytes())
    assert mesh.vertex_count == 3
    assert mesh.index_count == 3
    assert mesh.bounds is not None


def test_png_decoder_returns_cpu_texture():
    tex = decode_png(_minimal_png_bytes())
    assert tex.width == 1 and tex.height == 1
    assert tex.format == "rgba8"
    assert tex.channels == 4
    assert tuple(tex.base.data[0, 0]) == (255, 0, 0, 255)


def test_audio_loader_accepts_wav_and_ogg():
    wav = load_audio(_minimal_wav_bytes(), SimpleNamespace(path="sound.wav"))
    assert wav.format == "wav"
    assert isinstance(wav.source, bytes)

    ogg = load_audio(b"OggS" + b"\x00" * 32, SimpleNamespace(path="music.ogg"))
    assert ogg.format == "ogg"


def test_ktx_reader_decodes_rgba8():
    from engine.resources.ktx import decode_ktx

    header = b"\xabKTX 11\xbb\r\n\x1a\n" + b"\x01\x02\x03\x04"
    fields = [
        0x1401,  # glType UNSIGNED_BYTE
        1, 0x1908, 0x8058, 0x1908,  # format/internal
        1, 1, 0, 0, 1, 1, 0,  # w,h,depth,array,faces,mips,kv
    ]
    data = header + struct.pack("<12I", *fields)
    data += struct.pack("<I", 4) + bytes([10, 20, 30, 40])
    tex = decode_ktx(data)
    assert tex.width == 1 and tex.height == 1
    assert tex.format == "rgba8"
    assert tuple(tex.base.data[0, 0]) == (10, 20, 30, 40)


def test_pak_writer_roundtrip_and_cook_directory(tmp_path):
    from engine.resources.pak import PakReader, PakWriter, cook_directory

    src = tmp_path / "src"
    (src / "sub").mkdir(parents=True)
    (src / "sub" / "x.txt").write_bytes(b"hello pak " * 200)
    (src / "y.txt").write_bytes(b"data")

    out = tmp_path / "cooked.pak"
    cook_directory(src, out)

    with PakReader(out) as reader:
        assert reader.read("sub/x.txt") == b"hello pak " * 200
        assert reader.read("y.txt") == b"data"


def test_registered_loaders_resolve_through_resource_manager(tmp_path):
    asset_dir = tmp_path / "assets"
    asset_dir.mkdir()
    (asset_dir / "tri.gltf").write_bytes(_minimal_gltf_bytes())
    (asset_dir / "pix.png").write_bytes(_minimal_png_bytes())

    app = engine.Application(engine.AppConfig(name="importer-test", headless=True))
    try:
        app.resources.mount_directory("assets", str(asset_dir))
        mesh = app.resources.load(engine.ResourceKey("gltf", "assets/tri.gltf"))
        assert mesh.vertex_count == 3
        tex = app.resources.load(engine.ResourceKey("png", "assets/pix.png"))
        assert tex.width == 1
    finally:
        app.shutdown()
