"""Reusable UI font atlas data for the Core overlay renderer."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import zlib

from engine.resources.png import decode_png

from . import font_data


@dataclass(slots=True)
class UIFont:
    """A bitmap UI font atlas with proportional advances."""

    name: str
    atlas_width: int
    atlas_height: int
    cell_width: int
    cell_height: int
    columns: int
    em_size: float
    left_pad: float
    top_pad: float
    line_height: float
    advances: tuple[float, ...]
    atlas_rgba: bytes
    first_glyph: int = 32
    last_glyph: int = 126

    def glyph_index(self, ch: str) -> int:
        code = ord(ch)
        if code < self.first_glyph or code > self.last_glyph:
            code = ord("?")
        return 1 + (code - self.first_glyph)

    def glyph_advance(self, ch: str) -> float:
        code = ord(ch)
        if code < self.first_glyph or code > self.last_glyph:
            code = ord("?")
        index = code - self.first_glyph
        if 0 <= index < len(self.advances):
            return float(self.advances[index])
        return float(self.em_size) * 0.3

    def glyph_uv(self, ch: str) -> tuple[float, float, float, float]:
        if ch == " ":
            return (0.0, 0.0, 0.0, 0.0)
        cell = self.glyph_index(ch)
        col = cell % self.columns
        row = cell // self.columns
        x0 = col * self.cell_width
        y0 = row * self.cell_height
        return (
            x0 / self.atlas_width,
            y0 / self.atlas_height,
            (x0 + self.cell_width) / self.atlas_width,
            (y0 + self.cell_height) / self.atlas_height,
        )

    def white_uv(self) -> tuple[float, float]:
        return (
            self.cell_width * 0.5 / self.atlas_width,
            self.cell_height * 0.5 / self.atlas_height,
        )

    def scale(self, font_size: float) -> float:
        return max(0.001, float(font_size) / max(0.001, float(self.em_size)))

    def line_height_px(self, font_size: float) -> float:
        return float(self.line_height) * self.scale(font_size)

    def text_width(self, text: str, font_size: float) -> float:
        scale = self.scale(font_size)
        return sum(self.glyph_advance(ch) for ch in str(text)) * scale

    @classmethod
    def from_files(cls, name: str, png_path: str | Path, metrics_path: str | Path) -> "UIFont":
        png_file = Path(png_path)
        metrics_file = Path(metrics_path)
        cpu = decode_png(png_file.read_bytes())
        channels = cpu.channels
        data = cpu.base.data
        if channels == 4:
            atlas_rgba = data.tobytes()
        elif channels == 3:
            import numpy as np

            rgba = np.empty((cpu.height, cpu.width, 4), dtype=np.uint8)
            rgba[..., :3] = data
            rgba[..., 3] = 255
            atlas_rgba = rgba.tobytes()
        else:
            import numpy as np

            rgba = np.empty((cpu.height, cpu.width, 4), dtype=np.uint8)
            rgba[..., 0] = 255
            rgba[..., 1] = 255
            rgba[..., 2] = 255
            rgba[..., 3] = data.reshape(cpu.height, cpu.width)
            atlas_rgba = rgba.tobytes()
        metrics = json.loads(metrics_file.read_text(encoding="utf-8-sig"))
        return cls(
            name=str(metrics.get("name", name)),
            atlas_width=int(cpu.width),
            atlas_height=int(cpu.height),
            cell_width=int(metrics["cell_width"]),
            cell_height=int(metrics["cell_height"]),
            columns=int(metrics["columns"]),
            em_size=float(metrics["em_size"]),
            left_pad=float(metrics.get("left_pad", 0.0)),
            top_pad=float(metrics.get("top_pad", 0.0)),
            line_height=float(metrics["line_height"]),
            advances=tuple(float(v) for v in metrics["advances"]),
            atlas_rgba=atlas_rgba,
        )


@lru_cache(maxsize=1)
def default_ui_font() -> UIFont:
    raw = zlib.decompress(
        base64.b64decode(font_data.FONT_ATLAS_DEFLATE_B64), -zlib.MAX_WBITS
    )
    expected = font_data.FONT_ATLAS_WIDTH * font_data.FONT_ATLAS_HEIGHT * 4
    if len(raw) != expected:
        raise ValueError("Default font atlas data size mismatch")
    return UIFont(
        name="default",
        atlas_width=font_data.FONT_ATLAS_WIDTH,
        atlas_height=font_data.FONT_ATLAS_HEIGHT,
        cell_width=font_data.FONT_CELL_WIDTH,
        cell_height=font_data.FONT_CELL_HEIGHT,
        columns=font_data.FONT_COLUMNS,
        em_size=float(font_data.FONT_EM_SIZE),
        left_pad=float(font_data.FONT_LEFT_PAD),
        top_pad=float(font_data.FONT_TOP_PAD),
        line_height=float(font_data.FONT_LINE_HEIGHT),
        advances=tuple(float(v) for v in font_data.FONT_ADVANCES),
        atlas_rgba=raw,
    )


__all__ = ["UIFont", "default_ui_font"]
