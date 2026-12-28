"""Self-contained screen-space overlay renderer.

Draws developer/UI panels as batched textured quads over the presented frame
using the existing GraphicsDevice contract (no provider imports). A small
built-in 5x7 bitmap font is packed into an internal RGBA8 atlas so overlay
text never depends on an external UI/font library.

Coordinate system: top-left origin, pixel coordinates. Projection is an
explicit orthographic matrix mapping drawable/framebuffer pixels to NDC.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Iterable

import numpy as np

from engine import (
    PrimitiveTopology,
    ShaderStage,
    TextureFormat,
    VertexAttribute,
    VertexFormat,
    VertexLayout,
)


# --------------------------------------------------------------------------- #
# Overlay data model
# --------------------------------------------------------------------------- #


@dataclass(frozen=True, slots=True)
class OverlayPanel:
    """A titled block of text lines rendered by the overlay.

    ``highlight`` selects a 0-based line index to draw with a selection bar
    behind the text (used by the interactive debug menus). ``-1`` disables it.
    """

    title: str
    lines: tuple[str, ...] = ()
    color: tuple[float, float, float, float] = (0.35, 0.85, 1.0, 1.0)
    highlight: int = -1

    def __post_init__(self) -> None:
        if not isinstance(self.lines, tuple):
            object.__setattr__(self, "lines", tuple(self.lines))


@dataclass(frozen=True, slots=True)
class OverlaySubmission:
    """Frame snapshot submitted to the renderer for overlay drawing."""

    mode: str = "off"
    panels: tuple[OverlayPanel, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.panels, tuple):
            object.__setattr__(self, "panels", tuple(self.panels))

    @property
    def is_empty(self) -> bool:
        return not any(panel.title or panel.lines for panel in self.panels)

    @property
    def line_count(self) -> int:
        return sum(len(panel.lines) for panel in self.panels)

    @property
    def lines(self) -> tuple[str, ...]:
        result: list[str] = []
        for panel in self.panels:
            if panel.title:
                result.append(panel.title)
            result.extend(panel.lines)
        return tuple(result)


# --------------------------------------------------------------------------- #
# Built-in 5x7 bitmap font atlas
# --------------------------------------------------------------------------- #

_FONT_GLYPHS: dict[str, tuple[str, ...]] = {
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11110", "10001", "10001", "10001", "10001", "10001", "11110"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01111"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "00010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "10101", "01010"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10001", "10011", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00010", "00100", "01000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("00110", "01000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    ".": ("00000", "00000", "00000", "00000", "00000", "00110", "00110"),
    ",": ("00000", "00000", "00000", "00000", "00110", "00100", "01000"),
    ":": ("00000", "00110", "00110", "00000", "00110", "00110", "00000"),
    ";": ("00000", "00110", "00110", "00000", "00110", "00100", "01000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "\\": ("10000", "01000", "01000", "00100", "00010", "00010", "00001"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "[": ("01110", "01000", "01000", "01000", "01000", "01000", "01110"),
    "]": ("01110", "00010", "00010", "00010", "00010", "00010", "01110"),
    "<": ("00010", "00100", "01000", "10000", "01000", "00100", "00010"),
    ">": ("01000", "00100", "00010", "00001", "00010", "00100", "01000"),
    "?": ("01110", "10001", "00001", "00010", "00100", "00000", "00100"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    "'": ("00100", "00100", "01000", "00000", "00000", "00000", "00000"),
    '"': ("01010", "01010", "01010", "00000", "00000", "00000", "00000"),
    "#": ("01010", "01010", "11111", "01010", "11111", "01010", "01010"),
    "*": ("00000", "10101", "01110", "11111", "01110", "10101", "00000"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "@": ("01110", "10001", "10111", "10101", "10111", "10000", "01110"),
    "^": ("00100", "01010", "10001", "00000", "00000", "00000", "00000"),
    "`": ("01000", "00100", "00010", "00000", "00000", "00000", "00000"),
    "{": ("00110", "00100", "00100", "01000", "00100", "00100", "00110"),
    "}": ("01100", "00100", "00100", "00010", "00100", "00100", "01100"),
    "~": ("00000", "00000", "01001", "10110", "00000", "00000", "00000"),
}

ATLAS_COLS = 16
CELL_SIZE = 8
ATLAS_WIDTH = ATLAS_COLS * CELL_SIZE
FIRST_GLYPH = 32
LAST_GLYPH = 126
GLYPH_CELLS = LAST_GLYPH - FIRST_GLYPH + 1
# Cell 0 is reserved as a solid white texel block for rectangles/panels.
TOTAL_CELLS = GLYPH_CELLS + 1
ATLAS_ROWS = math.ceil(TOTAL_CELLS / ATLAS_COLS)
ATLAS_HEIGHT = ATLAS_ROWS * CELL_SIZE

# Rendering metrics (pixels at scale 1).
FONT_SCALE = 2
GLYPH_W = 5
GLYPH_H = 7
CHAR_ADVANCE = (GLYPH_W + 1) * FONT_SCALE
LINE_HEIGHT = (GLYPH_H + 2) * FONT_SCALE
PANEL_PADDING = 8
PANEL_GAP = 8
PANEL_MARGIN = 12


def _glyph_index(ch: str) -> int:
    code = ord(ch)
    if code < FIRST_GLYPH or code > LAST_GLYPH:
        code = ord("?")
    return 1 + (code - FIRST_GLYPH)


@lru_cache(maxsize=1)
def build_bitmap_font_atlas() -> bytes:
    """Build the RGBA8 bitmap font atlas (white RGB, alpha mask).

    Cell 0 is fully opaque white (used for solid quads). Cells 1..95 contain
    printable ASCII glyphs laid out row-major.
    """
    data = bytearray(ATLAS_WIDTH * ATLAS_HEIGHT * 4)
    # Cell 0: solid white.
    for y in range(CELL_SIZE):
        for x in range(CELL_SIZE):
            idx = (y * ATLAS_WIDTH + x) * 4
            data[idx:idx + 4] = b"\xff\xff\xff\xff"

    for code in range(FIRST_GLYPH, LAST_GLYPH + 1):
        ch = chr(code)
        if ch.islower():
            ch = ch.upper()
        rows = _FONT_GLYPHS.get(ch, _FONT_GLYPHS["?"])
        cell = _glyph_index(chr(code))
        col = cell % ATLAS_COLS
        row = cell // ATLAS_COLS
        ox = col * CELL_SIZE + 1
        oy = row * CELL_SIZE
        for gy, pattern in enumerate(rows):
            for gx, bit in enumerate(pattern):
                if bit != "1":
                    continue
                px = ox + gx
                py = oy + gy
                if px >= ATLAS_WIDTH or py >= ATLAS_HEIGHT:
                    continue
                idx = (py * ATLAS_WIDTH + px) * 4
                data[idx:idx + 4] = b"\xff\xff\xff\xff"
    return bytes(data)


def glyph_uv(ch: str, atlas_width: int = ATLAS_WIDTH, atlas_height: int = ATLAS_HEIGHT) -> tuple[float, float, float, float]:
    """Return (u0, v0, u1, v1) for a glyph's 5x7 pixel block."""
    if ch == " ":
        return (0.0, 0.0, 0.0, 0.0)
    cell = _glyph_index(ch.upper())
    col = cell % ATLAS_COLS
    row = cell // ATLAS_COLS
    x0 = col * CELL_SIZE + 1
    y0 = row * CELL_SIZE
    return (
        x0 / atlas_width,
        y0 / atlas_height,
        (x0 + GLYPH_W) / atlas_width,
        (y0 + GLYPH_H) / atlas_height,
    )


def white_uv(atlas_width: int = ATLAS_WIDTH, atlas_height: int = ATLAS_HEIGHT) -> tuple[float, float]:
    """Return the UV of the centre of the solid-white atlas cell."""
    return (CELL_SIZE * 0.5 / atlas_width, CELL_SIZE * 0.5 / atlas_height)


def ortho_projection(width: int, height: int) -> np.ndarray:
    """Return a row-major 4x4 orthographic matrix for top-left pixel space."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    return np.array(
        [
            [2.0 / w, 0.0, 0.0, -1.0],
            [0.0, -2.0 / h, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


# --------------------------------------------------------------------------- #
# Geometry building
# --------------------------------------------------------------------------- #

_RED = (0.0, 0.0, 0.0, 1.0)
_PANEL_BG = (0.04, 0.055, 0.08, 0.84)
_PANEL_BORDER = (0.28, 0.34, 0.42, 0.95)
_TEXT_COLOR = (0.90, 0.94, 0.98, 1.0)
_SELECT_BG = (0.20, 0.42, 0.68, 0.70)
_SELECT_TEXT = (1.0, 1.0, 1.0, 1.0)


def _append_quad(
    vertices: list[float],
    indices: list[int],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    color: tuple[float, float, float, float],
    clip_w: int,
    clip_h: int,
) -> None:
    """Append a clipped textured quad (6 indices) to the batch."""
    if x1 <= 0.0 or y1 <= 0.0 or x0 >= clip_w or y0 >= clip_h:
        return
    ox0, oy0, ox1, oy1 = x0, y0, x1, y1
    cx0 = max(0.0, min(float(clip_w), x0))
    cy0 = max(0.0, min(float(clip_h), y0))
    cx1 = max(0.0, min(float(clip_w), x1))
    cy1 = max(0.0, min(float(clip_h), y1))
    if cx1 <= cx0 or cy1 <= cy0:
        return
    # Adjust UVs proportionally if the quad was clipped.
    du = (u1 - u0) / max(ox1 - ox0, 1e-6)
    dv = (v1 - v0) / max(oy1 - oy0, 1e-6)
    cu0 = u0 + (cx0 - ox0) * du
    cv0 = v0 + (cy0 - oy0) * dv
    cu1 = u0 + (cx1 - ox0) * du
    cv1 = v0 + (cy1 - oy0) * dv

    base = len(vertices) // 8
    r, g, b, a = color
    for px, py, u, v in (
        (cx0, cy0, cu0, cv0),
        (cx1, cy0, cu1, cv0),
        (cx1, cy1, cu1, cv1),
        (cx0, cy1, cu0, cv1),
    ):
        vertices.extend((px, py, u, v, r, g, b, a))
    indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))


def _append_rect(
    vertices: list[float],
    indices: list[int],
    x: float,
    y: float,
    width: float,
    height: float,
    color: tuple[float, float, float, float],
    clip_w: int,
    clip_h: int,
    atlas_width: int = ATLAS_WIDTH,
    atlas_height: int = ATLAS_HEIGHT,
) -> None:
    u, v = white_uv(atlas_width, atlas_height)
    _append_quad(
        vertices, indices,
        x, y, x + width, y + height,
        u, v, u, v,
        color, clip_w, clip_h,
    )


def _append_text(
    vertices: list[float],
    indices: list[int],
    x: float,
    y: float,
    text: str,
    color: tuple[float, float, float, float],
    scale: int,
    clip_w: int,
    clip_h: int,
    atlas_width: int = ATLAS_WIDTH,
    atlas_height: int = ATLAS_HEIGHT,
) -> float:
    """Append a text run; returns the pixel width consumed."""
    advance = (GLYPH_W + 1) * scale
    gw = GLYPH_W * scale
    gh = GLYPH_H * scale
    cursor = x
    for ch in text:
        if ch == " ":
            cursor += advance
            continue
        u0, v0, u1, v1 = glyph_uv(ch, atlas_width, atlas_height)
        _append_quad(
            vertices, indices,
            cursor, y, cursor + gw, y + gh,
            u0, v0, u1, v1,
            color, clip_w, clip_h,
        )
        cursor += advance
    return cursor - x


def text_pixel_width(text: str, scale: int = FONT_SCALE) -> float:
    return len(text) * (GLYPH_W + 1) * scale


def _normalize_color(color: object) -> tuple[float, float, float, float]:
    try:
        values = tuple(float(c) for c in color)  # type: ignore[union-attr]
    except Exception:
        return (1.0, 1.0, 1.0, 1.0)
    if len(values) == 3:
        return (values[0], values[1], values[2], 1.0)
    if len(values) >= 4:
        return (values[0], values[1], values[2], values[3])
    return (1.0, 1.0, 1.0, 1.0)


def compute_panel_rects(
    submission: OverlaySubmission,
    width: int,
    height: int,
) -> list[tuple[int, int, int, int]]:
    """Compute panel rectangles for the given framebuffer size.

    Panels stack vertically when they fit. When the total height overflows,
    they flow into additional columns so categorized menus stay reachable.
    Layout is recomputed every frame so resizing keeps panels within bounds.
    """
    vw = max(1, int(width))
    vh = max(1, int(height))
    usable_w = max(1, vw - PANEL_MARGIN * 2)
    usable_h = max(1, vh - PANEL_MARGIN * 2)
    sizes: list[tuple[int, int]] = []
    for panel in getattr(submission, "panels", ()) or ():
        title = str(getattr(panel, "title", "") or "")
        lines = tuple(getattr(panel, "lines", ()) or ())
        longest = max([len(title), *(len(str(line)) for line in lines)] or [1])
        panel_w = max(1, min(usable_w, longest * CHAR_ADVANCE + PANEL_PADDING * 2))
        panel_h = min(
            usable_h, (1 + len(lines)) * LINE_HEIGHT + PANEL_PADDING * 2
        )
        sizes.append((panel_w, panel_h))
    if not sizes:
        return []
    total_h = sum(h for _w, h in sizes) + PANEL_GAP * (len(sizes) - 1)
    rects: list[tuple[int, int, int, int]] = []
    if total_h <= usable_h:
        y = PANEL_MARGIN
        for panel_w, panel_h in sizes:
            x = min(PANEL_MARGIN, max(0, vw - panel_w))
            rects.append((x, y, panel_w, panel_h))
            y += panel_h + PANEL_GAP
        return rects
    x = PANEL_MARGIN
    y = PANEL_MARGIN
    column_width = 0
    for panel_w, panel_h in sizes:
        if y + panel_h > vh - PANEL_MARGIN and y > PANEL_MARGIN:
            x += column_width + PANEL_GAP
            y = PANEL_MARGIN
            column_width = 0
        px = min(x, max(PANEL_MARGIN, vw - panel_w - PANEL_MARGIN))
        rects.append((px, y, panel_w, panel_h))
        y += panel_h + PANEL_GAP
        column_width = max(column_width, panel_w)
    return rects


# --------------------------------------------------------------------------- #
# GPU renderer
# --------------------------------------------------------------------------- #


class OverlayRenderer:
    """Batches overlay panels/text into one GPU draw over the final frame."""

    MAX_VERTICES = 16384
    MAX_INDICES = 24576
    VERTEX_STRIDE = 32  # 2f position + 2f uv + 4f color

    def __init__(self, graphics) -> None:
        self.graphics = graphics
        self._initialized = False
        self.program = None
        self.image_program = None
        self.atlas_texture = None
        self.atlas_rgba = b""
        self.atlas_width = ATLAS_WIDTH
        self.atlas_height = ATLAS_HEIGHT
        self._mesh = None
        self.last_viewport: tuple[int, int, int, int] | None = None
        self.last_scissor: tuple[int, int, int, int] | None = None
        self.last_quad_count = 0
        self.last_draw_calls = 0

    def reset_stats(self) -> None:
        """Clear per-frame draw statistics when no overlay is submitted."""
        self.last_viewport = None
        self.last_scissor = None
        self.last_quad_count = 0
        self.last_draw_calls = 0

    @property
    def mesh(self):
        return self._mesh

    def initialize(self) -> None:
        if self._initialized:
            return
        device = self.graphics.device
        vertex_shader = """#version 450 core
in vec2 position;
in vec2 uv0;
in vec4 color;
uniform mat4 u_Projection;
out vec2 v_UV;
out vec4 v_Color;
void main() {
    gl_Position = u_Projection * vec4(position, 0.0, 1.0);
    v_UV = uv0;
    v_Color = color;
}
"""
        fragment_shader = """#version 450 core
in vec2 v_UV;
in vec4 v_Color;
layout(location=0) out vec4 out_Color;
uniform sampler2D u_Atlas;
void main() {
    float mask = texture(u_Atlas, v_UV).a;
    out_Color = vec4(v_Color.rgb, v_Color.a * mask);
}
"""
        vs = device.create_shader(ShaderStage.VERTEX, vertex_shader, name="overlay.vert")
        fs = device.create_shader(ShaderStage.FRAGMENT, fragment_shader, name="overlay.frag")
        self.program = device.create_program(
            {ShaderStage.VERTEX: vs, ShaderStage.FRAGMENT: fs},
            name="renderer_overlay",
        )
        image_fs = device.create_shader(
            ShaderStage.FRAGMENT,
            """#version 450 core
in vec2 v_UV;
in vec4 v_Color;
layout(location=0) out vec4 out_Color;
uniform sampler2D u_Texture;
void main() {
    vec4 tex = texture(u_Texture, v_UV);
    out_Color = vec4(tex.rgb * v_Color.rgb, tex.a * v_Color.a);
}
""",
            name="overlay_image.frag",
        )
        self.image_program = device.create_program(
            {ShaderStage.VERTEX: vs, ShaderStage.FRAGMENT: image_fs},
            name="renderer_overlay_image",
        )
        self.atlas_rgba = build_bitmap_font_atlas()
        self.atlas_texture = device.create_texture(
            format=TextureFormat.RGBA8_UNORM,
            width=self.atlas_width,
            height=self.atlas_height,
            data=self.atlas_rgba,
        )
        if hasattr(device, "set_texture_filter"):
            device.set_texture_filter(self.atlas_texture, linear=False)
        layout = VertexLayout(
            attributes=(
                VertexAttribute(name="position", format=VertexFormat.FLOAT2, slot=0, offset=0),
                VertexAttribute(name="uv0", format=VertexFormat.FLOAT2, slot=0, offset=8),
                VertexAttribute(name="color", format=VertexFormat.FLOAT4, slot=0, offset=16),
            ),
            stride=self.VERTEX_STRIDE,
        )
        self._mesh = device.create_mesh(
            vertex_layout=layout,
            vertex_count=self.MAX_VERTICES,
            index_count=self.MAX_INDICES,
            topology=PrimitiveTopology.TRIANGLES,
        )
        self._initialized = True

    @staticmethod
    def ortho_projection(width: int, height: int) -> np.ndarray:
        return ortho_projection(width, height)

    def build_submission_geometry(
        self,
        submission: OverlaySubmission,
        width: int,
        height: int,
    ) -> tuple[list[float], list[int]]:
        vertices: list[float] = []
        indices: list[int] = []
        vw = max(1, int(width))
        vh = max(1, int(height))
        rects = compute_panel_rects(submission, vw, vh)
        for panel, (px, py, pw, ph) in zip(
            getattr(submission, "panels", ()) or (), rects
        ):
            color = _normalize_color(getattr(panel, "color", (0.35, 0.85, 1.0, 1.0)))
            # Panel background and border.
            _append_rect(vertices, indices, px, py, pw, ph, _PANEL_BG, vw, vh)
            _append_rect(vertices, indices, px, py, pw, 2, color, vw, vh)
            _append_rect(vertices, indices, px, py + ph - 1, pw, 1, _PANEL_BORDER, vw, vh)
            _append_rect(vertices, indices, px, py, 1, ph, _PANEL_BORDER, vw, vh)
            _append_rect(vertices, indices, px + pw - 1, py, 1, ph, _PANEL_BORDER, vw, vh)

            text_x = px + PANEL_PADDING
            text_y = py + PANEL_PADDING
            title = str(getattr(panel, "title", "") or "")
            if title:
                _append_text(
                    vertices, indices, text_x, text_y, title, color,
                    FONT_SCALE, vw, vh, self.atlas_width, self.atlas_height,
                )
            text_y += LINE_HEIGHT
            try:
                highlight = int(getattr(panel, "highlight", -1))
            except Exception:
                highlight = -1
            for line_index, line in enumerate(tuple(getattr(panel, "lines", ()) or ())):
                selected = line_index == highlight
                if selected:
                    _append_rect(
                        vertices,
                        indices,
                        px + 2,
                        text_y - 2,
                        max(1.0, pw - 4),
                        LINE_HEIGHT,
                        _SELECT_BG,
                        vw,
                        vh,
                        self.atlas_width,
                        self.atlas_height,
                    )
                _append_text(
                    vertices, indices, text_x, text_y, str(line),
                    _SELECT_TEXT if selected else _TEXT_COLOR,
                    FONT_SCALE, vw, vh, self.atlas_width, self.atlas_height,
                )
                text_y += LINE_HEIGHT
        return vertices, indices

    def render_submission(
        self,
        submission,
        width: int,
        height: int,
        *,
        scissor: tuple[int, int, int, int] | None = None,
    ) -> bool:
        """Draw an overlay submission; returns True when a draw was issued."""
        if submission is None:
            self.last_draw_calls = 0
            self.last_quad_count = 0
            return False
        panels = getattr(submission, "panels", None)
        if panels is None:
            panels = ()
        if not any(
            getattr(p, "title", "") or getattr(p, "lines", ())
            for p in panels
        ):
            self.last_draw_calls = 0
            self.last_quad_count = 0
            return False
        self.initialize()
        vw = max(1, int(width))
        vh = max(1, int(height))
        vertices, indices = self.build_submission_geometry(submission, vw, vh)
        if not indices:
            self.last_draw_calls = 0
            self.last_quad_count = 0
            return False
        self._draw_geometry(vertices, indices, vw, vh, scissor=scissor)
        return True

    def render_ui_items(
        self,
        rects: Iterable[object],
        texts: Iterable[object],
        width: int,
        height: int,
        *,
        scissor: tuple[int, int, int, int] | None = None,
    ) -> bool:
        """Draw queued UIRect/UIText items (used by the UI pass)."""
        rects = list(rects)
        texts = list(texts)
        if not rects and not texts:
            self.last_draw_calls = 0
            self.last_quad_count = 0
            return False
        self.initialize()
        vw = max(1, int(width))
        vh = max(1, int(height))
        drew_any = False
        # Textured quads use a dedicated sampler/program and are submitted
        # before the atlas-batched solid/text pass.
        images = [r for r in rects if getattr(r, "texture", None) is not None]
        solid_rects = [r for r in rects if getattr(r, "texture", None) is None]
        if images:
            batch_vertices: list[float] = []
            batch_indices: list[int] = []
            batch_texture = None
            for rect in images:
                texture = getattr(rect, "texture", None)
                if batch_texture is not None and texture is not batch_texture:
                    if batch_indices:
                        self._draw_image_geometry(
                            batch_vertices, batch_indices, batch_texture, vw, vh, scissor
                        )
                        drew_any = True
                    batch_vertices = []
                    batch_indices = []
                batch_texture = texture
                x = float(getattr(rect, "x", 0.0))
                y = float(getattr(rect, "y", 0.0))
                w = float(getattr(rect, "width", 0.0))
                h = float(getattr(rect, "height", 0.0))
                x, y = _resolve_anchor(x, y, w, h, getattr(rect, "anchor", None))
                _append_quad(
                    batch_vertices,
                    batch_indices,
                    x,
                    y,
                    x + w,
                    y + h,
                    0.0,
                    1.0,
                    1.0,
                    0.0,
                    _normalize_color(getattr(rect, "color", (1.0, 1.0, 1.0, 1.0))),
                    vw,
                    vh,
                )
            if batch_indices and batch_texture is not None:
                self._draw_image_geometry(
                    batch_vertices, batch_indices, batch_texture, vw, vh, scissor
                )
                drew_any = True
        vertices: list[float] = []
        indices: list[int] = []
        for rect in solid_rects:
            x = float(getattr(rect, "x", 0.0))
            y = float(getattr(rect, "y", 0.0))
            w = float(getattr(rect, "width", 0.0))
            h = float(getattr(rect, "height", 0.0))
            anchor = getattr(rect, "anchor", None)
            x, y = _resolve_anchor(x, y, w, h, anchor)
            _append_rect(
                vertices, indices, x, y, w, h,
                _normalize_color(getattr(rect, "color", (1.0, 1.0, 1.0, 1.0))),
                vw, vh, self.atlas_width, self.atlas_height,
            )
            border_width = float(getattr(rect, "border_width", 0.0) or 0.0)
            border_color = getattr(rect, "border_color", None)
            if border_width > 0.0 and border_color is not None and w > 0.0 and h > 0.0:
                bw = min(border_width, w * 0.5, h * 0.5)
                color = _normalize_color(border_color)
                _append_rect(vertices, indices, x, y, w, bw, color, vw, vh, self.atlas_width, self.atlas_height)
                _append_rect(vertices, indices, x, y + h - bw, w, bw, color, vw, vh, self.atlas_width, self.atlas_height)
                _append_rect(vertices, indices, x, y + bw, bw, h - bw * 2.0, color, vw, vh, self.atlas_width, self.atlas_height)
                _append_rect(vertices, indices, x + w - bw, y + bw, bw, h - bw * 2.0, color, vw, vh, self.atlas_width, self.atlas_height)
        for text in texts:
            value = str(getattr(text, "text", "") or "")
            scale = max(1, int(round(float(getattr(text, "font_size", 14.0)) / 8.0)))
            lines = value.split("\n") if value else [""]
            line_height = (GLYPH_H + 2) * scale
            w = max((text_pixel_width(line, scale) for line in lines), default=0.0)
            h = max(1, len(lines)) * line_height
            x = float(getattr(text, "x", 0.0))
            y = float(getattr(text, "y", 0.0))
            anchor = getattr(text, "anchor", None)
            x, y = _resolve_anchor(x, y, w, h, anchor)
            color = _normalize_color(getattr(text, "color", (1.0, 1.0, 1.0, 1.0)))
            for line_index, line in enumerate(lines):
                _append_text(
                    vertices, indices, x, y + line_index * line_height, line,
                    color, scale, vw, vh, self.atlas_width, self.atlas_height,
                )
        if indices:
            self._draw_geometry(vertices, indices, vw, vh, scissor=scissor)
            drew_any = True
        if not drew_any:
            self.last_draw_calls = 0
            self.last_quad_count = 0
        return drew_any

    def _draw_image_geometry(
        self,
        vertices: list[float],
        indices: list[int],
        texture,
        width: int,
        height: int,
        scissor: tuple[int, int, int, int] | None = None,
    ) -> None:
        if not indices or texture is None:
            return
        device = self.graphics.device
        if len(vertices) // 8 > self.MAX_VERTICES:
            raise RuntimeError("Overlay vertex batch exceeded capacity")
        if len(indices) > self.MAX_INDICES:
            raise RuntimeError("Overlay index batch exceeded capacity")
        vbytes = np.asarray(vertices, dtype=np.float32).tobytes()
        ibytes = np.asarray(indices, dtype=np.uint32).tobytes()
        device.update_mesh_vertices(self._mesh, vbytes)
        device.update_mesh_indices(self._mesh, ibytes)
        begin_overlay = getattr(device, "begin_overlay_pass", None)
        end_overlay = getattr(device, "end_overlay_pass", None)
        if callable(begin_overlay):
            begin_overlay(width, height, scissor)
        try:
            device.bind_texture(texture, unit=0)
            device.set_uniform(self.image_program, "u_Texture", 0)
            device.set_uniform(
                self.image_program,
                "u_Projection",
                self.ortho_projection(width, height),
            )
            device.draw_indexed(
                self._mesh,
                self.image_program,
                index_count=len(indices),
                instance_count=1,
            )
        finally:
            if callable(end_overlay):
                end_overlay()
        self.last_viewport = (0, 0, width, height)
        self.last_scissor = scissor if scissor is not None else (0, 0, width, height)
        self.last_quad_count = len(indices) // 6
        self.last_draw_calls += 1

    def _draw_geometry(
        self,
        vertices: list[float],
        indices: list[int],
        width: int,
        height: int,
        *,
        scissor: tuple[int, int, int, int] | None = None,
    ) -> None:
        device = self.graphics.device
        if len(vertices) // 8 > self.MAX_VERTICES:
            raise RuntimeError("Overlay vertex batch exceeded capacity")
        if len(indices) > self.MAX_INDICES:
            raise RuntimeError("Overlay index batch exceeded capacity")
        vbytes = np.asarray(vertices, dtype=np.float32).tobytes()
        ibytes = np.asarray(indices, dtype=np.uint32).tobytes()
        device.update_mesh_vertices(self._mesh, vbytes)
        device.update_mesh_indices(self._mesh, ibytes)

        begin_overlay = getattr(device, "begin_overlay_pass", None)
        end_overlay = getattr(device, "end_overlay_pass", None)
        if callable(begin_overlay):
            begin_overlay(width, height, scissor)
        try:
            device.bind_texture(self.atlas_texture, unit=0)
            device.set_uniform(self.program, "u_Atlas", 0)
            device.set_uniform(
                self.program, "u_Projection", self.ortho_projection(width, height)
            )
            device.draw_indexed(
                self._mesh,
                self.program,
                index_count=len(indices),
                instance_count=1,
            )
        finally:
            if callable(end_overlay):
                end_overlay()
        self.last_viewport = (0, 0, width, height)
        self.last_scissor = scissor if scissor is not None else (0, 0, width, height)
        self.last_quad_count = len(indices) // 6
        self.last_draw_calls = 1

    def shutdown(self) -> None:
        if not self._initialized:
            return
        device = self.graphics.device
        if self._mesh is not None:
            device.destroy_mesh(self._mesh)
            self._mesh = None
        if self.atlas_texture is not None:
            device.destroy_texture(self.atlas_texture)
            self.atlas_texture = None
        if self.program is not None:
            device.destroy_shader(self.program)
            self.program = None
        if self.image_program is not None:
            device.destroy_shader(self.image_program)
            self.image_program = None
        self._initialized = False
        self.last_viewport = None
        self.last_scissor = None
        self.last_quad_count = 0
        self.last_draw_calls = 0


def _resolve_anchor(x: float, y: float, w: float, h: float, anchor: object) -> tuple[float, float]:
    value = getattr(anchor, "value", anchor)
    if value == "top_center":
        x -= w * 0.5
    elif value == "top_right":
        x -= w
    elif value == "center_left":
        y -= h * 0.5
    elif value == "center":
        x -= w * 0.5
        y -= h * 0.5
    elif value == "center_right":
        x -= w
        y -= h * 0.5
    elif value == "bottom_left":
        y -= h
    elif value == "bottom_center":
        x -= w * 0.5
        y -= h
    elif value == "bottom_right":
        x -= w
        y -= h
    return x, y


__all__ = [
    "OverlayPanel",
    "OverlaySubmission",
    "OverlayRenderer",
    "ortho_projection",
    "build_bitmap_font_atlas",
    "glyph_uv",
    "white_uv",
    "compute_panel_rects",
    "text_pixel_width",
    "ATLAS_WIDTH",
    "ATLAS_HEIGHT",
    "ATLAS_COLS",
    "CELL_SIZE",
    "FONT_SCALE",
    "CHAR_ADVANCE",
    "LINE_HEIGHT",
]
