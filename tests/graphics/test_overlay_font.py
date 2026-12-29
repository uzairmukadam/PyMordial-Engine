"""Contract tests for the modern proportional overlay font atlas."""

from engine.graphics.renderer.overlay import (
    ATLAS_HEIGHT,
    ATLAS_WIDTH,
    build_bitmap_font_atlas,
    font_line_height,
    glyph_uv,
    text_pixel_width,
)


def test_font_atlas_matches_declared_size():
    raw = build_bitmap_font_atlas()
    assert len(raw) == ATLAS_WIDTH * ATLAS_HEIGHT * 4


def test_font_metrics_are_proportional_and_scale_with_size():
    narrow = text_pixel_width("iiii")
    wide = text_pixel_width("WWWW")
    assert narrow < wide
    assert text_pixel_width("Hello", 24.0) > text_pixel_width("Hello", 12.0)
    assert font_line_height(20.0) > font_line_height(10.0)


def test_glyph_uv_preserves_case_and_uses_cell_size():
    upper = glyph_uv("A")
    lower = glyph_uv("a")
    assert upper != lower
    assert 0.0 <= upper[0] < upper[2] <= 1.0
    assert 0.0 <= upper[1] < upper[3] <= 1.0
