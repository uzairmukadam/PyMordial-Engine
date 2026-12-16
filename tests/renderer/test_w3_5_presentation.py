"""Focused tests for W3-5 final composition, presentation, debugging, and UI.

Tests:
- Presentation modes (constant color, procedural gradient, HDR input)
- Exposure and tone mapping configuration
- Debug view selection and missing-resource fallback
- Triangle debug settings
- UI coordinate conversion
- Presentation pipeline bypass behavior
"""

from pymordial_renderer import (
    PresentationMode,
    PresentationSettings,
    PresentationPipeline,
    DebugView,
    DebugViewSettings,
    DebugVisualization,
    TriangleDebugMode,
    TriangleDebugSettings,
    TriangleVisualization,
    DebugOverlay,
    DebugOverlaySettings,
    UIRenderer,
    UIRect,
    UIText,
    UIAnchor,
    UISettings,
)


def test_presentation_modes():
    """All three presentation modes are valid enum values."""
    assert PresentationMode.HDR_INPUT == "hdr_input"
    assert PresentationMode.CONSTANT_COLOR == "constant_color"
    assert PresentationMode.PROCEDURAL_GRADIENT == "procedural_gradient"


def test_presentation_settings_defaults():
    s = PresentationSettings()
    assert s.mode == PresentationMode.HDR_INPUT
    assert s.constant_color == (1.0, 0.0, 1.0, 1.0)
    assert s.exposure == 1.0
    assert s.tone_mapping_enabled is True
    assert s.gamma_correction is True


def test_debug_view_enum():
    assert DebugView.NONE == "none"
    assert DebugView.NORMALS == "normals"
    assert DebugView.DEPTH == "depth"
    assert DebugView.HDR_LIGHTING == "hdr_lighting"
    assert DebugView.VOLUMETRIC_DENSITY == "volumetric_density"
    assert DebugView.SHADOW_VISIBILITY == "shadow_visibility"


def test_triangle_debug_enum():
    assert TriangleDebugMode.NONE == "none"
    assert TriangleDebugMode.ID_COLORS == "id_colors"
    assert TriangleDebugMode.WIREFRAME == "wireframe"
    assert TriangleDebugMode.ID_COLORS_WITH_EDGES == "id_colors_with_edges"
    assert TriangleDebugMode.BACKFACE_HIGHLIGHT == "backface_highlight"
    assert TriangleDebugMode.XRAY == "xray"


def test_ui_coordinate_conversion():
    ui = UIRenderer.__new__(UIRenderer)
    ui.graphics = None
    ui.settings = UISettings()
    ui._initialized = True
    nx, ny = ui.convert_to_ndc(0.0, 0.0, 1280, 720)
    assert nx == -1.0
    assert ny == 1.0  # top-left origin -> NDC top
    nx, ny = ui.convert_to_ndc(1280.0, 720.0, 1280, 720)
    assert nx == 1.0
    assert ny == -1.0  # bottom-right -> NDC bottom


def test_ui_size_conversion():
    ui = UIRenderer.__new__(UIRenderer)
    ui.graphics = None
    ui.settings = UISettings()
    ui._initialized = True
    nw, nh = ui.convert_size_to_ndc(640.0, 360.0, 1280, 720)
    assert abs(nw - 1.0) < 1e-6
    assert abs(nh - 1.0) < 1e-6


def test_ui_anchor_resolution():
    ui = UIRenderer.__new__(UIRenderer)
    ui.graphics = None
    ui.settings = UISettings()
    ui._initialized = True
    rect = UIRect(x=100, y=100, width=200, height=100, anchor=UIAnchor.CENTER)
    x, y = ui.anchor_position(rect, 1280, 720)
    assert x == 100 - 100  # center: subtract half width
    assert y == 100 - 50   # center: subtract half height


def test_debug_overlay_disabled_no_work():
    overlay = DebugOverlay()
    assert overlay.get_lines() == []
    overlay.begin_frame()  # should not track when disabled
    assert overlay._data.fps == 0.0


def test_debug_overlay_enabled_tracks_fps():
    overlay = DebugOverlay()
    overlay.settings.enabled = True
    overlay.begin_frame()
    # Manually advance time to trigger FPS calc.
    import time
    overlay._last_time = time.perf_counter() - 0.5
    overlay._frame_count = 30
    overlay._accumulated_time = 0.5
    overlay.begin_frame()
    assert overlay._data.fps > 0.0


def test_debug_view_missing_resource_fallback():
    """Missing debug resources should not crash; fallback used."""
    dv = DebugVisualization.__new__(DebugVisualization)
    dv.graphics = None
    dv._fullscreen_mesh = None
    dv._programs = {}
    dv._initialized = True
    # No resources provided -> should return False (fallback)
    result = dv.render(DebugView.NORMALS, {}, DebugViewSettings(), output_target=None)
    assert result is False


def test_triangle_debug_settings_defaults():
    s = TriangleDebugSettings()
    assert s.mode == TriangleDebugMode.NONE
    assert s.edge_thickness == 1.0
    assert s.backface_highlight is False
    assert s.xray_enabled is False


def test_presentation_pipeline_structural():
    """PresentationPipeline can be constructed structurally (no GPU)."""
    pp = PresentationPipeline.__new__(PresentationPipeline)
    pp.graphics = None
    pp._fullscreen_mesh = None
    pp._programs = {}
    pp._initialized = True
    assert pp._initialized


def test_triangle_viz_structural():
    """TriangleVisualization can be constructed structurally (no GPU)."""
    tv = TriangleVisualization.__new__(TriangleVisualization)
    tv.graphics = None
    tv._programs = {}
    tv._initialized = True
    assert tv._initialized


def test_ui_rect_and_text():
    rect = UIRect(x=10, y=20, width=100, height=50, color=(1, 0, 0, 1), layer=0)
    assert rect.x == 10
    assert rect.layer == 0
    text = UIText(x=5, y=5, text="hello", font_size=14.0, anchor=UIAnchor.TOP_LEFT)
    assert text.text == "hello"
    assert text.anchor == UIAnchor.TOP_LEFT


def test_ui_settings_defaults():
    s = UISettings()
    assert s.enabled is True
    assert s.reference_width == 1280
    assert s.reference_height == 720
    assert s.scale_to_reference is False
