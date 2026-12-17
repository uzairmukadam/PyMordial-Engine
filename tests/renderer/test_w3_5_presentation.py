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

import numpy as np

from engine.graphics.device import WindowPresenter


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


# --------------------------------------------------------------------------- #
# GPA2-002: Presentation ownership
# --------------------------------------------------------------------------- #

class _RecordingPresenter:
    """Test double implementing WindowPresenter."""

    def __init__(self) -> None:
        self.calls = 0
        self.fail = False

    def present(self) -> None:
        self.calls += 1
        if self.fail:
            raise RuntimeError("presentation failed")


def test_presenter_protocol_is_callable():
    """WindowPresenter is a structural protocol with a present() method."""
    p = _RecordingPresenter()
    assert callable(p.present)
    p.present()
    assert p.calls == 1


def test_end_frame_delegates_to_presenter_once():
    """OpenGLBackend.end_frame invokes the configured presenter exactly once."""
    from pymordial_graphics_opengl import OpenGLBackend

    presenter = _RecordingPresenter()
    backend = OpenGLBackend(width=64, height=64, headless=True, presenter=presenter)
    try:
        # Simulate a visible (non-headless) backend without a real window.
        backend._headless = False
        backend.end_frame()
        assert presenter.calls == 1
    finally:
        backend.shutdown()


def test_end_frame_headless_no_presenter():
    """Headless end_frame does not require a presenter."""
    from pymordial_graphics_opengl import OpenGLBackend

    backend = OpenGLBackend(width=64, height=64, headless=True, presenter=None)
    try:
        backend.end_frame()
    finally:
        backend.shutdown()


def test_end_frame_missing_presenter_raises():
    """Visible end_frame without a presenter raises a clear error."""
    from pymordial_graphics_opengl import OpenGLBackend

    backend = OpenGLBackend(width=64, height=64, headless=True, presenter=None)
    try:
        backend._headless = False
        try:
            backend.end_frame()
            assert False, "expected GraphicsDeviceError"
        except Exception as exc:
            assert "No window presenter" in str(exc)
    finally:
        backend.shutdown()


def test_end_frame_presentation_error_propagates():
    """Presentation failures are not silently swallowed."""
    from pymordial_graphics_opengl import OpenGLBackend

    presenter = _RecordingPresenter()
    presenter.fail = True
    backend = OpenGLBackend(width=64, height=64, headless=True, presenter=presenter)
    try:
        backend._headless = False
        try:
            backend.end_frame()
            assert False, "expected presentation error to propagate"
        except RuntimeError as exc:
            assert "presentation failed" in str(exc)
    finally:
        backend.shutdown()


# --------------------------------------------------------------------------- #
# GPA2-001: HDR framebuffer feedback loop
# --------------------------------------------------------------------------- #

def test_tone_mapping_writes_to_distinct_destination(monkeypatch):
    """render_final_composition must not bind _hdr_target as both input and output.

    The tone-mapping pass that previously read _hdr_target.color_texture while
    drawing into _hdr_target is removed; presentation now performs tone mapping
    into the final framebuffer. This test verifies the renderer no longer
    begins a pass targeting _hdr_target for tone mapping.
    """
    import engine
    from pymordial_renderer import (
        FirstPartyRenderer,
        RendererSettings,
        RendererMaterial,
        ShadingModel,
        AlphaMode,
        RenderLight,
    )

    app = engine.Application(engine.AppConfig(name="feedback", headless=True))
    gfx = app.start_graphics(headless=True)
    ecs = engine.World()
    entity = ecs.create_entity()
    ecs.add_transform(entity)
    ecs.set_trs(entity, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
    renderer = FirstPartyRenderer(gfx, ecs, RendererSettings())
    mesh = renderer.create_box_mesh()
    renderer.register_entity(
        entity, mesh,
        RendererMaterial("pbr", base_color=(0.8, 0.2, 0.1, 1.0), shading_model=ShadingModel.STANDARD_PBR),
    )
    renderer.register_scene_light(RenderLight(
        kind="directional", direction=(0.0, -1.0, 0.0), color=(1.0, 1.0, 1.0), intensity=3.0,
    ))
    renderer.initialize()
    renderer.extract_scene()
    camera = engine.PerspectiveCamera(position=np.array([0.0, 3.0, 8.0], dtype=np.float32),
                                      target=np.array([0.0, 0.0, 0.0], dtype=np.float32))
    view = renderer.create_view(camera)

    # Count how many times _hdr_target is used as a draw target during
    # render_final_composition (tone mapping / final composition). The removed
    # tone-mapping pass previously drew into _hdr_target while sampling it
    # (feedback loop, GPA2-001). It must not draw into _hdr_target at all.
    hdr_draw_count = 0
    real_begin_pass = gfx.device.begin_pass

    def capturing_begin_pass(target, clear=True):
        nonlocal hdr_draw_count
        if target is renderer._hdr_target:
            hdr_draw_count += 1
        return real_begin_pass(target, clear=clear)

    monkeypatch.setattr(gfx.device, "begin_pass", capturing_begin_pass)

    # Only measure during final composition; earlier SSRT/volumetric passes
    # legitimately compose into _hdr_target and are not part of the loop.
    renderer.render_final_composition(view, view.camera.view_projection_matrix(),
                                      np.array([0.0, 3.0, 8.0], dtype=np.float32))

    renderer.shutdown()
    app.shutdown()

    # render_final_composition must not draw into _hdr_target.
    assert hdr_draw_count == 0


# --------------------------------------------------------------------------- #
# GPA2-003: UI composition
# --------------------------------------------------------------------------- #

def test_ui_render_does_not_clear_default_framebuffer(monkeypatch):
    """_render_ui must not call begin_pass(None, clear=True) on the default framebuffer."""
    import engine
    from pymordial_renderer import (
        FirstPartyRenderer,
        RendererSettings,
        RendererMaterial,
        ShadingModel,
        AlphaMode,
        RenderLight,
    )

    app = engine.Application(engine.AppConfig(name="ui-clear", headless=True))
    gfx = app.start_graphics(headless=True)
    ecs = engine.World()
    entity = ecs.create_entity()
    ecs.add_transform(entity)
    ecs.set_trs(entity, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
    renderer = FirstPartyRenderer(gfx, ecs, RendererSettings())
    mesh = renderer.create_box_mesh()
    renderer.register_entity(
        entity, mesh,
        RendererMaterial("pbr", base_color=(0.8, 0.2, 0.1, 1.0), shading_model=ShadingModel.STANDARD_PBR),
    )
    renderer.register_scene_light(RenderLight(
        kind="directional", direction=(0.0, -1.0, 0.0), color=(1.0, 1.0, 1.0), intensity=3.0,
    ))
    renderer.initialize()
    renderer.extract_scene()
    camera = engine.PerspectiveCamera(position=np.array([0.0, 3.0, 8.0], dtype=np.float32),
                                      target=np.array([0.0, 0.0, 0.0], dtype=np.float32))
    view = renderer.create_view(camera)

    # _render_ui no longer calls begin_pass at all; verify it directly.
    ui_cleared_default = []
    real_begin_pass = gfx.device.begin_pass

    def capturing_begin_pass(target, clear=True):
        if target is None and clear:
            ui_cleared_default.append(True)
        return real_begin_pass(target, clear=clear)

    monkeypatch.setattr(gfx.device, "begin_pass", capturing_begin_pass)

    renderer._render_ui(view)

    renderer.shutdown()
    app.shutdown()

    # UI must not clear the default framebuffer.
    assert ui_cleared_default == []
