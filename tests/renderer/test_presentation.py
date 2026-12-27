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

from engine.graphics.device import (
    ColorSpace,
    DisplayConfig,
    DisplayMetrics,
    GraphicsDevice,
    ScalingMode,
    WindowMode,
    WindowPresenter,
    compute_render_size,
)
from engine.graphics.graphics import Graphics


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


def test_debug_view_enum_ssrt_page1():
    """Page 1 SSRT debug view enum values are correct."""
    assert DebugView.AO_VISIBILITY == "ao_visibility"
    assert DebugView.AO_OCCLUSION == "ao_occlusion"
    assert DebugView.GI_INDIRECT_RADIANCE == "gi_indirect_radiance"
    assert DebugView.GI_HIT_CONFIDENCE == "gi_hit_confidence"
    assert DebugView.SSR_REFLECTION_RADIANCE == "ssr_reflection_radiance"
    assert DebugView.SSR_HIT_CONFIDENCE == "ssr_hit_confidence"
    assert DebugView.REFRACTION_RADIANCE == "refraction_radiance"
    assert DebugView.OPAQUE_HDR == "opaque_hdr"
    assert DebugView.NET_SSRT_CONTRIBUTION == "net_ssrt_contribution"


def test_debug_view_enum_ssrt_page2():
    """Page 2 SSRT debug view enum values are correct."""
    assert DebugView.DIRECT_RADIANCE_SNAPSHOT == "direct_radiance_snapshot"
    assert DebugView.SSRT_OCCLUDER_DEPTH == "ssrt_occluder_depth"
    assert DebugView.HI_Z_MIP_0 == "hi_z_mip_0"
    assert DebugView.HI_Z_MIP_ACTIVE == "hi_z_mip_active"
    assert DebugView.WORLD_NORMALS == "world_normals"
    assert DebugView.MATERIAL == "material"
    assert DebugView.DEPTH_DELTA == "depth_delta"
    assert DebugView.COMBINED_CONFIDENCE == "combined_confidence"
    assert DebugView.TRAVERSAL_DIAGNOSTICS == "traversal_diagnostics"


def test_debug_view_settings_hiz_mip_default():
    """DebugViewSettings hiz_mip defaults to 0."""
    s = DebugViewSettings()
    assert s.hiz_mip == 0


def test_debug_view_ssrt_missing_resource_fallback():
    """SSRT debug views return False (fallback) when resources are missing."""
    dv = DebugVisualization.__new__(DebugVisualization)
    dv.graphics = None
    dv._fullscreen_mesh = None
    dv._programs = {}
    dv._initialized = True

    # All SSRT views with no resources -> fallback
    for view in (
        DebugView.AO_VISIBILITY,
        DebugView.AO_OCCLUSION,
        DebugView.GI_INDIRECT_RADIANCE,
        DebugView.GI_HIT_CONFIDENCE,
        DebugView.SSR_REFLECTION_RADIANCE,
        DebugView.SSR_HIT_CONFIDENCE,
        DebugView.REFRACTION_RADIANCE,
        DebugView.OPAQUE_HDR,
        DebugView.NET_SSRT_CONTRIBUTION,
        DebugView.DIRECT_RADIANCE_SNAPSHOT,
        DebugView.SSRT_OCCLUDER_DEPTH,
        DebugView.HI_Z_MIP_0,
        DebugView.HI_Z_MIP_ACTIVE,
        DebugView.WORLD_NORMALS,
        DebugView.MATERIAL,
        DebugView.DEPTH_DELTA,
        DebugView.COMBINED_CONFIDENCE,
        DebugView.TRAVERSAL_DIAGNOSTICS,
    ):
        result = dv.render(view, {}, DebugViewSettings(), output_target=None)
        assert result is False, f"{view.value} should return False with no resources"


def test_debug_view_ssrt_partial_resources_fallback():
    """SSRT debug views return False when only some resources are missing."""
    dv = DebugVisualization.__new__(DebugVisualization)
    dv.graphics = None
    dv._fullscreen_mesh = None
    dv._programs = {}
    dv._initialized = True

    # NET_SSRT_CONTRIBUTION needs both opaque_hdr and direct_radiance
    result = dv.render(
        DebugView.NET_SSRT_CONTRIBUTION,
        {"opaque_hdr": object()},
        DebugViewSettings(),
        output_target=None,
    )
    assert result is False

    result = dv.render(
        DebugView.NET_SSRT_CONTRIBUTION,
        {"direct_radiance": object()},
        DebugViewSettings(),
        output_target=None,
    )
    assert result is False

    # DEPTH_DELTA needs both occluder_depth and depth
    result = dv.render(
        DebugView.DEPTH_DELTA,
        {"occluder_depth": object()},
        DebugViewSettings(),
        output_target=None,
    )
    assert result is False

    # HI_Z_MIP_ACTIVE with empty hiz_targets list
    result = dv.render(
        DebugView.HI_Z_MIP_ACTIVE,
        {"hiz_targets": []},
        DebugViewSettings(),
        output_target=None,
    )
    assert result is False


def test_debug_view_ssrt_partial_resources_renders():
    """SSRT debug views render when required resources are present (structural, no GPU)."""
    dv = DebugVisualization.__new__(DebugVisualization)
    dv.graphics = None
    dv._fullscreen_mesh = None
    dv._programs = {}
    dv._initialized = True

    # With programs not compiled, render() returns False because prog is None
    # even with resources present. This tests the resource-checking logic.
    result = dv.render(
        DebugView.AO_VISIBILITY,
        {"ambient_visibility": object()},
        DebugViewSettings(),
        output_target=None,
    )
    assert result is False  # No program compiled -> False

    # AO_OCCLUSION with resource but no program
    result = dv.render(
        DebugView.AO_OCCLUSION,
        {"ambient_visibility": object()},
        DebugViewSettings(),
        output_target=None,
    )
    assert result is False


def test_debug_view_count():
    """Total number of DebugView enum values (sanity check)."""
    values = list(DebugView)
    assert len(values) == 27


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


# --------------------------------------------------------------------------- #
# Display contracts: compute_render_size and Graphics.apply_display_config
# --------------------------------------------------------------------------- #


def test_compute_render_size_none_scale():
    assert compute_render_size(1280, 720, 1.0) == (1280, 720)


def test_compute_render_size_075x():
    assert compute_render_size(1280, 720, 0.75) == (960, 540)


def test_compute_render_size_150x():
    assert compute_render_size(1280, 720, 1.5) == (1920, 1080)


def test_compute_render_size_alignment():
    w, h = compute_render_size(1280, 720, 0.75, align=16)
    assert w % 16 == 0
    assert h % 16 == 0


def test_compute_render_size_clamp_non_positive():
    assert compute_render_size(0, 720, 1.0) == (1, 720)
    assert compute_render_size(1280, 0, 1.0) == (1280, 1)
    assert compute_render_size(-10, -10, 1.0) == (1, 1)


class _ApplyPresenter:
    """Test double that records apply_display_config calls."""

    def __init__(self) -> None:
        self.applied: list[DisplayConfig] = []

    def apply_display_config(self, config: DisplayConfig) -> DisplayMetrics:
        self.applied.append(config)
        return DisplayMetrics(
            window_size=(config.window_width, config.window_height),
            drawable_size=(config.window_width, config.window_height),
            render_size=(config.window_width, config.window_height),
            generation=1,
            active_vsync=config.effective_vsync_mode,
            active_window_mode=config.window_mode.kind,
        )


class _ResizeOnlyPresenter:
    """Test double that only implements resize_window."""

    def __init__(self) -> None:
        self.resized: tuple[int, int] | None = None

    def resize_window(self, width: int, height: int) -> None:
        self.resized = (width, height)


class _PresentOnlyPresenter:
    """Presenter that only implements present() - fallback path."""

    def present(self) -> None:
        pass


def _recording_device_resize(gfx, monkeypatch):
    """Monkeypatch gfx.device.resize to record calls; return the call list."""
    resize_calls: list[tuple[int, int]] = []
    real_resize = gfx.device.resize

    def recording_resize(w: int, h: int) -> None:
        resize_calls.append((w, h))
        return real_resize(w, h)

    monkeypatch.setattr(gfx.device, "resize", recording_resize)
    return resize_calls


def test_apply_display_config_ordering_and_generation(monkeypatch):
    """apply_display_config calls presenter before device.resize; generation monotonic."""
    import engine

    app = engine.Application(engine.AppConfig(name="display-order", headless=True))
    gfx = app.start_graphics(headless=True)
    presenter = _ApplyPresenter()
    gfx._presenter = presenter
    resize_calls = _recording_device_resize(gfx, monkeypatch)

    try:
        config = DisplayConfig(window_width=1920, window_height=1080)
        metrics1 = gfx.apply_display_config(config)
        assert metrics1.generation == 1
        assert len(presenter.applied) == 1
        assert presenter.applied[0] is config
        # Presenter apply was called before device.resize
        assert resize_calls[0] == (1920, 1080)

        # Second call increments generation monotonically
        config2 = DisplayConfig(window_width=640, window_height=480)
        metrics2 = gfx.apply_display_config(config2)
        assert metrics2.generation == 2
        assert resize_calls[-1] == (640, 480)
    finally:
        gfx.shutdown()
        app.shutdown()


def test_apply_display_config_resize_only_presenter(monkeypatch):
    """Presenter with only resize_window gets fallback metrics after resize."""
    import engine

    app = engine.Application(
        engine.AppConfig(name="display-resize-only", headless=True)
    )
    gfx = app.start_graphics(headless=True)
    presenter = _ResizeOnlyPresenter()
    gfx._presenter = presenter
    resize_calls = _recording_device_resize(gfx, monkeypatch)

    try:
        config = DisplayConfig(window_width=640, window_height=480)
        metrics = gfx.apply_display_config(config)
        assert presenter.resized == (640, 480)
        assert metrics.window_size == (640, 480)
        assert metrics.drawable_size == (640, 480)
        assert metrics.generation == 1
        assert resize_calls[0] == (640, 480)
    finally:
        gfx.shutdown()
        app.shutdown()


def test_apply_display_config_present_only_fallback(monkeypatch):
    """When presenter only implements present(), fallback metrics are built."""
    import engine

    app = engine.Application(
        engine.AppConfig(name="display-present-only", headless=True)
    )
    gfx = app.start_graphics(headless=True)
    presenter = _PresentOnlyPresenter()
    gfx._presenter = presenter
    resize_calls = _recording_device_resize(gfx, monkeypatch)

    try:
        config = DisplayConfig(window_width=640, window_height=480)
        metrics = gfx.apply_display_config(config)
        assert metrics.window_size == (640, 480)
        assert metrics.drawable_size == (640, 480)
        assert metrics.generation == 1
        assert resize_calls[0] == (640, 480)
    finally:
        gfx.shutdown()
        app.shutdown()


def test_apply_display_config_renders_smaller(monkeypatch):
    """0.75x scaling produces a smaller render_size than drawable_size."""
    import engine

    app = engine.Application(engine.AppConfig(name="display-scale", headless=True))
    gfx = app.start_graphics(headless=True)
    presenter = _ApplyPresenter()
    gfx._presenter = presenter
    resize_calls = _recording_device_resize(gfx, monkeypatch)

    try:
        config = DisplayConfig(
            window_width=1280,
            window_height=720,
            scaling=ScalingMode(kind="fractional", scale=0.75),
        )
        metrics = gfx.apply_display_config(config)
        assert metrics.render_size == (960, 540)
        assert metrics.drawable_size == (1280, 720)
        assert metrics.generation == 1
    finally:
        gfx.shutdown()
        app.shutdown()


# --------------------------------------------------------------------------- #
# W3-5: resize_targets coordinated rebuild and presentation scaling hooks
# --------------------------------------------------------------------------- #

from pymordial_renderer import (
    FirstPartyRenderer,
    RendererSettings,
    PresentationPipeline,
    PresentationMode,
)


def _make_renderer(headless=True):
    import engine

    app = engine.Application(engine.AppConfig(name="resize-targets", headless=headless))
    gfx = app.start_graphics(headless=headless)
    ecs = engine.World()
    renderer = FirstPartyRenderer(gfx, ecs, RendererSettings())
    renderer.initialize()
    return app, gfx, renderer


def test_resize_targets_noop_dedup():
    """Same (size, scale, generation) skips rebuild and keeps target objects."""
    app, gfx, renderer = _make_renderer()
    try:
        dw, dh = gfx.width, gfx.height
        rw1, rh1 = renderer.resize_targets(dw, dh, render_scale=1.0, generation=1)
        assert (rw1, rh1) == (dw, dh)
        hdr_first = renderer._hdr_target
        geaa_first = renderer._geaa_target

        # Identical state -> no-op, same target objects.
        rw2, rh2 = renderer.resize_targets(dw, dh, render_scale=1.0, generation=1)
        assert (rw2, rh2) == (rw1, rh1)
        assert renderer._hdr_target is hdr_first
        assert renderer._geaa_target is geaa_first
        assert renderer._resize_generation == 1
    finally:
        renderer.shutdown()
        app.shutdown()


def test_resize_targets_monotonic_generation_forces_recreation():
    """A new generation forces recreation even at identical size/scale."""
    app, gfx, renderer = _make_renderer()
    try:
        dw, dh = gfx.width, gfx.height
        renderer.resize_targets(dw, dh, render_scale=1.0, generation=1)
        hdr_gen1 = renderer._hdr_target

        # New generation at same size -> targets recreated.
        renderer.resize_targets(dw, dh, render_scale=1.0, generation=2)
        assert renderer._hdr_target is not hdr_gen1
        assert renderer._resize_generation == 2

        # Same generation again -> no-op.
        hdr_gen2 = renderer._hdr_target
        renderer.resize_targets(dw, dh, render_scale=1.0, generation=2)
        assert renderer._hdr_target is hdr_gen2
    finally:
        renderer.shutdown()
        app.shutdown()


def test_resize_targets_recreation_across_scales():
    """Arbitrary runtime scales (fractional and above 1.0) change render size."""
    app, gfx, renderer = _make_renderer()
    try:
        dw, dh = gfx.width, gfx.height

        # 0.75x fractional -> smaller render target.
        rw1, rh1 = renderer.resize_targets(dw, dh, render_scale=0.75, generation=1)
        assert rw1 < dw and rh1 < dh
        assert rw1 >= 1 and rh1 >= 1

        # 1.5x -> larger render target, larger than 0.75x result.
        rw2, rh2 = renderer.resize_targets(dw, dh, render_scale=1.5, generation=2)
        assert rw2 > dw and rh2 > dh
        assert rw2 > rw1 and rh2 > rh1

        # Back to 1.0 -> drawable size.
        rw3, rh3 = renderer.resize_targets(dw, dh, render_scale=1.0, generation=3)
        assert (rw3, rh3) == (dw, dh)
    finally:
        renderer.shutdown()
        app.shutdown()


def test_resize_targets_preserves_shadow_targets():
    """resize_targets releases size-dependent targets but preserves shadows."""
    app, gfx, renderer = _make_renderer()
    try:
        dw, dh = gfx.width, gfx.height
        shadows_before = list(renderer._shadow_targets)

        renderer.resize_targets(dw // 2, dh // 2, render_scale=1.0, generation=1)

        # Shadow targets should be untouched (same objects).
        assert renderer._shadow_targets == shadows_before
        # Size-dependent targets should exist at new render size.
        assert renderer._hdr_target is not None
        assert renderer._geaa_target is not None
        assert renderer._surface_targets is not None
        assert len(renderer._hiz_targets) > 0
    finally:
        renderer.shutdown()
        app.shutdown()


def test_presentation_present_backward_compatible_signature():
    """present() accepts new optional params with None defaults."""
    import inspect

    sig = inspect.signature(PresentationPipeline.present)
    for name in ("scaling_mode", "color_space", "render_scale"):
        assert name in sig.parameters, f"missing param {name}"
        assert sig.parameters[name].default is None
    # Original params still present.
    for name in (
        "mode", "hdr_texture", "exposure", "tone_mapping_enabled",
        "gamma_correction", "constant_color", "output_target",
    ):
        assert name in sig.parameters, f"missing original param {name}"


class _RecordingDevice:
    """Fake device that records set_uniform calls."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, object]] = []
        self.begin_pass_calls = 0
        self.end_pass_calls = 0

    def begin_pass(self, *args, **kwargs) -> None:
        self.begin_pass_calls += 1

    def end_pass(self) -> None:
        self.end_pass_calls += 1

    def bind_texture(self, *args, **kwargs) -> None:
        pass

    def set_uniform(self, program, name, value) -> None:
        self.calls.append((name, value))

    def draw_indexed(self, *args, **kwargs) -> None:
        pass

    def create_shader(self, stage, source, name=""):
        return object()

    def create_program(self, stages, name=""):
        return object()


class _FakeGraphics:
    def __init__(self) -> None:
        self.width = 1280
        self.height = 720
        self.device = _RecordingDevice()


def test_presentation_present_inv_screen_size_no_scale():
    """Without render_scale, u_InvScreenSize uses gfx dimensions."""
    from pymordial_renderer import PresentationPipeline

    gfx = _FakeGraphics()
    pp = PresentationPipeline.__new__(PresentationPipeline)
    pp.graphics = gfx
    pp._fullscreen_mesh = object()
    pp._programs = {
        "hdr_input": object(),
        "constant": object(),
        "gradient": object(),
    }
    pp._initialized = True
    dev: _RecordingDevice = gfx.device

    pp.present(
        PresentationMode.HDR_INPUT,
        None,
        1.0,
        True,
        True,
        (1.0, 0.0, 1.0, 1.0),
    )
    inv = [v for n, v in dev.calls if n == "u_InvScreenSize"]
    assert inv == [(1.0 / 1280, 1.0 / 720)]


def test_presentation_present_inv_screen_size_with_scale():
    """render_scale adjusts u_InvScreenSize to render-buffer dimensions."""
    from pymordial_renderer import PresentationPipeline

    gfx = _FakeGraphics()
    pp = PresentationPipeline.__new__(PresentationPipeline)
    pp.graphics = gfx
    pp._fullscreen_mesh = object()
    pp._programs = {
        "hdr_input": object(),
        "constant": object(),
        "gradient": object(),
    }
    pp._initialized = True
    dev: _RecordingDevice = gfx.device

    pp.present(
        PresentationMode.HDR_INPUT,
        None,
        1.0,
        True,
        True,
        (1.0, 0.0, 1.0, 1.0),
        render_scale=0.75,
    )
    inv = [v for n, v in dev.calls if n == "u_InvScreenSize"]
    expected = (1.0 / 1280 / 0.75, 1.0 / 720 / 0.75)
    assert inv == [expected]


def test_presentation_present_color_space_guard():
    """Pre-encoded srgb color space skips tone mapping and gamma."""
    from pymordial_renderer import PresentationPipeline

    gfx = _FakeGraphics()
    pp = PresentationPipeline.__new__(PresentationPipeline)
    pp.graphics = gfx
    pp._fullscreen_mesh = object()
    pp._programs = {
        "hdr_input": object(),
        "constant": object(),
        "gradient": object(),
    }
    pp._initialized = True
    dev: _RecordingDevice = gfx.device

    # color_space="srgb" -> tone map and gamma disabled.
    dev.calls.clear()
    pp.present(
        PresentationMode.HDR_INPUT,
        None,
        1.0,
        True,
        True,
        (1.0, 0.0, 1.0, 1.0),
        color_space="srgb",
    )
    tone = [v for n, v in dev.calls if n == "u_ToneMapEnabled"]
    gamma = [v for n, v in dev.calls if n == "u_GammaEnabled"]
    assert tone == [0]
    assert gamma == [0]

    # color_space=None -> defaults apply (tone map + gamma enabled).
    dev.calls.clear()
    pp.present(
        PresentationMode.HDR_INPUT,
        None,
        1.0,
        True,
        True,
        (1.0, 0.0, 1.0, 1.0),
    )
    tone = [v for n, v in dev.calls if n == "u_ToneMapEnabled"]
    gamma = [v for n, v in dev.calls if n == "u_GammaEnabled"]
    assert tone == [1]
    assert gamma == [1]


# --------------------------------------------------------------------------- #
# Presenter resize contract
# --------------------------------------------------------------------------- #

from unittest.mock import MagicMock, patch


def test_presenter_resize_window_ignores_non_positive():
    """resize_window ignores non-positive dimensions."""
    from pymordial_input_pygame.device import PygameWindowPresenter

    presenter = PygameWindowPresenter()
    with patch(
        "pymordial_input_pygame.device.pygame.display.set_mode"
    ) as mock_set_mode:
        presenter.resize_window(0, 720)
        presenter.resize_window(1280, 0)
        presenter.resize_window(-10, -10)
        mock_set_mode.assert_not_called()


def test_presenter_resize_window_calls_set_mode():
    """resize_window calls set_mode with DOUBLEBUF | OPENGL | RESIZABLE."""
    import pygame

    from pymordial_input_pygame.device import PygameWindowPresenter

    presenter = PygameWindowPresenter()
    with patch(
        "pymordial_input_pygame.device.pygame.display.set_mode"
    ) as mock_set_mode:
        presenter.resize_window(1920, 1080)
        mock_set_mode.assert_called_once_with(
            (1920, 1080),
            pygame.DOUBLEBUF | pygame.OPENGL | getattr(pygame, "RESIZABLE", 0),
        )


def test_presenter_apply_display_config_returns_metrics():
    """apply_display_config returns populated DisplayMetrics."""
    from engine.graphics.device import DisplayConfig, DisplayMetrics
    from pymordial_input_pygame.device import PygameWindowPresenter

    presenter = PygameWindowPresenter()
    config = DisplayConfig(window_width=1920, window_height=1080, vsync=True)

    mock_surface = MagicMock()
    mock_surface.get_size.return_value = (1920, 1080)

    with patch(
        "pymordial_input_pygame.device.pygame.display.set_mode"
    ), patch(
        "pymordial_input_pygame.device.pygame.display.set_swap_interval",
        create=True,
    ), patch(
        "pymordial_input_pygame.device.pygame.display.get_surface",
        return_value=mock_surface,
    ), patch(
        "pymordial_input_pygame.device.pygame.display.get_current_refresh_rate",
        return_value=60,
    ):
        metrics = presenter.apply_display_config(config)

    assert isinstance(metrics, DisplayMetrics)
    assert metrics.window_size == (1920, 1080)
    assert metrics.drawable_size == (1920, 1080)
    assert metrics.generation == 1
    assert metrics.active_refresh_hz == 60.0


def test_presenter_apply_display_config_prefers_sdl_window_size():
    """Resize metrics use SDL window size when cached GL surface is stale."""
    from engine.graphics.device import DisplayConfig, ScalingMode
    from pymordial_input_pygame.device import PygameWindowPresenter

    presenter = PygameWindowPresenter()
    mock_surface = MagicMock()
    mock_surface.get_size.return_value = (1280, 720)  # stale cached size

    with patch(
        "pymordial_input_pygame.device.pygame.display.set_mode"
    ), patch(
        "pymordial_input_pygame.device.pygame.display.set_swap_interval",
        create=True,
    ), patch(
        "pymordial_input_pygame.device.pygame.display.get_surface",
        return_value=mock_surface,
    ), patch(
        "pymordial_input_pygame.device.pygame.display.get_window_size",
        return_value=(800, 600),
    ), patch(
        "pymordial_input_pygame.device.pygame.display.get_current_refresh_rate",
        return_value=60,
    ):
        metrics = presenter.apply_display_config(
            DisplayConfig(
                window_width=800,
                window_height=600,
                scaling=ScalingMode(kind="fractional", scale=0.75),
            )
        )

    assert metrics.window_size == (800, 600)
    assert metrics.drawable_size == (800, 600)
    assert metrics.render_size == (600, 450)


def test_presenter_apply_display_config_monotonic_generation():
    """apply_display_config increments generation monotonically."""
    from engine.graphics.device import DisplayConfig
    from pymordial_input_pygame.device import PygameWindowPresenter

    presenter = PygameWindowPresenter()

    mock_surface = MagicMock()
    mock_surface.get_size.return_value = (1280, 720)

    with patch(
        "pymordial_input_pygame.device.pygame.display.set_mode"
    ), patch(
        "pymordial_input_pygame.device.pygame.display.set_swap_interval",
        create=True,
    ), patch(
        "pymordial_input_pygame.device.pygame.display.get_surface",
        return_value=mock_surface,
    ), patch(
        "pymordial_input_pygame.device.pygame.display.get_current_refresh_rate",
        return_value=60,
    ):
        m1 = presenter.apply_display_config(
            DisplayConfig(window_width=1280, window_height=720)
        )
        m2 = presenter.apply_display_config(
            DisplayConfig(window_width=1920, window_height=1080)
        )
        m3 = presenter.apply_display_config(
            DisplayConfig(window_width=1280, window_height=720)
        )

    assert m1.generation == 1
    assert m2.generation == 2
    assert m3.generation == 3


def test_input_device_pending_resize_drain():
    """pending_resize and drain_pending_resize work without pygame."""
    from pymordial_input_pygame.device import PygameInputDevice

    device = PygameInputDevice.__new__(PygameInputDevice)
    device._pending_resize = None

    assert device.pending_resize is None
    assert device.drain_pending_resize() is None

    device._pending_resize = (1920, 1080)
    assert device.pending_resize == (1920, 1080)
    assert device.drain_pending_resize() == (1920, 1080)
    assert device.pending_resize is None


# --------------------------------------------------------------------------- #
# Native overlay renderer: atlas, projection, draw/state, resize, dev gating
# --------------------------------------------------------------------------- #


def test_bitmap_font_atlas_layout_and_alpha():
    """Atlas upload data has expected dimensions, white cell, and glyph alpha."""
    from pymordial_renderer.overlay import (
        ATLAS_HEIGHT,
        ATLAS_WIDTH,
        CELL_SIZE,
        GLYPH_H,
        GLYPH_W,
        build_bitmap_font_atlas,
        glyph_uv,
        white_uv,
    )

    data = build_bitmap_font_atlas()
    assert len(data) == ATLAS_WIDTH * ATLAS_HEIGHT * 4
    # Cell 0 is opaque white (used for solid panel/rect quads).
    for y in range(CELL_SIZE):
        for x in range(CELL_SIZE):
            idx = (y * ATLAS_WIDTH + x) * 4
            assert tuple(data[idx:idx + 4]) == (255, 255, 255, 255)

    # Glyph 'A' cell must contain opaque white pixels and transparent pixels.
    cell = 1 + (ord("A") - 32)
    col = cell % 16
    row = cell // 16
    ox = col * CELL_SIZE + 1
    oy = row * CELL_SIZE
    alphas = []
    for gy in range(GLYPH_H):
        for gx in range(GLYPH_W):
            idx = ((oy + gy) * ATLAS_WIDTH + ox + gx) * 4
            r, g, b, a = data[idx:idx + 4]
            if a:
                assert (r, g, b, a) == (255, 255, 255, 255)
            alphas.append(a)
    assert max(alphas) == 255
    assert min(alphas) == 0

    u0, v0, u1, v1 = glyph_uv("A")
    assert 0.0 <= u0 < u1 <= 1.0
    assert 0.0 <= v0 < v1 <= 1.0
    assert glyph_uv("a") == glyph_uv("A")  # lowercase maps to uppercase glyph
    assert glyph_uv(" ") == (0.0, 0.0, 0.0, 0.0)
    wu, wv = white_uv()
    assert 0.0 < wu < 1.0 and 0.0 < wv < 1.0


def test_overlay_ortho_projection_maps_pixels_to_ndc():
    """Orthographic projection maps top-left pixel space to NDC."""
    from pymordial_renderer import ortho_projection

    m = ortho_projection(800, 600)
    assert m.shape == (4, 4)

    def project(x, y):
        v = m @ np.array([x, y, 0.0, 1.0], dtype=np.float32)
        return float(v[0]), float(v[1])

    assert np.allclose(project(0, 0), (-1.0, 1.0))
    assert np.allclose(project(800, 600), (1.0, -1.0))
    assert np.allclose(project(400, 300), (0.0, 0.0))


def test_overlay_geometry_batches_quads_with_clipping():
    """Overlay geometry batches panel + glyph quads and clips to bounds."""
    from pymordial_renderer import (
        OverlayPanel,
        OverlayRenderer,
        OverlaySubmission,
        compute_panel_rects,
    )

    renderer = OverlayRenderer(None)
    submission = OverlaySubmission(
        mode="basic",
        panels=(
            OverlayPanel(title="TEST", lines=("ABC", "123")),
            OverlayPanel(title="SECOND", lines=("OK",)),
        ),
    )
    vertices, indices = renderer.build_submission_geometry(submission, 320, 200)
    assert indices
    assert len(indices) % 6 == 0
    assert len(vertices) % 8 == 0
    quad_count = len(indices) // 6
    assert quad_count > 10  # 2 panels * 5 rects + glyphs
    assert len(vertices) // 8 == quad_count * 4

    xs = vertices[0::8]
    ys = vertices[1::8]
    assert min(xs) >= 0.0 and max(xs) <= 320.0
    assert min(ys) >= 0.0 and max(ys) <= 200.0
    alphas = {round(vertices[i + 7], 3) for i in range(0, len(vertices), 8)}
    assert any(0.0 < a < 1.0 for a in alphas)  # translucent panel background
    assert 1.0 in alphas

    # Resize to a small framebuffer: rects stay inside bounds and recompute.
    rects_large = compute_panel_rects(submission, 800, 600)
    rects_small = compute_panel_rects(submission, 120, 60)
    assert rects_large != rects_small
    for rect in rects_small:
        x, y, w, h = rect
        assert 0 <= x and x + w <= 120
        assert 0 <= y and y + h <= 600
        assert w >= 1 and h >= 1
    small_vertices, small_indices = renderer.build_submission_geometry(
        submission, 120, 60
    )
    assert small_indices
    assert min(small_vertices[0::8]) >= 0.0
    assert max(small_vertices[0::8]) <= 120.0
    assert max(small_vertices[1::8]) <= 60.0


def _make_overlay_renderer(dev_enabled=True):
    import engine
    from pymordial_developer import DeveloperModule
    from pymordial_renderer import FirstPartyRenderer, RendererSettings

    app = engine.Application(engine.AppConfig(name="overlay-test", headless=True))
    gfx = app.start_graphics(headless=True)
    ecs = engine.World()
    module = DeveloperModule(dev_enabled=dev_enabled)
    renderer = FirstPartyRenderer(
        gfx,
        ecs,
        RendererSettings(),
        overlay_provider=module if dev_enabled else module,
    )
    renderer.initialize()
    return app, gfx, renderer, module


def test_renderer_overlay_draw_invocation_viewport_scissor_and_atlas(monkeypatch):
    """Renderer submits dev overlay, draws with framebuffer viewport/scissor,
    creates the font atlas, and restores graphics state afterwards."""
    app, gfx, renderer, module = _make_overlay_renderer(dev_enabled=True)
    try:
        module.cycle_overlay()  # basic
        calls = []
        real_render = renderer.overlay_renderer.render_submission

        def spy(submission, width, height, *, scissor=None):
            calls.append((submission, width, height, scissor))
            return real_render(submission, width, height, scissor=scissor)

        monkeypatch.setattr(renderer.overlay_renderer, "render_submission", spy)

        before_viewport = tuple(gfx.device._ctx.viewport)
        before_blend = gfx.device._blend_enabled
        before_depth = gfx.device._depth_enabled
        before_cull = gfx.device._cull_enabled

        renderer._render_dev_overlay()

        assert len(calls) == 1
        submission, width, height, scissor = calls[0]
        assert width == gfx.framebuffer_width == 1280
        assert height == gfx.framebuffer_height == 720
        assert scissor == (0, 0, 1280, 720)
        assert submission.mode == "basic"
        assert "DEV OVERLAY" in submission.panels[0].title
        assert renderer.last_overlay_submission is not None
        assert renderer.overlay_renderer.last_draw_calls == 1
        assert renderer.overlay_renderer.last_quad_count > 5
        assert renderer.overlay_renderer.last_viewport == (0, 0, 1280, 720)
        assert renderer.overlay_renderer.last_scissor == (0, 0, 1280, 720)
        assert renderer.overlay_renderer.atlas_texture is not None
        assert renderer.overlay_renderer.program is not None
        assert renderer.overlay_renderer.mesh is not None
        assert len(renderer.overlay_renderer.atlas_rgba) > 0
        assert renderer.diagnostics.draw_submissions >= 1

        # State restored after overlay pass.
        assert tuple(gfx.device._ctx.viewport) == before_viewport
        assert gfx.device._scissor_active is False
        assert gfx.device._blend_enabled == before_blend
        assert gfx.device._depth_enabled == before_depth
        assert gfx.device._cull_enabled == before_cull

        # Detailed mode adds extra status lines.
        module.cycle_overlay()
        calls.clear()
        renderer._render_dev_overlay()
        assert calls and calls[0][0].mode == "detailed"
        detailed_lines = "\n".join(calls[0][0].panels[0].lines)
        assert "SCALE:" in detailed_lines
        assert "VSYNC:" in detailed_lines

        # F2 and F3 panels also flow through the same draw path.
        module.cycle_overlay()  # off
        module.toggle_graphics_panel()
        calls.clear()
        renderer._render_dev_overlay()
        assert "GRAPHICS" in calls[0][0].panels[0].title
        module.toggle_graphics_panel()
        module.toggle_module_panel()
        calls.clear()
        renderer._render_dev_overlay()
        assert "MODULE" in calls[0][0].panels[0].title

        # Turning every panel off clears per-frame draw stats.
        module.toggle_module_panel()
        renderer._render_dev_overlay()
        assert renderer.last_overlay_submission is None
        assert renderer.overlay_renderer.last_draw_calls == 0
        assert renderer.overlay_renderer.last_quad_count == 0
        assert renderer.overlay_renderer.last_viewport is None
        assert renderer.overlay_renderer.last_scissor is None
    finally:
        renderer.shutdown()
        app.shutdown()


def test_renderer_overlay_release_mode_produces_no_data_or_draws():
    """Dev-disabled/off overlay submits no data and issues no overlay draw."""
    app, gfx, renderer, module = _make_overlay_renderer(dev_enabled=False)
    try:
        module._overlay_mode = "detailed"  # even if forced, gate stays off
        renderer._render_dev_overlay()
        assert renderer.last_overlay_submission is None
        assert renderer.overlay_renderer._initialized is False
        assert renderer.overlay_renderer.last_draw_calls == 0
        assert renderer.overlay_renderer.atlas_texture is None
    finally:
        renderer.shutdown()
        app.shutdown()

    app, gfx, renderer, module = _make_overlay_renderer(dev_enabled=True)
    try:
        renderer._render_dev_overlay()  # all panels off
        assert renderer.last_overlay_submission is None
        assert renderer.overlay_renderer._initialized is False
        assert renderer.overlay_renderer.last_draw_calls == 0
    finally:
        renderer.shutdown()
        app.shutdown()


def test_overlay_draw_order_after_presentation_before_end_frame(monkeypatch):
    """Overlay draws after presentation.present() and before end_frame()."""
    import engine

    app, gfx, renderer, module = _make_overlay_renderer(dev_enabled=True)
    try:
        module.cycle_overlay()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 3.0, 8.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        view = renderer.create_view(camera)
        order = []

        real_present = renderer.presentation.present

        def present_spy(*args, **kwargs):
            order.append("present")
            return real_present(*args, **kwargs)

        real_dev_overlay = renderer._render_dev_overlay

        def dev_overlay_spy():
            order.append("overlay")
            return real_dev_overlay()

        def end_frame_spy():
            order.append("end_frame")

        monkeypatch.setattr(renderer.presentation, "present", present_spy)
        monkeypatch.setattr(renderer, "_render_dev_overlay", dev_overlay_spy)
        monkeypatch.setattr(gfx, "end_frame", end_frame_spy)

        renderer.render_frame(view)

        assert order == ["present", "overlay", "end_frame"]
        assert renderer.overlay_renderer.last_draw_calls == 1
    finally:
        renderer.shutdown()
        app.shutdown()


def test_overlay_projection_and_snapshot_update_on_resize():
    """Display resize updates dimensions used by overlay projection/clipping."""
    from engine.graphics.device import ColorSpace, ScalingMode

    app, gfx, renderer, module = _make_overlay_renderer(dev_enabled=True)
    try:
        module.cycle_overlay()
        module.cycle_overlay()  # detailed
        renderer._render_dev_overlay()
        assert renderer.overlay_renderer.last_viewport == (0, 0, 1280, 720)

        config = DisplayConfig(
            window_width=800,
            window_height=600,
            scaling=ScalingMode(kind="fractional", scale=0.75),
            vsync=False,
            color_space=ColorSpace(name="linear"),
        )
        metrics = gfx.apply_display_config(config)
        assert gfx.display_width == 800
        assert gfx.display_height == 600
        assert gfx.framebuffer_width == 800
        assert gfx.framebuffer_height == 600
        assert gfx.render_width == 600
        assert gfx.render_height == 450
        assert metrics.render_size == (600, 450)

        renderer._render_dev_overlay()
        assert renderer.overlay_renderer.last_viewport == (0, 0, 800, 600)
        assert renderer.overlay_renderer.last_scissor == (0, 0, 800, 600)
        submission = renderer.last_overlay_submission
        assert submission is not None
        lines = "\n".join(submission.panels[0].lines)
        assert "DISPLAY: 800X600" in lines
        assert "FRAMEBUFFER: 800X600" in lines
        assert "RENDER: 600X450" in lines
        assert "SCALE: 0.75X" in lines
        assert "VSYNC: OFF" in lines
        assert "COLOR SPACE: LINEAR" in lines
    finally:
        renderer.shutdown()
        app.shutdown()


def test_resize_display_config_preserves_render_settings():
    """Draining VIDEORESIZE preserves render_scale/vsync/color_space."""
    from playability_testbed.game import resize_display_config

    current = DisplayConfig(
        window_width=1280,
        window_height=720,
        window_mode=WindowMode(borderless=True),
        scaling=ScalingMode(kind="fractional", scale=0.75),
        color_space=ColorSpace(name="linear"),
        vsync=False,
        max_refresh_hz=144.0,
    )
    resized = resize_display_config(current, 1024, 768)
    assert resized.window_width == 1024
    assert resized.window_height == 768
    assert resized.scaling == current.scaling
    assert resized.vsync == current.vsync is False
    assert resized.color_space == current.color_space
    assert resized.window_mode == current.window_mode
    assert resized.max_refresh_hz == 144.0


# --------------------------------------------------------------------------- #
# AAA Window & Display System contracts
# --------------------------------------------------------------------------- #


def test_window_mode_kind_and_effective_scale_and_vsync():
    """WindowMode, resolve_effective_scale, and resolve_vsync_mode behave accurately."""
    from engine.graphics.device import (
        resolve_effective_scale,
        resolve_vsync_mode,
    )

    assert WindowMode().kind == "windowed"
    assert WindowMode(borderless=True).kind == "borderless"
    assert WindowMode(fullscreen=True).kind == "borderless"
    assert WindowMode(fullscreen=True, exclusive=True).kind == "fullscreen"

    # kind="none" must ignore stale scale factor
    assert resolve_effective_scale(ScalingMode(kind="none", scale=0.5)) == 1.0
    assert resolve_effective_scale(ScalingMode(kind="fractional", scale=0.75)) == 0.75
    assert resolve_effective_scale(ScalingMode(kind="fractional", scale=0.05)) == 0.25
    assert resolve_effective_scale(ScalingMode(kind="fractional", scale=10.0)) == 4.0

    assert resolve_vsync_mode(True) == "on"
    assert resolve_vsync_mode(False) == "off"
    assert resolve_vsync_mode(False, "adaptive") == "adaptive"

    cfg = DisplayConfig(vsync=True, vsync_mode="adaptive", fps_limit=144.0)
    assert cfg.effective_vsync_mode == "adaptive"
    assert cfg.vsync is True
    updated = cfg.with_updates(vsync_mode="off")
    assert updated.effective_vsync_mode == "off"
    assert updated.vsync is False
    assert updated.fps_limit == 144.0


def test_compute_letterbox_viewport_and_display_capabilities():
    """Aspect-preserving viewport math and DisplayCapabilities filtering."""
    from engine.graphics.device import (
        DisplayCapabilities,
        DisplayMode,
        compute_letterbox_viewport,
    )

    # Matching aspect -> full drawable
    assert compute_letterbox_viewport(1280, 720, 960, 540) == (0, 0, 1280, 720)
    # Pillarbox (wide drawable, 4:3 render)
    px, py, pw, ph = compute_letterbox_viewport(1920, 1080, 1024, 768)
    assert py == 0 and ph == 1080 and pw == 1440 and px == 240
    # Letterbox (tall drawable, 16:9 render)
    lx, ly, lw, lh = compute_letterbox_viewport(1280, 1024, 1280, 720)
    assert lx == 0 and lw == 1280 and lh == 720 and ly == 152

    caps = DisplayCapabilities.from_dict({
        "desktop_size": (2560, 1440),
        "desktop_refresh_hz": 144.0,
        "display_count": 2,
        "supported_modes": [
            DisplayMode(1920, 1080, 60.0),
            DisplayMode(1920, 1080, 144.0),
            DisplayMode(2560, 1440, 144.0),
        ],
    })
    assert caps.display_count == 2
    assert caps.resolutions == ((1920, 1080), (2560, 1440))
    assert caps.refresh_rates_for_resolution(1920, 1080) == (60.0, 144.0)
    assert caps.refresh_rates_for_resolution(2560, 1440) == (144.0,)


def test_frame_pacer_unlimited_and_paced():
    """FramePacer skips when unlimited and paces accurately with hybrid wait."""
    from engine.graphics.device import FramePacer

    pacer = FramePacer(target_fps=0.0)
    assert pacer.wait() == 0.0

    t = [0.0]
    sleeps = []

    def fake_clock():
        return t[0]

    def fake_sleep(dt):
        sleeps.append(dt)
        t[0] += dt

    pacer = FramePacer(target_fps=100.0, spin_threshold_s=0.001)
    # Force spin exit by advancing clock past deadline once sleep completes.
    def spin_clock():
        val = t[0]
        if sleeps:
            t[0] += 0.0005
        return val

    waited = pacer.wait(clock=spin_clock, sleeper=fake_sleep)
    assert sleeps and abs(sleeps[0] - 0.009) < 1e-6
    assert waited >= 0.009

    # Hitch reset: advancing far past deadline returns immediately with no sleep.
    sleeps.clear()
    t[0] = 5.0
    assert pacer.wait(clock=fake_clock, sleeper=fake_sleep) == 0.0
    assert sleeps == []


def test_graphics_sync_drawable_size_and_setters(monkeypatch):
    """sync_drawable_size never calls presenter; setters preserve other config."""
    import engine

    app = engine.Application(engine.AppConfig(name="display-sync", headless=True))
    gfx = app.start_graphics(headless=True)
    presenter = _ApplyPresenter()
    gfx._presenter = presenter
    resize_calls = _recording_device_resize(gfx, monkeypatch)

    try:
        # Configure non-default settings via convenience setters
        gfx.set_render_scale(0.75)
        gfx.set_vsync("adaptive")
        gfx.set_fps_limit(120.0)
        gfx.set_refresh_rate(144.0)
        assert gfx.display_config.effective_vsync_mode == "adaptive"
        assert gfx.display_config.fps_limit == 120.0
        assert gfx.display_config.max_refresh_hz == 144.0
        assert gfx.frame_pacer.target_fps == 120.0

        # Passive OS resize must NOT call presenter.apply_display_config
        calls_before = len(presenter.applied)
        m = gfx.sync_drawable_size(1600, 900)
        assert len(presenter.applied) == calls_before
        assert m.drawable_size == (1600, 900)
        assert m.render_size == (1200, 675)
        assert m.active_vsync == "adaptive"
        assert m.active_fps_limit == 120.0
        assert resize_calls[-1] == (1600, 900)

        # Minimized (0x0) resize is ignored cleanly
        gen_before = m.generation
        m_min = gfx.sync_drawable_size(0, 0)
        assert m_min.generation == gen_before
        assert m_min.drawable_size == (1600, 900)
    finally:
        gfx.shutdown()
        app.shutdown()


def test_presenter_window_modes_adaptive_vsync_and_skip_redundant_set_mode():
    """PygameWindowPresenter handles modes, adaptive fallback, and skips set_mode."""
    import pygame
    from pymordial_input_pygame.device import PygameWindowPresenter

    presenter = PygameWindowPresenter()
    mock_surface = MagicMock()
    mock_surface.get_size.return_value = (1920, 1080)

    def fake_swap(interval):
        if interval == -1:
            return -1  # simulate unsupported adaptive vsync
        return 0

    with patch(
        "pymordial_input_pygame.device.pygame.display.set_mode"
    ) as mock_set_mode, patch(
        "pymordial_input_pygame.device.pygame.display.set_swap_interval",
        side_effect=fake_swap,
        create=True,
    ), patch(
        "pymordial_input_pygame.device.pygame.display.get_surface",
        return_value=mock_surface,
    ), patch(
        "pymordial_input_pygame.device.pygame.display.get_desktop_sizes",
        return_value=[(2560, 1440)],
        create=True,
    ), patch(
        "pymordial_input_pygame.device.pygame.display.get_current_refresh_rate",
        return_value=144,
    ):
        # 1. Windowed adaptive vsync falls back to standard "on"
        m1 = presenter.apply_display_config(
            DisplayConfig(window_width=1280, window_height=720, vsync_mode="adaptive")
        )
        assert m1.active_window_mode == "windowed"
        assert m1.active_vsync == "on"
        assert mock_set_mode.call_count == 1

        # 2. Vsync-only change must NOT call set_mode again
        m2 = presenter.apply_display_config(
            DisplayConfig(window_width=1280, window_height=720, vsync=False)
        )
        assert m2.active_vsync == "off"
        assert mock_set_mode.call_count == 1

        # 3. Borderless fullscreen picks desktop size and NOFRAME flag
        m3 = presenter.apply_display_config(
            DisplayConfig(
                window_width=1280,
                window_height=720,
                window_mode=WindowMode(fullscreen=True, exclusive=False),
            )
        )
        assert m3.active_window_mode == "borderless"
        assert mock_set_mode.call_count == 2
        args, _ = mock_set_mode.call_args
        assert args[0] == (2560, 1440)
        assert args[1] & getattr(pygame, "NOFRAME", 0)

        # 4. Exclusive fullscreen uses requested size and FULLSCREEN flag
        m4 = presenter.apply_display_config(
            DisplayConfig(
                window_width=1920,
                window_height=1080,
                window_mode=WindowMode(fullscreen=True, exclusive=True),
            )
        )
        assert m4.active_window_mode == "fullscreen"
        assert mock_set_mode.call_count == 3
        args, _ = mock_set_mode.call_args
        assert args[0] == (1920, 1080)
        assert args[1] & getattr(pygame, "FULLSCREEN", 0)


def test_presentation_present_letterbox_and_filter():
    """present() applies letterbox viewport and texture filter when requested."""
    from pymordial_renderer import PresentationPipeline

    class _ViewportDevice(_RecordingDevice):
        def __init__(self) -> None:
            super().__init__()
            self.viewport = None
            self.filter_linear = None

        def set_viewport(self, x, y, w, h) -> None:
            self.viewport = (x, y, w, h)

        def set_texture_filter(self, handle, linear: bool = True) -> None:
            self.filter_linear = linear

    gfx = _FakeGraphics()
    gfx.width = 1920
    gfx.height = 1080
    dev = _ViewportDevice()
    gfx.device = dev

    pp = PresentationPipeline.__new__(PresentationPipeline)
    pp.graphics = gfx
    pp._fullscreen_mesh = object()
    pp._programs = {"hdr_input": object(), "constant": object(), "gradient": object()}
    pp._initialized = True

    pp.present(
        PresentationMode.HDR_INPUT,
        object(),
        1.0,
        True,
        True,
        (1.0, 0.0, 1.0, 1.0),
        upscale_filter="nearest",
        preserve_aspect=True,
        render_size=(1024, 768),
    )
    assert dev.filter_linear is False
    assert dev.viewport == (240, 0, 1440, 1080)


# --------------------------------------------------------------------------- #
# Main-resolution scaling + output refresh configuration
# --------------------------------------------------------------------------- #

from engine.graphics.device import resolve_render_size


def test_resolve_render_size_modes():
    assert resolve_render_size(1920, 1080, ScalingMode(kind="none")) == (1920, 1080)
    assert resolve_render_size(
        1920, 1080, ScalingMode(kind="fractional", scale=0.5)
    ) == (960, 540)
    # Independent internal main resolution, decoupled from the drawable size.
    main = ScalingMode(kind="resolution", scale=1.0, reference_resolution=(1280, 720))
    assert resolve_render_size(3840, 2160, main) == (1280, 720)
    main_scaled = ScalingMode(
        kind="resolution", scale=0.75, reference_resolution=(1920, 1080)
    )
    assert resolve_render_size(3840, 2160, main_scaled) == (1440, 810)


def test_scaling_mode_invalid_reference_resolution_is_dropped():
    assert (
        ScalingMode(kind="resolution", reference_resolution=(0, 720)).reference_resolution
        is None
    )
    assert (
        ScalingMode(kind="resolution", reference_resolution=None).reference_resolution
        is None
    )


def test_display_config_refresh_hz_optional_and_normalized():
    cfg = DisplayConfig(refresh_hz=144.0)
    assert cfg.refresh_hz == 144.0
    assert cfg.with_updates(refresh_hz=240.0).refresh_hz == 240.0
    assert DisplayConfig(refresh_hz=-5.0).refresh_hz == 0.0


def test_graphics_set_main_resolution(monkeypatch):
    import engine

    app = engine.Application(engine.AppConfig(name="main-resolution", headless=True))
    gfx = app.start_graphics(width=1920, height=1080, headless=True)
    gfx._presenter = _ApplyPresenter()
    try:
        metrics = gfx.set_main_resolution(1280, 720)
        assert metrics.drawable_size == (1920, 1080)
        assert metrics.render_size == (1280, 720)
        assert gfx.render_width == 1280
        assert gfx.render_height == 720

        scaled = gfx.set_render_scale(0.75)
        assert scaled.render_size == (960, 540)
        assert gfx.display_config.scaling.reference_resolution == (1280, 720)
    finally:
        gfx.shutdown()
        app.shutdown()


def test_graphics_set_output_refresh_rate(monkeypatch):
    import engine

    app = engine.Application(engine.AppConfig(name="output-refresh", headless=True))
    gfx = app.start_graphics(headless=True)
    gfx._presenter = _ApplyPresenter()
    _recording_device_resize(gfx, monkeypatch)
    try:
        gfx.set_output_refresh_rate(144.0)
        assert gfx.display_config.refresh_hz == 144.0
        assert gfx.display_metrics.render_size == gfx.display_metrics.drawable_size
    finally:
        gfx.shutdown()
        app.shutdown()
