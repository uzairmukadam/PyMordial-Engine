import numpy as np

from pymordial_renderer import (
    SurfaceDataLayout,
    HiZPyramid,
    Bounds,
    Visibility,
    DisplacementMode,
    DisplacementSettings,
    reference_pom_uv,
    GEAAConfig,
    GEAAQuality,
    internal_edge,
)


def test_surface_data_layout_is_compact_and_semantic():
    layout = SurfaceDataLayout()
    assert layout.depth_format.name == "DEPTH32_FLOAT"
    assert layout.normal_format.name in ("RGBA32_FLOAT", "RGBA16_FLOAT")
    assert layout.identity_format.name == "R32_FLOAT"


def test_surface_targets_allocate_all_semantic_resources():
    import pymordial
    from pymordial_renderer import SurfaceDataTargets
    app = pymordial.Application(pymordial.AppConfig(name="surface-targets", headless=True))
    gfx = app.start_graphics(headless=True)
    targets = SurfaceDataTargets(gfx, 64, 64)
    assert targets.depth.index >= 0
    assert targets.normal.index >= 0
    assert targets.base_color.index >= 0
    assert targets.material.index >= 0
    assert targets.emission.index >= 0
    assert targets.identity.index >= 0
    targets.destroy()
    app.shutdown()


def test_hiz_mip_count_arbitrary_dimensions_and_conservative_reduction():
    hiz = HiZPyramid(1920, 1081)
    dims = hiz.mip_dimensions()
    assert len(dims) == hiz.mip_count
    assert dims[0] == (1920, 1081)
    depth = np.array([[0.8, 0.6], [0.4, 0.9]], dtype=np.float32)
    mips = hiz.build_reference(depth)
    assert mips[1][0, 0] == 0.4
    # Conservative reject polarity: a ray whose depth is smaller than the
    # cell's minimum depth is in front of every surface in the cell, so the
    # cell is empty and can be skipped. A ray at or behind the min depth is
    # fine-tested, not rejected.
    assert not hiz.conservative_reject(0.7, 0.6)  # 0.7 behind min depth 0.6
    assert hiz.conservative_reject(0.5, 0.6)      # 0.5 in front of min depth 0.6


def test_visibility_bounds_frustum_and_invalid_bounds():
    visibility = Visibility()
    valid = Bounds((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    assert visibility.frustum_visible(valid)
    invalid = Bounds((np.nan, 0.0, 0.0), (1.0, 1.0, 1.0))
    assert not visibility.frustum_visible(invalid)


def test_displacement_modes_and_pom_fallback():
    settings = DisplacementSettings(
        mode=DisplacementMode.POM,
        height_scale=0.08,
        min_steps=8,
        max_steps=32,
    )
    settings.validate()
    uv = reference_pom_uv((0.5, 0.5), (0.1, 0.2, 1.0), 0.08, 16)
    assert 0.0 <= uv[0] <= 1.0
    assert 0.0 <= uv[1] <= 1.0
    silhouette = DisplacementSettings(mode=DisplacementMode.SILHOUETTE_POM)
    silhouette.validate()
    assert silhouette.mode is DisplacementMode.SILHOUETTE_POM


def test_geaa_edge_classification_and_fxaa_relationship():
    config = GEAAConfig(GEAAQuality.MEDIUM, fxaa_cleanup=True)
    assert config.enabled
    assert internal_edge(0.2, 0.1, 0)
    assert internal_edge(0.001, 0.1, 1)
    assert not internal_edge(0.0001, 0.1, 0)
