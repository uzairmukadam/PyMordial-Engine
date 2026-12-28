"""Tests for parameterized shadow settings."""

import numpy as np
import pytest

from engine.graphics.renderer import ShadowSettings


def test_shadow_settings_are_parameterized():
    settings = ShadowSettings(
        enabled=True,
        cascade_count=2,
        cascade_splits=(24.0,),
        cascade_resolutions=(1024, 512),
        update_intervals=(1, 1),
        max_distance=128.0,
        filter_mode="pcf",
        pcf_kernel=3,
        max_shadowed_spot_lights=2,
        max_shadowed_point_lights=1,
        spot_shadow_resolution=512,
        point_shadow_resolution=256,
        static_shadow_chunk_size=16.0,
        local_shadow_updates_per_frame=1,
    )
    assert settings.cascade_count == 2
    assert settings.effective_resolutions() == (1024, 512)
    assert settings.max_shadowed_spot_lights == 2
    assert settings.static_shadow_chunk_size == 16.0
    assert settings.local_shadow_updates_per_frame == 1


def test_shadow_settings_reject_invalid_phase3_parameters():
    with pytest.raises(ValueError):
        ShadowSettings(static_shadow_chunk_size=0.0)
    with pytest.raises(ValueError):
        ShadowSettings(local_shadow_updates_per_frame=-1)


def test_per_cascade_filter_modes_are_validated():
    settings = ShadowSettings(
        cascade_count=4,
        cascade_splits=(16.0, 32.0, 64.0),
        cascade_resolutions=(1024, 1024, 1024, 1024),
        update_intervals=(1, 1, 1, 1),
        cascade_filter_modes=("pcss", "pcf", "pcf", "hard"),
    )
    assert settings.effective_filter_modes() == ("pcss", "pcf", "pcf", "hard")
    assert settings.filter_mode_indices() == (2, 1, 1, 0)

    with pytest.raises(ValueError):
        ShadowSettings(
            cascade_count=4,
            cascade_splits=(16.0, 32.0, 64.0),
            cascade_resolutions=(1024, 1024, 1024, 1024),
            update_intervals=(1, 1, 1, 1),
            cascade_filter_modes=("pcf", "pcss", "pcf", "hard"),
        )


def test_cascade_bias_and_offset_scales_are_padded():
    settings = ShadowSettings.single(
        cascade_bias_scale=(1.0, 2.0),
        cascade_normal_offset_scale=(1.5,),
    )
    assert settings.bias_scales() == (1.0, 2.0, 2.0, 2.0)
    assert settings.normal_offset_scales() == (1.5, 1.5, 1.5, 1.5)
    assert np.all(np.asarray(settings.bias_scales()) > 0.0)
