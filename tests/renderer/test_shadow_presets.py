"""Tests for scalable shadow quality presets and cascade scaling."""

import numpy as np
import pytest

from engine.graphics.renderer import ShadowSettings


def test_shadow_quality_presets_scale_features():
    low = ShadowSettings.from_preset("low")
    assert low.enabled is True
    assert low.cascade_count == 1
    assert low.max_shadowed_spot_lights == 0
    assert low.max_shadowed_point_lights == 0

    high = ShadowSettings.from_preset("high")
    assert high.cascade_count == 4
    assert high.max_shadowed_spot_lights == 4
    assert high.max_shadowed_point_lights == 1
    assert high.spot_shadow_resolution >= low.spot_shadow_resolution

    off = ShadowSettings.from_preset("off")
    assert off.enabled is False


def test_shadow_quality_preset_rejects_unknown_name():
    with pytest.raises(ValueError):
        ShadowSettings.from_preset("does-not-exist")


def test_cascade_bias_and_offset_scales_are_padded():
    settings = ShadowSettings.single(
        cascade_bias_scale=(1.0, 2.0),
        cascade_normal_offset_scale=(1.5,),
    )
    assert settings.bias_scales() == (1.0, 2.0, 2.0, 2.0)
    assert settings.normal_offset_scales() == (1.5, 1.5, 1.5, 1.5)
    assert np.all(np.asarray(settings.bias_scales()) > 0.0)
