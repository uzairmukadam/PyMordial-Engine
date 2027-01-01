"""Weather and cloud-formation presets owned by the Atmosphere module."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class CloudLayerPreset:
    layer_id: str = "clouds"
    enabled: bool = True
    pattern: str = "cumulus"
    coverage_percent: float = 35.0
    thickness_percent: float = 50.0
    altitude_min: float = 15.0
    altitude_max: float = 45.0
    coverage: float = 0.58
    density_threshold: float = 0.5
    density: float = 0.055
    noise_scale: float = 0.02
    contrast: float = 3.0
    noise_octaves: int = 4
    warp_strength: float = 0.55
    detail_strength: float = 0.1
    erosion_strength: float = 0.06
    vertical_bias: float = 0.0
    vertical_softness: float = 0.3
    noise_style: int = 0
    ambient_multiplier: float = 1.0
    wind_direction: tuple[float, float, float] = (1.0, 0.0, 0.35)
    wind_speed: float = 1.5
    scattering_color: tuple[float, float, float] = (0.92, 0.95, 1.0)
    absorption_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    anisotropy: float = 0.35
    quality: str = "medium"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WeatherPreset:
    name: str
    description: str = ""
    sky: dict[str, Any] = field(default_factory=dict)
    sun_elevation: float | None = None
    sun_azimuth: float | None = None
    ambient_intensity: float | None = None
    sun_light_intensity: float | None = None
    clouds: tuple[CloudLayerPreset, ...] = ()


def _clear_day() -> WeatherPreset:
    return WeatherPreset(
        "Clear Day",
        "Bright blue sky with soft cumulus clouds",
        sky={
            "zenith_color": (0.07, 0.14, 0.34),
            "horizon_color": (0.56, 0.72, 0.92),
            "ground_color": (0.05, 0.07, 0.1),
            "turbidity": 2.0,
            "mie_strength": 0.6,
            "exposure": 1.25,
        },
        sun_elevation=28.0,
        ambient_intensity=0.34,
        sun_light_intensity=3.2,
        clouds=(
            CloudLayerPreset(
                layer_id="cumulus",
                pattern="cumulus",
                coverage_percent=35.0,
                thickness_percent=50.0,
                coverage=0.70,
                density=0.04,
                noise_scale=0.022,
                contrast=3.2,
                vertical_softness=0.32,
            ),
        ),
    )


def _golden_hour() -> WeatherPreset:
    return WeatherPreset(
        "Golden Hour",
        "Warm low sun with glowing cumulus and high cirrus",
        sky={
            "zenith_color": (0.16, 0.12, 0.32),
            "horizon_color": (1.0, 0.55, 0.26),
            "ground_color": (0.07, 0.045, 0.04),
            "turbidity": 3.5,
            "mie_strength": 1.1,
            "exposure": 1.1,
        },
        sun_elevation=12.0,
        ambient_intensity=0.30,
        sun_light_intensity=2.8,
        clouds=(
            CloudLayerPreset(
                layer_id="cumulus",
                pattern="cumulus",
                coverage_percent=40.0,
                thickness_percent=50.0,
                altitude_min=18.0,
                altitude_max=55.0,
                coverage=0.66,
                density=0.04,
                noise_scale=0.02,
                scattering_color=(1.0, 0.82, 0.66),
            ),
            CloudLayerPreset(
                layer_id="cirrus",
                pattern="cirrus",
                coverage_percent=35.0,
                thickness_percent=25.0,
                altitude_min=90.0,
                altitude_max=160.0,
                coverage=0.64,
                density=0.025,
                noise_scale=0.012,
                noise_octaves=3,
                noise_style=2,
                warp_strength=0.8,
                quality="low",
                scattering_color=(1.0, 0.86, 0.76),
            ),
        ),
    )


def _overcast() -> WeatherPreset:
    return WeatherPreset(
        "Overcast",
        "Flat cool stratus deck",
        sky={
            "zenith_color": (0.14, 0.16, 0.2),
            "horizon_color": (0.45, 0.48, 0.53),
            "ground_color": (0.06, 0.065, 0.07),
            "turbidity": 5.0,
            "mie_strength": 1.3,
            "exposure": 0.95,
        },
        sun_elevation=25.0,
        ambient_intensity=0.32,
        sun_light_intensity=1.8,
        clouds=(
            CloudLayerPreset(
                layer_id="stratus",
                pattern="stratus",
                coverage_percent=65.0,
                thickness_percent=80.0,
                altitude_min=20.0,
                altitude_max=60.0,
                coverage=0.32,
                density=0.075,
                noise_scale=0.01,
                noise_octaves=3,
                noise_style=1,
                vertical_softness=0.22,
                ambient_multiplier=1.15,
                scattering_color=(0.78, 0.82, 0.88),
                anisotropy=0.2,
                quality="medium",
            ),
        ),
    )


def _storm() -> WeatherPreset:
    return WeatherPreset(
        "Storm",
        "Dense dramatic storm cloud deck",
        sky={
            "zenith_color": (0.12, 0.14, 0.2),
            "horizon_color": (0.42, 0.45, 0.52),
            "ground_color": (0.06, 0.07, 0.08),
            "turbidity": 5.5,
            "mie_strength": 1.3,
            "exposure": 0.95,
        },
        sun_elevation=15.0,
        ambient_intensity=0.24,
        sun_light_intensity=1.6,
        clouds=(
            CloudLayerPreset(
                layer_id="storm",
                pattern="storm",
                coverage_percent=85.0,
                thickness_percent=90.0,
                altitude_min=15.0,
                altitude_max=55.0,
                coverage=0.26,
                density=0.11,
                noise_scale=0.012,
                contrast=4.0,
                noise_octaves=4,
                noise_style=3,
                vertical_softness=0.2,
                ambient_multiplier=1.2,
                wind_speed=3.5,
                scattering_color=(0.55, 0.6, 0.68),
            ),
        ),
    )


def _moonlit() -> WeatherPreset:
    return WeatherPreset(
        "Moonlit Night",
        "Quiet night sky with sparse silver clouds",
        sky={
            "zenith_color": (0.005, 0.008, 0.02),
            "horizon_color": (0.035, 0.05, 0.09),
            "ground_color": (0.005, 0.006, 0.01),
            "night_color": (0.002, 0.003, 0.008),
            "turbidity": 1.5,
            "mie_strength": 0.4,
            "exposure": 0.75,
        },
        sun_elevation=-10.0,
        ambient_intensity=0.16,
        sun_light_intensity=0.8,
        clouds=(
            CloudLayerPreset(
                layer_id="night_clouds",
                pattern="cumulus",
                coverage_percent=25.0,
                thickness_percent=40.0,
                altitude_min=20.0,
                altitude_max=60.0,
                coverage=0.76,
                density=0.03,
                noise_scale=0.015,
                ambient_multiplier=1.5,
                scattering_color=(0.45, 0.55, 0.75),
            ),
        ),
    )


def _festival_sunset() -> WeatherPreset:
    return WeatherPreset(
        "Festival Sunset",
        "Saturated sunset with theatrical coloured clouds",
        sky={
            "zenith_color": (0.2, 0.08, 0.35),
            "horizon_color": (1.0, 0.38, 0.32),
            "ground_color": (0.08, 0.02, 0.05),
            "turbidity": 3.0,
            "mie_strength": 1.4,
            "exposure": 1.15,
        },
        sun_elevation=8.0,
        ambient_intensity=0.3,
        sun_light_intensity=2.6,
        clouds=(
            CloudLayerPreset(
                layer_id="festival_cumulus",
                pattern="cumulus",
                coverage_percent=40.0,
                thickness_percent=50.0,
                altitude_min=22.0,
                altitude_max=65.0,
                coverage=0.62,
                density=0.045,
                noise_scale=0.018,
                scattering_color=(1.0, 0.65, 0.6),
            ),
            CloudLayerPreset(
                layer_id="festival_cirrus",
                pattern="cirrus",
                coverage_percent=35.0,
                thickness_percent=25.0,
                altitude_min=90.0,
                altitude_max=170.0,
                coverage=0.72,
                density=0.025,
                noise_scale=0.012,
                noise_octaves=3,
                noise_style=2,
                warp_strength=0.8,
                quality="low",
                scattering_color=(0.6, 0.85, 1.0),
            ),
        ),
    )


WEATHER_PRESETS: tuple[WeatherPreset, ...] = (
    _clear_day(),
    _golden_hour(),
    _overcast(),
    _storm(),
    _moonlit(),
    _festival_sunset(),
)

WEATHER_PRESETS_BY_NAME: dict[str, WeatherPreset] = {
    preset.name: preset for preset in WEATHER_PRESETS
}


__all__ = [
    "CloudLayerPreset",
    "WeatherPreset",
    "WEATHER_PRESETS",
    "WEATHER_PRESETS_BY_NAME",
]
