"""Earth Sky Module — reusable physically based Earth atmosphere capability.

Provides a first-person-agnostic Earth sky: Rayleigh/Mie/ozone atmospheric
scattering, a Sun disc, a Moon disc with phase, a starfield, and a single
authoritative directional-light state. Built on public Core APIs only.

The Module owns its configuration schema (``EarthSkyConfig``) and its GPU
resources. The Project chooses configuration values and whether to load it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from engine.app.module import ProjectModule

from .config import EarthSkyConfig
from .environment import EarthSkyEnvironment

if TYPE_CHECKING:
    from engine.app.project_app import ProjectApp


class EarthSky(ProjectModule):
    """Earth sky Module: installs an ``EarthSkyEnvironment`` into the render pipeline."""

    name = "EarthSky"

    def __init__(self, config: EarthSkyConfig | None = None) -> None:
        self.config = config if config is not None else EarthSkyConfig()
        self._environment: EarthSkyEnvironment | None = None
        self._attached = False

    def on_attach(self, app: "ProjectApp") -> None:
        """Create the environment provider and install it into the render pipeline."""
        env = EarthSkyEnvironment(app.render_ctx.ctx, self.config)
        app.pipeline.set_environment(env)
        self._environment = env
        self._attached = True

    def on_update(self, app: "ProjectApp", dt: float) -> None:
        """Advance celestial time. The pipeline drives LUT baking via render_sky."""
        if self._environment is not None:
            self._environment.update(dt)

    def on_detach(self, app: "ProjectApp") -> None:
        """Release GPU resources owned by the environment provider."""
        if self._environment is not None:
            self._environment.destroy()
            self._environment = None
        self._attached = False


__all__ = ["EarthSky", "EarthSkyConfig"]
