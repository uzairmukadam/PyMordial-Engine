"""Minimal background/sky rendering hook owned by the Core renderer.

Modules such as the Atmosphere module implement this contract to supply their
own background shader. Core only provides the pipeline hook and fallback.
"""

from __future__ import annotations

from typing import Protocol


BACKGROUND_FALLBACK_SHADER = r"""
vec3 backgroundEvaluate(vec2 uv, mat4 inv_projection, mat4 inv_view) {
    return vec3(0.04, 0.06, 0.10);
}
"""


class BackgroundPass(Protocol):
    """Module-provided fullscreen background shader contract."""

    def shader_source(self) -> str:
        """GLSL source defining ``backgroundEvaluate(uv, inv_proj, inv_view)``."""
        ...

    def apply_uniforms(self, device, program) -> None:
        """Upload module-specific uniforms before the deferred lighting pass."""
        ...


__all__ = ["BackgroundPass", "BACKGROUND_FALLBACK_SHADER"]
