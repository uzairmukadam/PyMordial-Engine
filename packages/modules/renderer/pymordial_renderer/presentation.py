"""W3-5 Presentation pipeline.

Provides the authoritative presentation path with three diagnostic modes:

- HDR_INPUT: present the existing HDR scene (default)
- CONSTANT_COLOR: solid magenta frame (bypasses all scene rendering)
- PROCEDURAL_GRADIENT: fullscreen procedural gradient

Also handles HDR finishing: exposure, ACES tone mapping, gamma correction,
and color-space handling.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from engine import ShaderStage
from engine.graphics.device import compute_letterbox_viewport


class PresentationMode(str, Enum):
    HDR_INPUT = "hdr_input"
    CONSTANT_COLOR = "constant_color"
    PROCEDURAL_GRADIENT = "procedural_gradient"


@dataclass(slots=True)
class PresentationSettings:
    mode: PresentationMode = PresentationMode.HDR_INPUT
    constant_color: tuple[float, float, float, float] = (1.0, 0.0, 1.0, 1.0)
    exposure: float = 1.0
    exposure_compensation: float = 0.0
    tone_mapping_enabled: bool = True
    gamma_correction: bool = True


class PresentationPipeline:
    """Manages the final presentation path.

    Owns the presentation shader programs and executes the selected
    presentation mode. Does not modify upstream HDR resources.
    """

    def __init__(self, graphics, fullscreen_mesh) -> None:
        self.graphics = graphics
        self._fullscreen_mesh = fullscreen_mesh
        self._programs: dict[str, object] = {}
        self._initialized = False

    def initialize(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        gfx = self.graphics.device
        fs_vert = (
            "#version 450 core\n"
            "out vec2 v_UV;\n"
            "void main() {\n"
            "    vec2 p;\n"
            "    if (gl_VertexID == 0) p = vec2(-1.0, -1.0);\n"
            "    else if (gl_VertexID == 1) p = vec2(3.0, -1.0);\n"
            "    else p = vec2(-1.0, 3.0);\n"
            "    gl_Position = vec4(p, 0.0, 1.0);\n"
            "    v_UV = p * 0.5 + 0.5;\n"
            "}\n"
        )

        # Constant color presentation.
        const_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform vec4 u_Color;\n"
            "void main() { out_Color = u_Color; }\n"
        )
        self._programs["constant"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "pres_const.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, const_frag, "pres_const.frag"),
        }, name="pres_constant")

        # Procedural gradient presentation.
        grad_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform vec2 u_InvScreenSize;\n"
            "void main() {\n"
            "    vec2 uv = v_UV;\n"
            "    vec3 g = vec3(uv.x, uv.y, 0.5 + 0.5 * sin(uv.x * 6.28318));\n"
            "    out_Color = vec4(g, 1.0);\n"
            "}\n"
        )
        self._programs["gradient"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "pres_grad.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, grad_frag, "pres_grad.frag"),
        }, name="pres_gradient")

        # HDR input presentation (exposure + tone mapping + gamma).
        hdr_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_HDR;\n"
            "uniform vec2 u_InvScreenSize;\n"
            "uniform float u_Exposure;\n"
            "uniform int u_ToneMapEnabled;\n"
            "uniform int u_GammaEnabled;\n"
            "vec3 aces(vec3 x) {\n"
            "    float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;\n"
            "    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);\n"
            "}\n"
            "void main() {\n"
            "    vec3 c = texture(u_HDR, v_UV).rgb * u_Exposure;\n"
            "    if (u_ToneMapEnabled == 1) c = aces(c);\n"
            "    if (u_GammaEnabled == 1) c = pow(c, vec3(1.0 / 2.2));\n"
            "    out_Color = vec4(c, 1.0);\n"
            "}\n"
        )
        self._programs["hdr_input"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "pres_hdr.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, hdr_frag, "pres_hdr.frag"),
        }, name="pres_hdr_input")

    def present(
        self,
        mode: PresentationMode,
        hdr_texture,
        exposure: float,
        tone_mapping_enabled: bool,
        gamma_correction: bool,
        constant_color: tuple[float, float, float, float],
        output_target=None,
        scaling_mode: str | None = None,
        color_space: str | None = None,
        render_scale: float | None = None,
        upscale_filter: str | None = None,
        preserve_aspect: bool | None = None,
        render_size: tuple[int, int] | None = None,
    ) -> None:
        """Execute the selected presentation mode.

        Writes to output_target (defaults to the screen/default framebuffer).
        Accepts optional ``scaling_mode``, ``color_space``, ``render_scale``,
        ``upscale_filter``, ``preserve_aspect``, and ``render_size`` metadata
        with backward-compatible defaults.
        """
        gfx = self.graphics
        device = gfx.device
        prog = self._programs.get(mode.value)
        if prog is None:
            prog = self._programs["hdr_input"]

        # Compute u_InvScreenSize from active render dimensions.
        # render_scale, when present, scales the inverse of drawable size to
        # match the render-buffer dimensions; otherwise fall back to gfx size.
        inv_w = 1.0 / max(gfx.width, 1)
        inv_h = 1.0 / max(gfx.height, 1)
        if render_scale is not None and render_scale > 0.0:
            inv_w = inv_w / render_scale
            inv_h = inv_h / render_scale

        # Guard tone-mapping and gamma against double-application when the
        # color space indicates pre-encoded output (e.g. "srgb").
        pre_encoded = color_space is not None and color_space.lower() == "srgb"
        tone_map_flag = 0 if pre_encoded else (1 if tone_mapping_enabled else 0)
        gamma_flag = 0 if pre_encoded else (1 if gamma_correction else 0)

        # Apply upscale filtering ('linear' or 'nearest') when supported.
        if hdr_texture is not None and upscale_filter is not None and hasattr(device, "set_texture_filter"):
            device.set_texture_filter(hdr_texture, linear=(upscale_filter.lower() != "nearest"))

        device.begin_pass(output_target, clear=True)

        # Optional aspect-ratio preserving viewport (letterbox/pillarbox).
        if preserve_aspect and render_size is not None and hasattr(device, "set_viewport"):
            vx, vy, vw, vh = compute_letterbox_viewport(
                gfx.width,
                gfx.height,
                render_size[0],
                render_size[1],
            )
            if (vx, vy, vw, vh) != (0, 0, max(1, gfx.width), max(1, gfx.height)):
                device.set_viewport(vx, vy, vw, vh)

        if mode == PresentationMode.CONSTANT_COLOR:
            device.bind_texture(hdr_texture, unit=0)  # bind to avoid unbound sampler
            device.set_uniform(prog, "u_Color", constant_color)
        elif mode == PresentationMode.PROCEDURAL_GRADIENT:
            device.bind_texture(hdr_texture, unit=0)
            device.set_uniform(prog, "u_InvScreenSize", (inv_w, inv_h))
        else:  # HDR_INPUT
            device.bind_texture(hdr_texture, unit=0)
            device.set_uniform(prog, "u_HDR", 0)
            device.set_uniform(prog, "u_InvScreenSize", (inv_w, inv_h))
            device.set_uniform(prog, "u_Exposure", exposure)
            device.set_uniform(prog, "u_ToneMapEnabled", tone_map_flag)
            device.set_uniform(prog, "u_GammaEnabled", gamma_flag)

        device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
        device.end_pass()

    def shutdown(self) -> None:
        self._initialized = False
        self._programs = {}


__all__ = [
    "PresentationMode",
    "PresentationSettings",
    "PresentationPipeline",
]
