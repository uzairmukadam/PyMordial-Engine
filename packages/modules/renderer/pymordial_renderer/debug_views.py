"""W3-5 Debug visualization system.

Provides centralized debug-view selection over existing intermediate rendering
resources without modifying their contents. Modes:

- NONE: normal presentation
- NORMALS: map signed normal components to displayable RGB
- DEPTH: linearize depth according to camera projection
- HDR_LIGHTING: diagnostic exposure/scaling of HDR radiance
- VOLUMETRIC_DENSITY: display density with documented normalization
- SHADOW_VISIBILITY: display visibility as grayscale

Missing resources are handled safely with a recognizable fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from engine import ShaderStage


class DebugView(str, Enum):
    NONE = "none"
    NORMALS = "normals"
    DEPTH = "depth"
    HDR_LIGHTING = "hdr_lighting"
    VOLUMETRIC_DENSITY = "volumetric_density"
    SHADOW_VISIBILITY = "shadow_visibility"
    SHADOW_CASCADE_INDEX = "shadow_cascade_index"
    SHADOW_COVERAGE = "shadow_coverage"
    SHADOW_TRANSITION = "shadow_transition"


@dataclass(slots=True)
class DebugViewSettings:
    view: DebugView = DebugView.NONE
    exposure: float = 1.0
    near_plane: float = 0.1
    far_plane: float = 500.0


class DebugVisualization:
    """Manages GPU debug-view passes.

    Consumes existing intermediate resources (normals, depth, HDR, volumetric
    density, shadow visibility) and produces a displayable fullscreen image.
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

        # Normals debug view.
        normals_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_Normals;\n"
            "void main() {\n"
            "    vec3 n = texture(u_Normals, v_UV).rgb * 2.0 - 1.0;\n"
            "    out_Color = vec4(n * 0.5 + 0.5, 1.0);\n"
            "}\n"
        )
        self._programs["normals"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_normals.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, normals_frag, "dbg_normals.frag"),
        }, name="dbg_normals")

        # Depth debug view.
        depth_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_Depth;\n"
            "uniform float u_NearPlane;\n"
            "uniform float u_FarPlane;\n"
            "void main() {\n"
            "    float d = texture(u_Depth, v_UV).r;\n"
            "    if (d <= 0.0 || d >= 1.0) { out_Color = vec4(0.0, 0.0, 0.0, 1.0); return; }\n"
            "    float ndc = d * 2.0 - 1.0;\n"
            "    float linear = (2.0 * u_NearPlane * u_FarPlane) / (u_FarPlane + u_NearPlane - ndc * (u_FarPlane - u_NearPlane));\n"
            "    float t = (linear - u_NearPlane) / max(u_FarPlane - u_NearPlane, 0.001);\n"
            "    out_Color = vec4(vec3(clamp(t, 0.0, 1.0)), 1.0);\n"
            "}\n"
        )
        self._programs["depth"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_depth.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, depth_frag, "dbg_depth.frag"),
        }, name="dbg_depth")

        # HDR lighting debug view.
        hdr_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_HDR;\n"
            "uniform float u_Exposure;\n"
            "void main() {\n"
            "    vec3 c = texture(u_HDR, v_UV).rgb * u_Exposure;\n"
            "    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));\n"
            "    out_Color = vec4(c * (1.0 / (1.0 + luma)), 1.0);\n"
            "}\n"
        )
        self._programs["hdr_lighting"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_hdr.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, hdr_frag, "dbg_hdr.frag"),
        }, name="dbg_hdr_lighting")

        # Volumetric density debug view.
        vol_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_Density;\n"
            "void main() {\n"
            "    float d = clamp(texture(u_Density, v_UV).r, 0.0, 1.0);\n"
            "    out_Color = vec4(vec3(d), 1.0);\n"
            "}\n"
        )
        self._programs["volumetric_density"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_vol.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, vol_frag, "dbg_vol.frag"),
        }, name="dbg_volumetric_density")

        # Shadow visibility debug view.
        shadow_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_Shadow;\n"
            "void main() {\n"
            "    float v = texture(u_Shadow, v_UV).r;\n"
            "    out_Color = vec4(vec3(v), 1.0);\n"
            "}\n"
        )
        self._programs["shadow_visibility"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_shadow.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, shadow_frag, "dbg_shadow.frag"),
        }, name="dbg_shadow_visibility")

    def render(
        self,
        view: DebugView,
        resources: dict,
        settings,
        output_target=None,
    ) -> bool:
        """Render the selected debug view.

        Returns True if a real resource was visualized, False if a fallback
        was used because the resource was unavailable.
        """
        if view == DebugView.NONE:
            return False

        prog = self._programs.get(view.value)
        if prog is None:
            return False

        gfx = self.graphics.device
        gfx.device.begin_pass(output_target, clear=True)

        if view == DebugView.NORMALS:
            tex = resources.get("normals")
            if tex is None:
                gfx.device.set_uniform(prog, "u_Normals", 0)
                gfx.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.device.end_pass()
                return False
            gfx.device.bind_texture(tex, unit=0)
            gfx.device.set_uniform(prog, "u_Normals", 0)
        elif view == DebugView.DEPTH:
            tex = resources.get("depth")
            if tex is None:
                gfx.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.device.end_pass()
                return False
            gfx.device.bind_texture(tex, unit=0)
            gfx.device.set_uniform(prog, "u_Depth", 0)
            gfx.device.set_uniform(prog, "u_NearPlane", settings.near_plane)
            gfx.device.set_uniform(prog, "u_FarPlane", settings.far_plane)
        elif view == DebugView.HDR_LIGHTING:
            tex = resources.get("hdr")
            if tex is None:
                gfx.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.device.end_pass()
                return False
            gfx.device.bind_texture(tex, unit=0)
            gfx.device.set_uniform(prog, "u_HDR", 0)
            gfx.device.set_uniform(prog, "u_Exposure", settings.exposure)
        elif view == DebugView.VOLUMETRIC_DENSITY:
            tex = resources.get("volumetric_density")
            if tex is None:
                gfx.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.device.end_pass()
                return False
            gfx.device.bind_texture(tex, unit=0)
            gfx.device.set_uniform(prog, "u_Density", 0)
        elif view == DebugView.SHADOW_VISIBILITY:
            tex = resources.get("shadow_visibility")
            if tex is None:
                gfx.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.device.end_pass()
                return False
            gfx.device.bind_texture(tex, unit=0)
            gfx.device.set_uniform(prog, "u_Shadow", 0)

        gfx.device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
        gfx.device.end_pass()
        return True

    def shutdown(self) -> None:
        self._initialized = False
        self._programs = {}


__all__ = [
    "DebugView",
    "DebugViewSettings",
    "DebugVisualization",
]
