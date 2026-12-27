"""W3-5 Debug visualization system.

Provides centralized debug-view selection over existing intermediate rendering
resources without modifying their contents. Modes:

- NONE: normal presentation
- NORMALS: map signed normal components to displayable RGB
- DEPTH: linearize depth according to camera projection
- HDR_LIGHTING: diagnostic exposure/scaling of HDR radiance
- VOLUMETRIC_DENSITY: display density with documented normalization
- SHADOW_VISIBILITY: display visibility as grayscale
- SSRT page 1: AO visibility, AO occlusion, GI indirect radiance,
  GI hit confidence, SSR reflection radiance, SSR hit confidence,
  refraction radiance, opaque HDR, net SSRT contribution
- SSRT page 2: direct-radiance snapshot, occluder depth, Hi-Z mip 0,
  active Hi-Z mip, world normals, material, depth delta, combined confidence,
  traversal diagnostics

Missing resources are handled safely with a recognizable fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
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
    # Page 1 SSRT views.
    AO_VISIBILITY = "ao_visibility"
    AO_OCCLUSION = "ao_occlusion"
    GI_INDIRECT_RADIANCE = "gi_indirect_radiance"
    GI_HIT_CONFIDENCE = "gi_hit_confidence"
    SSR_REFLECTION_RADIANCE = "ssr_reflection_radiance"
    SSR_HIT_CONFIDENCE = "ssr_hit_confidence"
    REFRACTION_RADIANCE = "refraction_radiance"
    OPAQUE_HDR = "opaque_hdr"
    NET_SSRT_CONTRIBUTION = "net_ssrt_contribution"
    # Page 2 SSRT views.
    DIRECT_RADIANCE_SNAPSHOT = "direct_radiance_snapshot"
    SSRT_OCCLUDER_DEPTH = "ssrt_occluder_depth"
    HI_Z_MIP_0 = "hi_z_mip_0"
    HI_Z_MIP_ACTIVE = "hi_z_mip_active"
    WORLD_NORMALS = "world_normals"
    MATERIAL = "material"
    DEPTH_DELTA = "depth_delta"
    COMBINED_CONFIDENCE = "combined_confidence"
    TRAVERSAL_DIAGNOSTICS = "traversal_diagnostics"


@dataclass(slots=True)
class DebugViewSettings:
    view: DebugView = DebugView.NONE
    exposure: float = 1.0
    near_plane: float = 0.1
    far_plane: float = 500.0
    # Active Hi-Z mip level for HI_Z_MIP_ACTIVE view (0 = base, higher = coarser).
    hiz_mip: int = 0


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

        # ---- SSRT page 1 / page 2 debug views ----

        # Shared heat-map helper (spectral: black->blue->cyan->yellow->red->white).
        heat_map_func = (
            "vec3 heat_map(float t) {\n"
            "    if (t < 0.25) return vec3(0.0, 0.0, t * 4.0);\n"
            "    if (t < 0.5)  return vec3(0.0, (t - 0.25) * 4.0, 1.0);\n"
            "    if (t < 0.75) return vec3((t - 0.5) * 4.0, 1.0, 1.0 - (t - 0.5) * 4.0);\n"
            "    return vec3(1.0, 1.0 - (t - 0.75) * 4.0, 0.0);\n"
            "}\n"
        )

        # Shared signed-diverging color helper (blue=negative, white=zero, red=positive).
        signed_diverging_func = (
            "vec3 signed_diverging(float t) {\n"
            "    t = clamp(t, -1.0, 1.0);\n"
            "    if (t < 0.0) return mix(vec3(0.0, 0.0, 1.0), vec3(1.0, 1.0, 1.0), t + 1.0);\n"
            "    return mix(vec3(1.0, 1.0, 1.0), vec3(1.0, 0.0, 0.0), t);\n"
            "}\n"
        )

        # Shared HDR false color helper (log2-luminance mapped through heat map).
        hdr_false_color_func = (
            "vec3 hdr_false_color(vec3 c) {\n"
            "    float luma = dot(c, vec3(0.2126, 0.7152, 0.0722));\n"
            "    float logL = log2(max(luma, 0.001));\n"
            "    float t = clamp((logL + 8.0) / 12.0, 0.0, 1.0);\n"
            "    return heat_map(t);\n"
            "}\n"
        )

        # AO visibility (grayscale from ambient_visibility.r).
        ao_vis_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_AOVisibility;\n"
            "void main() {\n"
            "    float v = texture(u_AOVisibility, v_UV).r;\n"
            "    out_Color = vec4(vec3(v), 1.0);\n"
            "}\n"
        )
        self._programs["ao_visibility"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_ao_vis.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, ao_vis_frag, "dbg_ao_vis.frag"),
        }, name="dbg_ao_visibility")

        # AO occlusion heat map (1 - visibility).
        ao_occ_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_AOVisibility;\n"
            + heat_map_func +
            "void main() {\n"
            "    float v = 1.0 - texture(u_AOVisibility, v_UV).r;\n"
            "    out_Color = vec4(heat_map(clamp(v, 0.0, 1.0)), 1.0);\n"
            "}\n"
        )
        self._programs["ao_occlusion"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_ao_occ.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, ao_occ_frag, "dbg_ao_occ.frag"),
        }, name="dbg_ao_occlusion")

        # GI indirect radiance HDR false color (indirect_diffuse.rgb).
        gi_rad_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_GIRadiance;\n"
            + heat_map_func
            + hdr_false_color_func
            + "void main() {\n"
            "    vec3 c = texture(u_GIRadiance, v_UV).rgb;\n"
            "    out_Color = vec4(hdr_false_color(c), 1.0);\n"
            "}\n"
        )
        self._programs["gi_indirect_radiance"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_gi_rad.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, gi_rad_frag, "dbg_gi_rad.frag"),
        }, name="dbg_gi_indirect_radiance")

        # GI hit confidence (grayscale from indirect_diffuse.a).
        gi_conf_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_GIConfidence;\n"
            "void main() {\n"
            "    float c = texture(u_GIConfidence, v_UV).a;\n"
            "    out_Color = vec4(vec3(c), 1.0);\n"
            "}\n"
        )
        self._programs["gi_hit_confidence"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_gi_conf.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, gi_conf_frag, "dbg_gi_conf.frag"),
        }, name="dbg_gi_hit_confidence")

        # SSR reflection radiance HDR false color (reflection_radiance.rgb).
        ssr_rad_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_SSRRadiance;\n"
            + heat_map_func
            + hdr_false_color_func
            + "void main() {\n"
            "    vec3 c = texture(u_SSRRadiance, v_UV).rgb;\n"
            "    out_Color = vec4(hdr_false_color(c), 1.0);\n"
            "}\n"
        )
        self._programs["ssr_reflection_radiance"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_ssr_rad.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, ssr_rad_frag, "dbg_ssr_rad.frag"),
        }, name="dbg_ssr_reflection_radiance")

        # SSR hit confidence (grayscale from reflection_radiance.a).
        ssr_conf_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_SSRConfidence;\n"
            "void main() {\n"
            "    float c = texture(u_SSRConfidence, v_UV).a;\n"
            "    out_Color = vec4(vec3(c), 1.0);\n"
            "}\n"
        )
        self._programs["ssr_hit_confidence"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_ssr_conf.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, ssr_conf_frag, "dbg_ssr_conf.frag"),
        }, name="dbg_ssr_hit_confidence")

        # Refraction radiance HDR false color (refraction_radiance.rgb).
        refr_rad_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_RefractionRadiance;\n"
            + heat_map_func
            + hdr_false_color_func
            + "void main() {\n"
            "    vec3 c = texture(u_RefractionRadiance, v_UV).rgb;\n"
            "    out_Color = vec4(hdr_false_color(c), 1.0);\n"
            "}\n"
        )
        self._programs["refraction_radiance"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_refr_rad.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, refr_rad_frag, "dbg_refr_rad.frag"),
        }, name="dbg_refraction_radiance")

        # Opaque HDR (direct RGB from opaque_hdr).
        opaque_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_OpaqueHDR;\n"
            "void main() {\n"
            "    vec3 c = texture(u_OpaqueHDR, v_UV).rgb;\n"
            "    out_Color = vec4(c, 1.0);\n"
            "}\n"
        )
        self._programs["opaque_hdr"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_opaque.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, opaque_frag, "dbg_opaque.frag"),
        }, name="dbg_opaque_hdr")

        # Net SSRT contribution signed false color (opaque_hdr.rgb - direct_radiance.rgb).
        net_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_OpaqueHDR;\n"
            "uniform sampler2D u_DirectRadiance;\n"
            + signed_diverging_func +
            "void main() {\n"
            "    vec3 opaque = texture(u_OpaqueHDR, v_UV).rgb;\n"
            "    vec3 direct = texture(u_DirectRadiance, v_UV).rgb;\n"
            "    vec3 delta = opaque - direct;\n"
            "    float s = dot(delta, vec3(0.2126, 0.7152, 0.0722));\n"
            "    out_Color = vec4(signed_diverging(s), 1.0);\n"
            "}\n"
        )
        self._programs["net_ssrt_contribution"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_net.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, net_frag, "dbg_net.frag"),
        }, name="dbg_net_ssrt_contribution")

        # Direct radiance snapshot (direct RGB from pre-SSRT copy).
        direct_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_DirectRadiance;\n"
            "void main() {\n"
            "    vec3 c = texture(u_DirectRadiance, v_UV).rgb;\n"
            "    out_Color = vec4(c, 1.0);\n"
            "}\n"
        )
        self._programs["direct_radiance_snapshot"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_direct.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, direct_frag, "dbg_direct.frag"),
        }, name="dbg_direct_radiance_snapshot")

        # SSRT occluder depth (linearized view-space depth from occluder depth target).
        occ_depth_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_OccluderDepth;\n"
            "uniform float u_NearPlane;\n"
            "uniform float u_FarPlane;\n"
            "void main() {\n"
            "    float d = texture(u_OccluderDepth, v_UV).r;\n"
            "    if (d <= 0.0 || d >= 1.0) { out_Color = vec4(0.0, 0.0, 0.0, 1.0); return; }\n"
            "    float ndc = d * 2.0 - 1.0;\n"
            "    float linear = (2.0 * u_NearPlane * u_FarPlane) / (u_FarPlane + u_NearPlane - ndc * (u_FarPlane - u_NearPlane));\n"
            "    float t = (linear - u_NearPlane) / max(u_FarPlane - u_NearPlane, 0.001);\n"
            "    out_Color = vec4(vec3(clamp(t, 0.0, 1.0)), 1.0);\n"
            "}\n"
        )
        self._programs["ssrt_occluder_depth"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_occ_depth.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, occ_depth_frag, "dbg_occ_depth.frag"),
        }, name="dbg_ssrt_occluder_depth")

        # Hi-Z mip 0 (grayscale from first Hi-Z mip).
        hiz0_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_HiZMip0;\n"
            "void main() {\n"
            "    float v = texture(u_HiZMip0, v_UV).r;\n"
            "    out_Color = vec4(vec3(v), 1.0);\n"
            "}\n"
        )
        self._programs["hi_z_mip_0"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_hiz0.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, hiz0_frag, "dbg_hiz0.frag"),
        }, name="dbg_hi_z_mip_0")

        # Active Hi-Z mip (grayscale from selected mip, level from u_HiZMip).
        hiz_active_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_HiZMip;\n"
            "void main() {\n"
            "    float v = texture(u_HiZMip, v_UV).r;\n"
            "    out_Color = vec4(vec3(v), 1.0);\n"
            "}\n"
        )
        self._programs["hi_z_mip_active"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_hiz_active.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, hiz_active_frag, "dbg_hiz_active.frag"),
        }, name="dbg_hi_z_mip_active")

        # World normals (same as normals view but from world normals target).
        wn_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_WorldNormals;\n"
            "void main() {\n"
            "    vec3 n = texture(u_WorldNormals, v_UV).rgb * 2.0 - 1.0;\n"
            "    out_Color = vec4(n * 0.5 + 0.5, 1.0);\n"
            "}\n"
        )
        self._programs["world_normals"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_wn.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, wn_frag, "dbg_wn.frag"),
        }, name="dbg_world_normals")

        # Material (R = metallic, G = roughness, B/A = unused).
        mat_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_Material;\n"
            "void main() {\n"
            "    vec4 m = texture(u_Material, v_UV);\n"
            "    out_Color = vec4(m.r, m.g, 0.5, 1.0);\n"
            "}\n"
        )
        self._programs["material"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_mat.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, mat_frag, "dbg_mat.frag"),
        }, name="dbg_material")

        # Depth delta signed false color (occluder_depth - scene_depth).
        depth_delta_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_OccluderDepth;\n"
            "uniform sampler2D u_SceneDepth;\n"
            "uniform float u_NearPlane;\n"
            "uniform float u_FarPlane;\n"
            + signed_diverging_func +
            "float linearize_depth(float d, float near, float far) {\n"
            "    if (d <= 0.0 || d >= 1.0) return 0.0;\n"
            "    float ndc = d * 2.0 - 1.0;\n"
            "    return (2.0 * near * far) / (far + near - ndc * (far - near));\n"
            "}\n"
            "void main() {\n"
            "    float occ = linearize_depth(texture(u_OccluderDepth, v_UV).r, u_NearPlane, u_FarPlane);\n"
            "    float scn = linearize_depth(texture(u_SceneDepth, v_UV).r, u_NearPlane, u_FarPlane);\n"
            "    if (occ <= 0.0 || scn <= 0.0) { out_Color = vec4(0.5, 0.5, 0.5, 1.0); return; }\n"
            "    float delta = occ - scn;\n"
            "    float range = u_FarPlane - u_NearPlane;\n"
            "    float s = range > 0.0 ? clamp(delta / range, -1.0, 1.0) : 0.0;\n"
            "    out_Color = vec4(signed_diverging(s), 1.0);\n"
            "}\n"
        )
        self._programs["depth_delta"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_depth_delta.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, depth_delta_frag, "dbg_depth_delta.frag"),
        }, name="dbg_depth_delta")

        # Combined confidence (R = GI, G = SSR, B = refraction).
        combined_conf_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_GIConfidence;\n"
            "uniform sampler2D u_SSRConfidence;\n"
            "uniform sampler2D u_RefractionConfidence;\n"
            "void main() {\n"
            "    float gi = texture(u_GIConfidence, v_UV).a;\n"
            "    float ssr = texture(u_SSRConfidence, v_UV).a;\n"
            "    float refr = texture(u_RefractionConfidence, v_UV).a;\n"
            "    out_Color = vec4(gi, ssr, refr, 1.0);\n"
            "}\n"
        )
        self._programs["combined_confidence"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_combined_conf.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, combined_conf_frag, "dbg_combined_conf.frag"),
        }, name="dbg_combined_confidence")

        # Traversal diagnostics (placeholder pattern: red=GI, green=SSR, blue=refraction active zones).
        trav_frag = (
            "#version 450 core\n"
            "in vec2 v_UV;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "uniform sampler2D u_GIConfidence;\n"
            "uniform sampler2D u_SSRConfidence;\n"
            "uniform sampler2D u_RefractionConfidence;\n"
            "void main() {\n"
            "    float gi = step(0.5, texture(u_GIConfidence, v_UV).a);\n"
            "    float ssr = step(0.5, texture(u_SSRConfidence, v_UV).a);\n"
            "    float refr = step(0.5, texture(u_RefractionConfidence, v_UV).a);\n"
            "    out_Color = vec4(gi, ssr, refr, 1.0);\n"
            "}\n"
        )
        self._programs["traversal_diagnostics"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "dbg_trav.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, trav_frag, "dbg_trav.frag"),
        }, name="dbg_traversal_diagnostics")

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
        gfx.begin_pass(output_target, clear=True)

        # --- Existing resource-based views ---

        if view == DebugView.NORMALS:
            tex = resources.get("normals")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_Normals", 0)
        elif view == DebugView.DEPTH:
            tex = resources.get("depth")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_Depth", 0)
            gfx.set_uniform(prog, "u_NearPlane", settings.near_plane)
            gfx.set_uniform(prog, "u_FarPlane", settings.far_plane)
        elif view == DebugView.HDR_LIGHTING:
            tex = resources.get("hdr")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_HDR", 0)
            gfx.set_uniform(prog, "u_Exposure", settings.exposure)
        elif view == DebugView.VOLUMETRIC_DENSITY:
            tex = resources.get("volumetric_density")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_Density", 0)
        elif view == DebugView.SHADOW_VISIBILITY:
            tex = resources.get("shadow_visibility")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_Shadow", 0)

        # --- Page 1 SSRT views ---

        elif view == DebugView.AO_VISIBILITY:
            tex = resources.get("ambient_visibility")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_AOVisibility", 0)
        elif view == DebugView.AO_OCCLUSION:
            tex = resources.get("ambient_visibility")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_AOVisibility", 0)
        elif view == DebugView.GI_INDIRECT_RADIANCE:
            tex = resources.get("indirect_diffuse")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_GIRadiance", 0)
        elif view == DebugView.GI_HIT_CONFIDENCE:
            tex = resources.get("indirect_diffuse")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_GIConfidence", 0)
        elif view == DebugView.SSR_REFLECTION_RADIANCE:
            tex = resources.get("reflection_radiance")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_SSRRadiance", 0)
        elif view == DebugView.SSR_HIT_CONFIDENCE:
            tex = resources.get("reflection_radiance")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_SSRConfidence", 0)
        elif view == DebugView.REFRACTION_RADIANCE:
            tex = resources.get("refraction_radiance")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_RefractionRadiance", 0)
        elif view == DebugView.OPAQUE_HDR:
            tex = resources.get("opaque_hdr")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_OpaqueHDR", 0)
        elif view == DebugView.NET_SSRT_CONTRIBUTION:
            opaque_tex = resources.get("opaque_hdr")
            direct_tex = resources.get("direct_radiance")
            if opaque_tex is None or direct_tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(opaque_tex, unit=0)
            gfx.bind_texture(direct_tex, unit=1)
            gfx.set_uniform(prog, "u_OpaqueHDR", 0)
            gfx.set_uniform(prog, "u_DirectRadiance", 1)
        elif view == DebugView.DIRECT_RADIANCE_SNAPSHOT:
            tex = resources.get("direct_radiance")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_DirectRadiance", 0)

        # --- Page 2 SSRT views ---

        elif view == DebugView.SSRT_OCCLUDER_DEPTH:
            tex = resources.get("occluder_depth")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_OccluderDepth", 0)
            gfx.set_uniform(prog, "u_NearPlane", settings.near_plane)
            gfx.set_uniform(prog, "u_FarPlane", settings.far_plane)
        elif view == DebugView.HI_Z_MIP_0:
            tex = resources.get("hiz_mip_0")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_HiZMip0", 0)
        elif view == DebugView.HI_Z_MIP_ACTIVE:
            hiz_targets = resources.get("hiz_targets")
            mip_index = settings.hiz_mip
            if not hiz_targets or mip_index < 0 or mip_index >= len(hiz_targets):
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            tex = hiz_targets[mip_index].color_texture
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_HiZMip", 0)
        elif view == DebugView.WORLD_NORMALS:
            tex = resources.get("world_normals")
            if tex is None:
                # Fall back to camera-space normals if world normals unavailable.
                tex = resources.get("normals")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_WorldNormals", 0)
        elif view == DebugView.MATERIAL:
            tex = resources.get("material")
            if tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(tex, unit=0)
            gfx.set_uniform(prog, "u_Material", 0)
        elif view == DebugView.DEPTH_DELTA:
            occ_tex = resources.get("occluder_depth")
            scn_tex = resources.get("depth")
            if occ_tex is None or scn_tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(occ_tex, unit=0)
            gfx.bind_texture(scn_tex, unit=1)
            gfx.set_uniform(prog, "u_OccluderDepth", 0)
            gfx.set_uniform(prog, "u_SceneDepth", 1)
            gfx.set_uniform(prog, "u_NearPlane", settings.near_plane)
            gfx.set_uniform(prog, "u_FarPlane", settings.far_plane)
        elif view == DebugView.COMBINED_CONFIDENCE:
            gi_tex = resources.get("indirect_diffuse")
            ssr_tex = resources.get("reflection_radiance")
            refr_tex = resources.get("refraction_radiance")
            if gi_tex is None or ssr_tex is None or refr_tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(gi_tex, unit=0)
            gfx.bind_texture(ssr_tex, unit=1)
            gfx.bind_texture(refr_tex, unit=2)
            gfx.set_uniform(prog, "u_GIConfidence", 0)
            gfx.set_uniform(prog, "u_SSRConfidence", 1)
            gfx.set_uniform(prog, "u_RefractionConfidence", 2)
        elif view == DebugView.TRAVERSAL_DIAGNOSTICS:
            gi_tex = resources.get("indirect_diffuse")
            ssr_tex = resources.get("reflection_radiance")
            refr_tex = resources.get("refraction_radiance")
            if gi_tex is None or ssr_tex is None or refr_tex is None:
                gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
                gfx.end_pass()
                return False
            gfx.bind_texture(gi_tex, unit=0)
            gfx.bind_texture(ssr_tex, unit=1)
            gfx.bind_texture(refr_tex, unit=2)
            gfx.set_uniform(prog, "u_GIConfidence", 0)
            gfx.set_uniform(prog, "u_SSRConfidence", 1)
            gfx.set_uniform(prog, "u_RefractionConfidence", 2)

        gfx.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
        gfx.end_pass()
        return True

    def shutdown(self) -> None:
        self._initialized = False
        self._programs = {}


__all__ = [
    "DebugView",
    "DebugViewSettings",
    "DebugVisualization",
]
