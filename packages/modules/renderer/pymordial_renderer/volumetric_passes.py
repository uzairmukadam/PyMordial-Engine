"""W3-4 Volumetric passes: GPU density injection, light injection, integration,
composition, and particle simulation/billboard/density injection.

These passes execute on the GPU and are invoked by FirstPartyRenderer during
render_frame. They consume W3-2 SceneDepth/Hi-Z, W3-3 OpaqueHDR, and produce
volumetric-composed radiance before late transparency.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from engine import (
    ShaderStage,
    TextureFormat,
)
from engine.graphics.handles import BufferHandle, ShaderHandle, TextureHandle

from .froxel import FroxelGrid
from .particle_system import GPUParticleSystem, ParticleEmitter, PARTICLE_STRIDE
from .volumetric_shaders import (
    VOL_COMMON,
    VOL_DENSITY,
    VOL_LIGHT,
    VOL_INTEGRATION,
    VOL_COMPOSITION,
    PARTICLES_COMMON,
    PARTICLES_SIMULATE,
    PARTICLES_BILLBOARD,
    PARTICLES_DENSITY_INJECTION,
)
from .volumetric_system import VolumetricSettings, VolumetricSystem
from .volumetrics import VolumeSourceType


@dataclass(slots=True)
class VolumetricPassResources:
    """GPU resources produced/consumed by volumetric passes."""

    fullscreen_mesh: object | None = None
    billboard_mesh: object | None = None


@dataclass(slots=True)
class VolumetricPasses:
    """Manages GPU volumetric and particle passes."""

    graphics: object
    volumetric_system: VolumetricSystem
    particle_system: GPUParticleSystem | None = None
    settings: VolumetricSettings | None = None
    _resources: VolumetricPassResources = field(default_factory=VolumetricPassResources)
    _programs: dict[str, ShaderHandle] = field(default_factory=dict)
    _initialized: bool = False
    diagnostics: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.settings is None:
            self.settings = self.volumetric_system.settings
        self._programs = {}
        self._initialized = False
        self.diagnostics = {
            "density_injection_passes": 0,
            "light_injection_passes": 0,
            "integration_passes": 0,
            "composition_passes": 0,
            "particle_simulation_dispatches": 0,
            "particle_billboard_draws": 0,
            "particle_density_injection_dispatches": 0,
        }

    # ------------------------------------------------------------------ init
    def initialize(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        self.volumetric_system.initialize()
        if self.particle_system is not None:
            self.particle_system.initialize()
        self._compile_programs()
        self._create_meshes()

    def _create_meshes(self) -> None:
        """Create fullscreen quad and particle billboard meshes."""
        gfx = self.graphics
        from engine.resources.mesh_format import build_cpu_mesh

        # Fullscreen quad.
        fs_positions = np.array([
            (-1.0, -1.0, 0.0), (3.0, -1.0, 0.0), (-1.0, 3.0, 0.0)
        ], dtype=np.float32)
        fs_normals = np.zeros((3, 3), dtype=np.float32)
        fs_uvs = np.array([(0.0, 0.0), (2.0, 0.0), (0.0, 2.0)], dtype=np.float32)
        cpu = build_cpu_mesh(
            positions=fs_positions,
            normals=fs_normals,
            uvs=fs_uvs,
            indices=np.asarray([0, 1, 2], dtype=np.uint32),
        )
        self._resources.fullscreen_mesh = gfx.create_mesh_from_cpu(cpu)

        # Particle billboard quad (4 vertices, indices for 2 triangles).
        bb_positions = np.array([
            (-0.5, -0.5, 0.0), (0.5, -0.5, 0.0),
            (-0.5, 0.5, 0.0), (0.5, 0.5, 0.0),
        ], dtype=np.float32)
        bb_normals = np.zeros((4, 3), dtype=np.float32)
        bb_uvs = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)], dtype=np.float32)
        bb_indices = np.asarray([0, 1, 2, 2, 1, 3], dtype=np.uint32)
        cpu = build_cpu_mesh(
            positions=bb_positions,
            normals=bb_normals,
            uvs=bb_uvs,
            indices=bb_indices,
        )
        self._resources.billboard_mesh = gfx.create_mesh_from_cpu(cpu)

    def _compile_programs(self) -> None:
        """Compile all volumetric and particle GPU programs."""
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

        # Density injection pass fragment shader.
        density_frag = (
            "#version 450 core\n"
            + VOL_COMMON
            + VOL_DENSITY
            + "in vec2 v_UV;\n"
            + "layout(location=0) out float out_Density;\n"
            + "uniform sampler2D u_Depth;\n"
            + "uniform mat4 u_InvViewProjection;\n"
            + "uniform vec2 u_InvScreenSize;\n"
            + "uniform float u_NearPlane;\n"
            + "uniform float u_FarPlane;\n"
            + "uniform int u_DepthSlices;\n"
            + "uniform int u_Slice;\n"
            + "uniform float u_Time;\n"
            + "uniform int u_SourceCount;\n"
            + "uniform vec4 u_SourceBounds[8];\n"
            + "uniform vec4 u_SourceParams[8];\n"
            + "uniform int u_SourceTypes[8];\n"
            + "void main() {\n"
            + "    vec2 uv = v_UV;\n"
            + "    float depth = texture(u_Depth, uv).r;\n"
            + "    if (depth <= 0.0 || depth >= 1.0) {\n"
            + "        out_Density = 0.0;\n"
            + "        return;\n"
            + "    }\n"
            + "    vec3 froxel_uv = vec3(uv, 0.0);\n"
            + "    vec3 world_pos = vol_froxel_world_position(\n"
            + "        froxel_uv, u_Slice, u_InvViewProjection,\n"
            + "        u_NearPlane, u_FarPlane, u_DepthSlices\n"
            + "    );\n"
            + "    float total_density = 0.0;\n"
            + "    for (int s = 0; s < u_SourceCount; s++) {\n"
            + "        if (s >= 8) break;\n"
            + "        int type = u_SourceTypes[s];\n"
            + "        vec4 bounds = u_SourceBounds[s];\n"
            + "        vec4 params = u_SourceParams[s];\n"
            + "        vec3 bmin = bounds.xyz;\n"
            + "        vec3 bmax = bounds.wzy;\n"
            + "        if (world_pos.x < bmin.x || world_pos.x > params.x ||\n"
            + "            world_pos.y < bmin.y || world_pos.y > params.y ||\n"
            + "            world_pos.z < bmin.z || world_pos.z > params.z) {\n"
            + "            continue;\n"
            + "        }\n"
            + "        float d = 0.0;\n"
            + "        if (type == 0) {\n"
            + "            d = vol_global_density(world_pos, params.x, params.y, params.z, params.w);\n"
            + "        } else if (type == 1) {\n"
            + "            d = vol_height_fog_density(world_pos, params.x, params.y, params.z, params.w, 0.0, u_Time);\n"
            + "        } else if (type == 2 || type == 3) {\n"
            + "            mat4 transform = mat4(1.0);\n"
            + "            d = vol_local_box_density(world_pos, transform, params.xyz, params.w, 1.0, 1.0);\n"
            + "        } else if (type == 4) {\n"
            + "            d = vol_procedural_density(world_pos, params.x, int(params.y), params.z, params.w, 0.1, 1.0, 0.0, 0.0, u_Time);\n"
            + "        } else if (type == 5) {\n"
            + "            d = vol_cloud_density(world_pos, params.x, params.y, params.z, params.w, 4, vec3(1,0,0), 1.0, u_Time, 0.1, 1.0);\n"
            + "        }\n"
            + "        total_density += d;\n"
            + "    }\n"
            + "    out_Density = clamp(total_density, 0.0, 10.0);\n"
            + "}\n"
        )
        self._programs["density_injection"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "vol_density.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, density_frag, "vol_density.frag"),
        }, name="vol_density_injection")

        # Volumetric composition pass fragment shader.
        comp_frag = (
            "#version 450 core\n"
            + VOL_COMMON
            + VOL_COMPOSITION
            + "in vec2 v_UV;\n"
            + "layout(location=0) out vec4 out_Color;\n"
            + "uniform sampler2D u_OpaqueHDR;\n"
            + "uniform sampler2D u_SceneDepth;\n"
            + "uniform sampler2D u_VolumeRadiance;\n"
            + "uniform sampler2D u_VolumeTransmittance;\n"
            + "uniform mat4 u_InvViewProjection;\n"
            + "uniform vec2 u_InvScreenSize;\n"
            + "uniform float u_NearPlane;\n"
            + "uniform float u_FarPlane;\n"
            + "uniform int u_DepthSlices;\n"
            + "uniform int u_Slice;\n"
            + "void main() {\n"
            + "    vec2 uv = v_UV;\n"
            + "    float opaque_depth = texture(u_SceneDepth, uv).r;\n"
            + "    if (opaque_depth <= 0.0 || opaque_depth >= 1.0) {\n"
            + "        out_Color = vec4(texture(u_OpaqueHDR, uv).rgb, 1.0);\n"
            + "        return;\n"
            + "    }\n"
            + "    vec3 froxel_uv = vec3(uv, 0.0);\n"
            + "    vec3 world_pos = vol_froxel_world_position(\n"
            + "        froxel_uv, u_Slice, u_InvViewProjection,\n"
            + "        u_NearPlane, u_FarPlane, u_DepthSlices\n"
            + "    );\n"
            + "    float froxel_depth = length(world_pos);\n"
            + "    vec3 integrated = texture(u_VolumeRadiance, uv).rgb;\n"
            + "    float transmittance = texture(u_VolumeTransmittance, uv).r;\n"
            + "    float density_factor = texture(u_VolumeRadiance, uv).a;\n"
            + "    vec4 result = vol_compose(\n"
            + "        texture(u_OpaqueHDR, uv).rgb,\n"
            + "        opaque_depth,\n"
            + "        froxel_depth,\n"
            + "        integrated,\n"
            + "        transmittance,\n"
            + "        density_factor\n"
            + "    );\n"
            + "    out_Color = result;\n"
            + "}\n"
        )
        self._programs["composition"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, fs_vert, "vol_comp.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, comp_frag, "vol_comp.frag"),
        }, name="vol_composition")

    # ------------------------------------------------------------------ passes
    def render_density_injection(
        self,
        depth_tex: TextureHandle,
        inv_view_projection: np.ndarray,
        near_plane: float,
        far_plane: float,
        time: float,
    ) -> None:
        """Inject all registered density sources into the froxel grid."""
        vsys = self.volumetric_system
        if not vsys.settings.density_injection_enabled:
            return
        if vsys.is_empty():
            return
        prog = self._programs.get("density_injection")
        if prog is None:
            return

        sources = vsys.active_sources()
        grid = vsys.grid
        gfx = self.graphics

        density_tex = grid.density_texture
        if density_tex is None:
            return

        for slice_index in range(grid.depth_slices):
            gfx.device.begin_pass(None, clear=True)
            gfx.device.bind_texture(depth_tex, unit=0)
            gfx.device.set_uniform(prog, "u_Depth", 0)
            gfx.device.set_uniform(prog, "u_InvViewProjection", inv_view_projection)
            gfx.device.set_uniform(prog, "u_InvScreenSize",
                                   (1.0 / gfx.width, 1.0 / gfx.height))
            gfx.device.set_uniform(prog, "u_NearPlane", near_plane)
            gfx.device.set_uniform(prog, "u_FarPlane", far_plane)
            gfx.device.set_uniform(prog, "u_DepthSlices", grid.depth_slices)
            gfx.device.set_uniform(prog, "u_Slice", slice_index)
            gfx.device.set_uniform(prog, "u_Time", time)
            gfx.device.set_uniform(prog, "u_SourceCount", min(len(sources), 8))
            for s_idx, source in enumerate(sources[:8]):
                bmin = source.bounds[:3]
                bmax = source.bounds[3:]
                gfx.device.set_uniform(prog, f"u_SourceBounds[{s_idx}]",
                                       (bmin[0], bmin[1], bmin[2], bmax[0]))
                gfx.device.set_uniform(prog, f"u_SourceParams[{s_idx}]",
                                       (bmax[1], bmax[2], source.density, source.material.density_multiplier))
                type_index = {
                    VolumeSourceType.GLOBAL_ATMOSPHERE: 0,
                    VolumeSourceType.HEIGHT_FOG: 1,
                    VolumeSourceType.LOCAL_BOX: 2,
                    VolumeSourceType.LOCAL_SPHERE: 3,
                    VolumeSourceType.PROCEDURAL: 4,
                    VolumeSourceType.CLOUD: 5,
                }.get(source.source_type, 7)
                gfx.device.set_uniform(prog, f"u_SourceTypes[{s_idx}]", type_index)
            gfx.device.draw_indexed(self._resources.fullscreen_mesh, prog, index_count=3, instance_count=1)
            gfx.device.end_pass()
            self.diagnostics["density_injection_passes"] += 1

    def render_composition(
        self,
        opaque_hdr_tex: TextureHandle,
        scene_depth_tex: TextureHandle,
        volume_radiance_tex: TextureHandle | None,
        volume_transmittance_tex: TextureHandle | None,
        inv_view_projection: np.ndarray,
        near_plane: float,
        far_plane: float,
        output_target: object | None = None,
    ) -> None:
        """Compose volumetric radiance with OpaqueHDR (depth-aware)."""
        vsys = self.volumetric_system
        if not vsys.settings.enabled:
            return
        prog = self._programs.get("composition")
        if prog is None:
            return
        grid = vsys.grid
        gfx = self.graphics

        gfx.device.begin_pass(output_target, clear=True)
        gfx.device.bind_texture(opaque_hdr_tex, unit=0)
        gfx.device.bind_texture(scene_depth_tex, unit=1)
        if volume_radiance_tex is not None:
            gfx.device.bind_texture(volume_radiance_tex, unit=2)
        if volume_transmittance_tex is not None:
            gfx.device.bind_texture(volume_transmittance_tex, unit=3)
        gfx.device.set_uniform(prog, "u_OpaqueHDR", 0)
        gfx.device.set_uniform(prog, "u_SceneDepth", 1)
        gfx.device.set_uniform(prog, "u_VolumeRadiance", 2)
        gfx.device.set_uniform(prog, "u_VolumeTransmittance", 3)
        gfx.device.set_uniform(prog, "u_InvViewProjection", inv_view_projection)
        gfx.device.set_uniform(prog, "u_InvScreenSize",
                               (1.0 / gfx.width, 1.0 / gfx.height))
        gfx.device.set_uniform(prog, "u_NearPlane", near_plane)
        gfx.device.set_uniform(prog, "u_FarPlane", far_plane)
        gfx.device.set_uniform(prog, "u_DepthSlices", grid.depth_slices)
        gfx.device.set_uniform(prog, "u_Slice", 0)
        gfx.device.draw_indexed(self._resources.fullscreen_mesh, prog, index_count=3, instance_count=1)
        gfx.device.end_pass()
        self.diagnostics["composition_passes"] += 1

    def render_particle_simulation(
        self,
        gravity: tuple[float, float, float],
        wind: tuple[float, float, float],
        wind_strength: float,
        turbulence: float,
        buoyancy: float,
        dt: float,
        time: float,
    ) -> None:
        """Run GPU particle simulation compute dispatch."""
        if self.particle_system is None or not self.particle_system.initialized():
            return
        prog = self.particle_system.simulate_program
        if prog is None:
            return
        gfx = self.graphics.device
        gfx.dispatch(
            prog,
            group_x=(self.particle_system.max_particles + 63) // 64,
        )
        self.diagnostics["particle_simulation_dispatches"] += 1

    def render_particle_density_injection(
        self,
        froxel_origin: tuple[float, float, float],
        froxel_size: tuple[float, float, float],
        grid_width: int,
        grid_height: int,
        grid_depth: int,
    ) -> None:
        """Inject GPU particle density into the shared froxel medium."""
        if self.particle_system is None or not self.particle_system.initialized():
            return
        prog = self.particle_system.density_injection_program
        if prog is None:
            return
        gfx = self.graphics.device
        gfx.dispatch(
            prog,
            group_x=(self.particle_system.max_particles + 63) // 64,
        )
        self.diagnostics["particle_density_injection_dispatches"] += 1

    def render_particle_billboards(
        self,
        view_projection: np.ndarray,
        camera_right: tuple[float, float, float],
        camera_up: tuple[float, float, float],
        output_target: object | None = None,
    ) -> None:
        """Render GPU billboard particles."""
        if self.particle_system is None or not self.particle_system.initialized():
            return
        prog = self.particle_system.billboard_program
        if prog is None:
            return
        gfx = self.graphics
        gfx.device.begin_pass(output_target, clear=False)
        gfx.device.set_uniform(prog, "u_ViewProjection", view_projection)
        gfx.device.set_uniform(prog, "u_CameraRight", camera_right)
        gfx.device.set_uniform(prog, "u_CameraUp", camera_up)
        gfx.device.set_uniform(prog, "u_MaxParticles", self.particle_system.max_particles)
        gfx.device.draw_indexed(
            self._resources.billboard_mesh, prog,
            index_count=6,
            instance_count=self.particle_system.max_particles,
        )
        gfx.device.end_pass()
        self.diagnostics["particle_billboard_draws"] += 1

    def shutdown(self) -> None:
        if self.volumetric_system is not None:
            self.volumetric_system.shutdown()
        if self.particle_system is not None:
            self.particle_system.shutdown()
        self._initialized = False


__all__ = [
    "VolumetricPassResources",
    "VolumetricPasses",
]
