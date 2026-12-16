"""W3-4 GPUParticleSystem: GPU-resident particle pool with emitters, simulation,
billboard rendering, and volumetric density injection.

Python owns emitter creation/parameters/spawn requests. GPU owns per-particle
simulation (position, velocity, age, lifetime, size, color, orientation, alive).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math

import numpy as np

from engine import ShaderStage
from engine.graphics.handles import BufferHandle, ShaderHandle, TextureHandle
from engine.graphics.types import BufferType, BufferUsage


class ParticleOutputMode(str, Enum):
    """How particles contribute to rendering."""

    BILLBOARD = "billboard"
    VOLUMETRIC_DENSITY = "volumetric_density"


@dataclass(slots=True)
class ParticleEmitter:
    """Emitter configuration (Python-owned coarse parameters)."""

    emitter_id: str
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: tuple[float, float, float] = (0.0, 1.0, 0.0)
    spawn_rate: float = 10.0  # particles per second
    burst_count: int = 0
    burst_interval: float = 1.0
    lifetime: float = 2.0
    lifetime_variance: float = 0.5
    speed: float = 2.0
    speed_variance: float = 0.5
    size: float = 0.5
    size_variance: float = 0.2
    color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    gravity: tuple[float, float, float] = (0.0, -9.81, 0.0)
    drag: float = 0.1
    wind_influence: float = 0.5
    buoyancy: float = 0.0
    turbulence: float = 0.1
    output_mode: ParticleOutputMode = ParticleOutputMode.BILLBOARD
    density_contribution: float = 0.1
    influence_radius: float = 1.0
    max_particles: int = 1000
    enabled: bool = True

    def __post_init__(self) -> None:
        self.direction = np.asarray(self.direction, dtype=np.float32)
        n = np.linalg.norm(self.direction)
        if n > 0:
            self.direction = (self.direction / n).tolist()
        self.gravity = np.asarray(self.gravity, dtype=np.float32)
        self.color = tuple(float(c) for c in self.color)


@dataclass(slots=True)
class ParticleDiagnostics:
    """Runtime diagnostics for the particle system."""

    active_emitters: int = 0
    particle_capacity: int = 0
    active_particles: int = 0
    spawn_requests: int = 0
    simulation_dispatches: int = 0
    billboard_draw_submissions: int = 0
    density_injection_dispatches: int = 0

    def reset(self) -> None:
        self.active_emitters = 0
        self.active_particles = 0
        self.spawn_requests = 0
        self.simulation_dispatches = 0
        self.billboard_draw_submissions = 0
        self.density_injection_dispatches = 0


# Particle record layout (matches GLSL in volumetric_shaders.py):
#   position vec4 (xyz=position, w=size)
#   velocity vec4 (xyz=velocity, w=drag)
#   color vec4 (rgb=color, a=alpha)
#   state vec4 (x=age, y=lifetime, z=emitter_id, w=alive)
#   rotation vec4 (xyz=axis, w=angle)
PARTICLE_STRIDE = 6 * 16  # 6 vec4 * 16 bytes = 96 bytes per particle


@dataclass(slots=True)
class GPUParticleSystem:
    """GPU-resident particle system.

    Owns particle buffers, emitter registry, spawn/simulation/billboard
    programs, and density injection integration with VolumetricSystem.
    """

    graphics: object
    max_particles: int = 4096
    _emitters: dict[str, ParticleEmitter] = field(default_factory=dict)
    _particle_buffer: BufferHandle | None = None
    _spawn_program: ShaderHandle | None = None
    _simulate_program: ShaderHandle | None = None
    _billboard_program: ShaderHandle | None = None
    _density_injection_program: ShaderHandle | None = None
    _initialized: bool = False
    diagnostics: ParticleDiagnostics = field(default_factory=ParticleDiagnostics)

    def __post_init__(self) -> None:
        self.max_particles = max(1, int(self.max_particles))
        self.diagnostics = ParticleDiagnostics(particle_capacity=self.max_particles)

    # ------------------------------------------------------------------ lifecycle
    def initialize(self) -> None:
        """Allocate GPU particle buffer and compile programs."""
        if self._initialized:
            return
        self._initialized = True
        gfx = self.graphics

        # Particle storage buffer (GPU-resident).
        byte_size = self.max_particles * PARTICLE_STRIDE
        self._particle_buffer = gfx.device.create_buffer(
            buffer_type=BufferType.STORAGE,
            usage=BufferUsage.DYNAMIC,
            byte_size=byte_size,
        )

        # Compile GPU programs.
        self._compile_programs()

        self.diagnostics.particle_capacity = self.max_particles

    def _compile_programs(self) -> None:
        """Compile spawn, simulate, billboard, and density injection programs."""
        gfx = self.graphics.device

        # Particle simulation compute shader.
        sim_source = """
#version 450 core
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
#define MAX_PARTICLES 8192
layout(std430, binding = 0) buffer ParticleBuffer {
    vec4 positions[MAX_PARTICLES];
    vec4 velocities[MAX_PARTICLES];
    vec4 colors[MAX_PARTICLES];
    vec4 states[MAX_PARTICLES];
    vec4 rotations[MAX_PARTICLES];
};
uniform vec3 u_Gravity;
uniform vec3 u_Wind;
uniform float u_WindStrength;
uniform float u_Turbulence;
uniform float u_Buoyancy;
uniform float u_Dt;
uniform float u_Time;
uniform int u_MaxParticles;

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= u_MaxParticles || i >= MAX_PARTICLES) return;
    if (states[i].w <= 0.0) return;
    // Age.
    states[i].x += u_Dt;
    if (states[i].x >= states[i].y) {
        states[i].w = 0.0;
        return;
    }
    // Forces.
    vec3 acc = u_Gravity;
    acc += u_Wind * u_WindStrength;
    acc += vec3(0.0, u_Buoyancy, 0.0);
    acc += vec3(
        sin(u_Time * 2.0 + positions[i].x) * u_Turbulence,
        cos(u_Time * 3.0 + positions[i].z) * u_Turbulence,
        sin(u_Time * 2.5 + positions[i].y) * u_Turbulence
    );
    velocities[i].xyz += acc * u_Dt;
    velocities[i].xyz *= (1.0 - velocities[i].w * u_Dt);
    positions[i].xyz += velocities[i].xyz * u_Dt;
    // Lifetime fade.
    float life = states[i].x / max(states[i].y, 0.001);
    colors[i].a = clamp(1.0 - life, 0.0, 1.0);
}
"""
        self._simulate_program = gfx.create_shader(ShaderStage.COMPUTE, sim_source, "particles_simulate")

        # Billboard vertex shader.
        billboard_vert = """
#version 450 core
#define MAX_PARTICLES 8192
layout(std430, binding = 0) buffer ParticleBuffer {
    vec4 positions[MAX_PARTICLES];
    vec4 velocities[MAX_PARTICLES];
    vec4 colors[MAX_PARTICLES];
    vec4 states[MAX_PARTICLES];
    vec4 rotations[MAX_PARTICLES];
};
uniform mat4 u_ViewProjection;
uniform vec3 u_CameraRight;
uniform vec3 u_CameraUp;
uniform int u_MaxParticles;
in vec2 v_UV;
flat out vec4 v_Color;
void main() {
    int i = int(gl_VertexID / 4);
    if (i >= u_MaxParticles || i >= MAX_PARTICLES || states[i].w <= 0.0) {
        gl_Position = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }
    vec2 corner = v_UV * 2.0 - 1.0;
    vec3 right = u_CameraRight * (corner.x * positions[i].w * 0.5);
    vec3 up = u_CameraUp * (corner.y * positions[i].w * 0.5);
    vec3 world_pos = positions[i].xyz + right + up;
    gl_Position = u_ViewProjection * vec4(world_pos, 1.0);
    v_Color = colors[i];
}
"""
        billboard_frag = """
#version 450 core
in vec4 v_Color;
layout(location=0) out vec4 out_Color;
void main() {
    out_Color = v_Color;
}
"""
        vs = gfx.create_shader(ShaderStage.VERTEX, billboard_vert, "particles_billboard.vert")
        fs = gfx.create_shader(ShaderStage.FRAGMENT, billboard_frag, "particles_billboard.frag")
        self._billboard_program = gfx.create_program(
            {ShaderStage.VERTEX: vs, ShaderStage.FRAGMENT: fs}, name="particles_billboard"
        )

        # Density injection compute shader.
        inject_source = """
#version 450 core
layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
#define MAX_PARTICLES 8192
#define MAX_GRID_CELLS 262144
layout(std430, binding = 0) buffer ParticleBuffer {
    vec4 positions[MAX_PARTICLES];
    vec4 velocities[MAX_PARTICLES];
    vec4 colors[MAX_PARTICLES];
    vec4 states[MAX_PARTICLES];
    vec4 rotations[MAX_PARTICLES];
};
layout(std430, binding = 1) buffer DensityBuffer {
    float density[MAX_GRID_CELLS];
};
uniform vec3 u_FroxelOrigin;
uniform vec3 u_FroxelSize;
uniform int u_GridWidth;
uniform int u_GridHeight;
uniform int u_GridDepth;
uniform int u_MaxParticles;
uniform float u_DensityContribution;

void main() {
    int i = int(gl_GlobalInvocationID.x);
    if (i >= u_MaxParticles || i >= MAX_PARTICLES || states[i].w <= 0.0) return;
    vec3 local = (positions[i].xyz - u_FroxelOrigin) / u_FroxelSize;
    int ix = int(floor(local.x));
    int iy = int(floor(local.y));
    int iz = int(floor(local.z));
    if (ix < 0 || ix >= u_GridWidth || iy < 0 || iy >= u_GridHeight || iz < 0 || iz >= u_GridDepth) return;
    int index = (iz * u_GridHeight + iy) * u_GridWidth + ix;
    if (index < 0 || index >= MAX_GRID_CELLS) return;
    // Accumulate density contribution (simple write; overlapping handled by
    // last-write-wins in this reference implementation).
    density[index] = u_DensityContribution * colors[i].a;
}
"""
        self._density_injection_program = gfx.create_shader(
            ShaderStage.COMPUTE, inject_source, "particles_density_injection"
        )

    # ------------------------------------------------------------------ emitter management
    def register_emitter(self, emitter: ParticleEmitter) -> None:
        self._emitters[emitter.emitter_id] = emitter
        self.diagnostics.active_emitters = len([e for e in self._emitters.values() if e.enabled])

    def unregister_emitter(self, emitter_id: str) -> bool:
        result = self._emitters.pop(emitter_id, None) is not None
        self.diagnostics.active_emitters = len([e for e in self._emitters.values() if e.enabled])
        return result

    def enable_emitter(self, emitter_id: str, enabled: bool = True) -> bool:
        emitter = self._emitters.get(emitter_id)
        if emitter is None:
            return False
        emitter.enabled = enabled
        self.diagnostics.active_emitters = len([e for e in self._emitters.values() if e.enabled])
        return True

    def get_emitter(self, emitter_id: str) -> ParticleEmitter | None:
        return self._emitters.get(emitter_id)

    def active_emitters(self) -> list[ParticleEmitter]:
        return [e for e in self._emitters.values() if e.enabled]

    # ------------------------------------------------------------------ spawn commands
    def request_spawn(self, emitter_id: str, count: int, dt: float) -> int:
        """Request spawn from an emitter (coarse Python command). Returns number requested."""
        emitter = self._emitters.get(emitter_id)
        if emitter is None or not emitter.enabled:
            return 0
        rate = emitter.spawn_rate * dt
        requested = int(count) if count > 0 else int(rate)
        requested = min(requested, emitter.max_particles)
        self.diagnostics.spawn_requests += requested
        return requested

    # ------------------------------------------------------------------ GPU accessors
    @property
    def particle_buffer(self) -> BufferHandle | None:
        return self._particle_buffer

    @property
    def simulate_program(self) -> ShaderHandle | None:
        return self._simulate_program

    @property
    def billboard_program(self) -> ShaderHandle | None:
        return self._billboard_program

    @property
    def density_injection_program(self) -> ShaderHandle | None:
        return self._density_injection_program

    def initialized(self) -> bool:
        return self._initialized

    def shutdown(self) -> None:
        if not self._initialized:
            return
        if self._particle_buffer is not None:
            try:
                self.graphics.device.destroy_buffer(self._particle_buffer)
            except Exception:
                pass
        self._particle_buffer = None
        self._emitters.clear()
        self._initialized = False


__all__ = [
    "ParticleOutputMode",
    "ParticleEmitter",
    "ParticleDiagnostics",
    "GPUParticleSystem",
    "PARTICLE_STRIDE",
]
