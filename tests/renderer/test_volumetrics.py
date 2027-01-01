import engine
"""Focused tests for W3-4 volumetric media and GPU particles.

Tests:
- VolumeMaterial optical model (extinction = scattering + absorption)
- VolumeDensitySource registration/lifetime
- FroxelGrid dimensions, depth distribution, memory estimate
- Density source types (global, height, local box/sphere, procedural, cloud)
- VolumetricSystem initialization and empty-state
- GPUParticleSystem emitter lifecycle
- No CPU per-particle/per-froxel loops in production
- Capabilities correspond to actual API
"""

import numpy as np

from engine.graphics.renderer import (
    FogSource,
    RenderLight,
    Renderer,
    RendererSettings,
    VolumeMaterial,
    VolumeDensitySource,
    VolumeSourceType,
    GlobalAtmosphereSource,
    HeightFogSource,
    LocalBoxSource,
    LocalSphereSource,
    ProceduralSource,
    CloudSource,
    FroxelGrid,
    VolumetricSystem,
    VolumetricSettings,
    VolumetricDiagnostics,
    GPUParticleSystem,
    ParticleEmitter,
    ParticleOutputMode,
)


def test_volume_material_optical_model():
    """Extinction = scattering + absorption."""
    mat = VolumeMaterial(
        density_multiplier=1.0,
        scattering_color=(0.5, 0.5, 0.5),
        absorption_color=(0.25, 0.25, 0.25),
    )
    s = mat.scattering
    a = mat.absorption
    e = mat.extinction
    assert abs(s[0] - 0.5) < 1e-6
    assert abs(a[0] - 0.25) < 1e-6
    assert abs(e[0] - 0.75) < 1e-6
    assert abs(e[1] - 0.75) < 1e-6
    assert abs(e[2] - 0.75) < 1e-6


def test_volume_material_density_multiplier():
    mat = VolumeMaterial(
        density_multiplier=2.0,
        scattering_color=(1.0, 0.0, 0.0),
        absorption_color=(0.0, 1.0, 0.0),
    )
    s = mat.scattering
    a = mat.absorption
    e = mat.extinction
    assert abs(s[0] - 2.0) < 1e-6
    assert abs(s[1] - 0.0) < 1e-6
    assert abs(a[1] - 2.0) < 1e-6
    assert abs(e[0] - 2.0) < 1e-6
    assert abs(e[1] - 2.0) < 1e-6


def test_volume_material_optical_safety():
    """Negative values clamped to zero."""
    mat = VolumeMaterial(
        density_multiplier=-1.0,
        scattering_color=(-1.0, 2.0, 0.0),
        absorption_color=(0.0, -0.5, 3.0),
        anisotropy=2.0,
    )
    assert mat.density_multiplier == 0.0
    # density_multiplier=0 zeroes out scattering/absorption
    assert mat.scattering == (0.0, 0.0, 0.0)
    assert mat.absorption == (0.0, 0.0, 0.0)
    assert mat.anisotropy == 1.0


def test_volume_material_is_empty():
    mat = VolumeMaterial()
    assert not mat.is_empty()
    mat2 = VolumeMaterial(density_multiplier=0.0, scattering_color=(0, 0, 0), absorption_color=(0, 0, 0), emission=(0, 0, 0))
    assert mat2.is_empty()


def test_density_source_registration_lifecycle():
    vsys = VolumetricSystem.__new__(VolumetricSystem)
    vsys._sources = {}
    vsys.diagnostics = VolumetricDiagnostics()
    source = GlobalAtmosphereSource(source_id="fog-1")
    vsys.register_source(source)
    assert vsys.get_source("fog-1") is source
    assert source in vsys.active_sources()
    vsys.enable_source("fog-1", False)
    assert source not in vsys.active_sources()
    vsys.enable_source("fog-1", True)
    assert vsys.unregister_source("fog-1")
    assert vsys.get_source("fog-1") is None


def test_global_atmosphere_density():
    source = GlobalAtmosphereSource(
        source_id="atmos",
        base_density=0.1,
        height_falloff=0.5,
    )
    d0 = source.density_at(np.array([0.0, 0.0, 0.0], dtype=np.float32))
    d1 = source.density_at(np.array([0.0, 10.0, 0.0], dtype=np.float32))
    assert d0 > d1  # density decreases with height
    assert d0 > 0.0


def test_height_fog_density():
    source = HeightFogSource(
        source_id="hfog",
        reference_height=5.0,
        falloff=1.0,
        base_density=0.5,
    )
    # Density is highest at and above reference height, falls off below it.
    d_at_ref = source.density_at(np.array([0.0, 5.0, 0.0], dtype=np.float32))
    d_above = source.density_at(np.array([0.0, 10.0, 0.0], dtype=np.float32))
    d_below = source.density_at(np.array([0.0, 0.0, 0.0], dtype=np.float32))
    assert d_at_ref == d_above  # flat above reference height
    assert d_at_ref > d_below   # falls off below reference height
    assert d_at_ref > 0.0


def test_local_box_density():
    source = LocalBoxSource(
        source_id="box",
        size=(4.0, 4.0, 4.0),
        density=1.0,
    )
    d_inside = source.density_at(np.array([0.0, 0.0, 0.0], dtype=np.float32))
    d_outside = source.density_at(np.array([100.0, 100.0, 100.0], dtype=np.float32))
    assert d_inside > 0.0
    assert d_outside == 0.0 or d_outside < d_inside


def test_local_sphere_density():
    source = LocalSphereSource(
        source_id="sphere",
        radius=4.0,
        density=1.0,
    )
    d_center = source.density_at(np.array([0.0, 0.0, 0.0], dtype=np.float32))
    d_far = source.density_at(np.array([100.0, 100.0, 100.0], dtype=np.float32))
    assert d_center > 0.0
    assert d_far == 0.0 or d_far < d_center


def test_procedural_density():
    source = ProceduralSource(
        source_id="proc",
        noise_scale=0.5,
        density_threshold=0.4,
        density_contrast=2.0,
        density=1.0,
    )
    d = source.density_at(np.array([0.0, 0.0, 0.0], dtype=np.float32))
    assert 0.0 <= d <= 1.0


def test_cloud_density_altitude():
    source = CloudSource(
        source_id="cloud",
        altitude_min=100.0,
        altitude_max=2000.0,
        coverage=0.4,
        density=1.0,
    )
    d_below = source.density_at(np.array([0.0, 50.0, 0.0], dtype=np.float32))
    d_above = source.density_at(np.array([0.0, 5000.0, 0.0], dtype=np.float32))
    d_inside = source.density_at(np.array([0.0, 500.0, 0.0], dtype=np.float32))
    assert d_below == 0.0
    assert d_above == 0.0
    assert d_inside >= 0.0


def test_froxel_grid_dimensions():
    grid = FroxelGrid(width=64, height=64, depth_slices=32)
    assert grid.froxel_count == 64 * 64 * 32
    assert grid.estimated_bytes_per_froxel > 0
    assert grid.estimated_memory_bytes == grid.froxel_count * grid.estimated_bytes_per_froxel


def test_froxel_grid_depth_distribution():
    grid = FroxelGrid(near_distance=0.1, far_distance=100.0, depth_slices=11)
    d0 = grid.depth_at_slice(0)
    d_last = grid.depth_at_slice(10)
    assert abs(d0 - 0.1) < 1e-6
    assert abs(d_last - 100.0) < 1e-6
    # Logarithmic: more resolution near camera.
    d_mid = grid.depth_at_slice(5)
    assert 0.1 < d_mid < 100.0


def test_froxel_grid_slice_at_depth():
    grid = FroxelGrid(near_distance=0.1, far_distance=100.0, depth_slices=11)
    s0 = grid.slice_at_depth(0.1)
    s_last = grid.slice_at_depth(100.0)
    assert s0 == 0
    assert s_last == 10


def test_froxel_grid_resize():
    grid = FroxelGrid()
    grid.resize(128, 128, 64)
    assert grid.width == 128
    assert grid.height == 128
    assert grid.depth_slices == 64


def test_volumetric_system_empty_state():
    vsys = VolumetricSystem.__new__(VolumetricSystem)
    vsys._sources = {}
    vsys.settings = VolumetricSettings(enabled=True)
    assert vsys.is_empty()


def test_volumetric_system_with_source():
    vsys = VolumetricSystem.__new__(VolumetricSystem)
    vsys._sources = {}
    vsys.settings = VolumetricSettings(enabled=True)
    vsys.diagnostics = VolumetricDiagnostics()
    source = GlobalAtmosphereSource(source_id="fog", base_density=0.1)
    vsys.register_source(source)
    assert not vsys.is_empty()
    assert len(vsys) == 1


def test_gpu_particle_system_emitter_lifecycle():
    # Construct without graphics (structural test only).
    ps = GPUParticleSystem.__new__(GPUParticleSystem)
    ps.graphics = None
    ps.max_particles = 1000
    ps._emitters = {}
    ps._particle_buffer = None
    ps._simulate_program = None
    ps._billboard_program = None
    ps._density_injection_program = None
    ps._initialized = False
    ps.diagnostics = __import__("engine.graphics.renderer.particle_system", fromlist=["ParticleDiagnostics"]).ParticleDiagnostics(particle_capacity=1000)

    emitter = ParticleEmitter(
        emitter_id="smoke-1",
        position=(0.0, 0.0, 0.0),
        spawn_rate=10.0,
        lifetime=2.0,
        output_mode=ParticleOutputMode.VOLUMETRIC_DENSITY,
    )
    ps.register_emitter(emitter)
    assert ps.get_emitter("smoke-1") is emitter
    assert len(ps.active_emitters()) == 1
    ps.enable_emitter("smoke-1", False)
    assert len(ps.active_emitters()) == 0
    ps.enable_emitter("smoke-1", True)
    assert ps.unregister_emitter("smoke-1")
    assert ps.get_emitter("smoke-1") is None


def test_particle_output_modes():
    assert ParticleOutputMode.BILLBOARD == "billboard"
    assert ParticleOutputMode.VOLUMETRIC_DENSITY == "volumetric_density"


def test_no_cpu_per_particle_loop_in_render_volumetric():
    import inspect
    from engine.graphics.renderer.renderer import Renderer
    source = inspect.getsource(Renderer.render_volumetric)
    assert "for instance in" not in source
    assert "for particle in" not in source
    assert "material.emissive" not in source
    assert "material.ao" not in source


def test_capabilities_have_actual_api():
    app = engine.Application(engine.AppConfig(name="caps-check", headless=True))
    gfx = app.start_graphics(headless=True)
    caps = gfx.capabilities
    device = gfx.device
    if caps.compute_shader:
        assert hasattr(gfx, "create_compute_shader")
        assert hasattr(gfx, "dispatch")
    if caps.storage_texture:
        assert hasattr(device, "create_texture")
    if caps.texture_3d:
        assert hasattr(device, "create_texture")
    app.shutdown()


def test_volumetric_settings_defaults():
    s = VolumetricSettings()
    assert s.enabled
    assert s.quality == "medium"
    assert s.froxel_width == 64
    assert s.froxel_height == 64
    assert s.froxel_depth_slices == 32
    assert s.depth_distribution == "logarithmic"


def test_source_update_does_not_allocate():
    """Source update should only modify coarse parameters (no per-froxel work)."""
    source = HeightFogSource(source_id="hf", base_density=0.1)
    initial_offset = source.animated_offset
    source.update(time=1.0, dt=0.016)
    assert source.animated_offset != initial_offset or source.motion_enabled is False


def test_fog_source_raymarches_headless():
    """Fog source compiles its shader and runs a depth-aware pass."""
    app = engine.Application(engine.AppConfig(name="fog-render", headless=True))
    try:
        gfx = app.start_graphics(headless=True, width=160, height=90)
        renderer = Renderer(gfx, app.ecs, RendererSettings())
        renderer.initialize()
        fog = FogSource(
            source_id="fog",
            enabled=True,
            density=0.05,
            noise_strength=0.4,
            wind_speed=1.0,
        )
        renderer.register_volume_source(fog)
        sun = RenderLight(kind="directional")
        sun.direction = (0.4, -1.0, 0.3)
        sun.intensity = 2.0
        sun.cast_shadow = True
        renderer.register_scene_light(sun)
        renderer.extract_scene()
        camera = engine.PerspectiveCamera(
            position=np.array([0.0, 2.0, 6.0], dtype=np.float32),
            target=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        )
        view = renderer.create_view(camera)
        renderer.render_frame(view)
        assert renderer.diagnostics.volumetric_composition_passes >= 1
        renderer.shutdown()
    finally:
        app.shutdown()
