# Legacy Knowledge Harvest — PyMordial Engine Restructuring

**Status:** Harvest complete. This document records behavioral knowledge from the
legacy repository before legacy tests/examples/projects/modules are retired.

**Purpose:** Answer "What do we need to remember when rebuilding PyMordial cleanly?"

**Scope:** Knowledge only. No file-by-file migration plan. No implementation
details preserved unless they encode an externally observable behavior guarantee.

---

## 1. Lean Core Requirements

The future lean Engine must provide these subsystems. For each: purpose,
behavioral guarantees, public contract needed by Modules/Projects, important
regressions, future test requirements, and what not to preserve.

### Application Host (`ProjectApp` / `ProjectConfig`)

**Purpose:** Single entry point that owns the engine lifecycle: window, render
context, pipeline, ECS, physics, audio, input, cameras, UI, state manager, debug
subsystem, and module host. Validates configuration before allocating GPU
resources.

**Behavioral guarantees:**
- Configuration is validated *before* any GPU context is created
  (`validate_project_config` → `raise_for_errors`). Malformed projects fail with
  a readable message, not a driver crash.
- Startup is ordered: config validation → quality preset → RenderContext (window
  + GL 4.5) → RenderPipeline → ECS + Physics → Input + Loop → Audio/Camera/UI/
  State → Debug subsystem (only if `enable_debug` and not headless).
- Window resize propagates through a single entry point
  (`RenderContext.resize`) that updates the GL viewport *and* forwards to
  `RenderPipeline.resize`, which reallocates every intermediate target
  (G-Buffer, SSRT-AO + blur pair, SSRT-GI, SSRT-Reflections, TAA/SMAA,
  volumetrics, bloom, HDR, final LDR). Resizing only the viewport leaves passes
  at old dimensions and the final blit covers a fraction of the window.
- Debug subsystem (F1/F2/F3) is sacred: game code must never intercept or
  swallow `F1`/`F2`/`F3`. Stripped only in release builds.

**Public contract needed:**
- `ProjectConfig` dataclass with display, physics, quality, debug, asset_dir,
  project_root, settings_export_path, script_paths fields.
- `ProjectApp(config)` constructor; `app.run()`, `app.step_frame(dt)`,
  `app.stop()`.
- Module host integration: `app.load_modules(registry)`, `app.add_module()`,
  `app.get_module()`, `app.register_render_feature()`.
- World builder: `app.set_world_builder(builder)`.

**Important regressions:**
- Headless mode must not initialize audio hardware or create a visible window.
- `enable_debug=False` must skip the debug subsystem entirely (no GL/imgui
  allocation).
- `headless=True` + `fullscreen=True` must be rejected as mutually exclusive.

**Future test requirements:**
- Config validation rejects bad resolution/tick/preset/gravity/title.
- Headless app constructs and runs N frames without a display.
- Debug subsystem absent when `enable_debug=False` or `headless=True`.
- Resize reallocates all intermediate render targets (not just viewport).

**Do not preserve:**
- The 116KB monolithic `pipeline.py` as a single file (implementation detail).
- Direct `engine.debug` imports from `ProjectApp` (coupling to be removed).

---

### Module Host / Registry / Manifest

**Purpose:** Declarative module metadata, deterministic dependency resolution,
ordered attach with rollback, and lifecycle hosting.

**Behavioral guarantees:**
- `ModuleRegistry.resolve()` returns modules in deterministic dependency order
  (ties broken by module id).
- `ModuleHost.attach_all()` rolls back all previously attached modules on any
  failure (no partial attach state).
- Manifest validation is side-effect free: never imports or executes module code.
- Modules without a manifest are treated as gameplay modules with no
  dependencies, ordered after declared modules.
- Duplicate registration, missing required dependency, dependency cycle, and
  self-dependency are all rejected.

**Public contract needed:**
- `ModuleManifest(id, version, api_version, role, entry, dependencies,
  capabilities, config_schema, description)`.
- `ModuleRole.GAMEPLAY / RENDER_FEATURE / TOOL`.
- `ModuleRegistry.register(module_id, factory, manifest)`, `resolve()`,
  `validate()`.
- `ModuleHost.attach_all(app)`, `detach_all(app)`.
- `ProjectModule` base class with `on_attach/on_fixed_update/on_update/on_ui/
  on_event/on_detach`.
- `RenderFeatureModule.on_register(services)`, `ToolModule`.

**Important regressions:**
- Rollback must detach in reverse order and clear event subscriptions.
- Render features register via `app.register_render_feature()`, not by reaching
  into `RenderPipeline` internals.

**Future test requirements:**
- Manifest validation rejects bad id/version/api_version/entry/self-dep.
- Cycle detection rejects circular dependencies.
- Attach rollback detaches all previously attached modules on failure.
- Render feature registration through `RenderServices` surface only.

**Do not preserve:**
- Assumption that modules live under `engine.modules` (manifest `entry` is just
  an import path string).

---

### ECS (`engine.core.ecs.EntityManager`)

**Purpose:** Cache-aligned, contiguous SoA storage for transforms, physics
state, and material parameters; direct GPU SSBO DMA; zero-allocation entity
spawn/despawn via free-list.

**Behavioral guarantees:**
- 32-byte vertex layout asserted at import time (`VERTEX_DTYPE.itemsize == 32`).
- Stable external 32-bit entity IDs with dense-to-sparse mapping.
- O(1) allocation and swap-and-pop freeing.
- `cache_previous_physics_state()` / `interpolate_render_transforms(alpha)` for
  sub-frame smoothing between fixed ticks.
- Static/dynamic entity slicing with dirty-flag tracking.

**Public contract needed:**
- `create_entity(...)`, `free(entity_id)`, `get_dense_index(entity_id)`,
- `rigid_body_state`, `world_transforms`, `scales`, `material_data` arrays.
- `TransformProxy` for zero-allocation transform access.
- `interpolate_render_transforms(alpha)`.

**Important regressions:**
- The 32-byte vertex stride must not change silently (GPU SSBO layout depends
  on it).
- Static/dynamic split must not mark static dirty when dynamic entities spawn.

**Future test requirements:**
- EntityPool allocation/dense mapping, swap-and-pop removal.
- ECS memory layout and static/dynamic slicing.
- Interpolation alpha correctness.

**Do not preserve:**
- Hardcoded `ENTITY_SHAPES = ("cube", "sphere", "plane", "capsule", "cylinder",
  "cone", "water")` as engine-enforced (gameplay concern).

---

### Events (`engine.events`)

**Purpose:** Type-safe synchronous publish-subscriber with priority listeners,
queued deferred dispatch, and a global default bus.

**Behavioral guarantees:**
- Higher priority numbers execute earlier.
- `stop_propagation()` halts dispatch to lower-priority listeners.
- Exceptions in one handler do not kill other handlers (logged, not propagated).
- `flush()` dispatches queued events in FIFO order.

**Public contract needed:**
- `subscribe_event(event_type, handler, priority)`, `unsubscribe_event`,
- `publish_event`, `queue_event`, `flush_events`.
- `Event` base class with `stop_propagation()`.

**Important regressions:**
- Module host subscriptions must be cleaned up on detach/rollback.

**Future test requirements:**
- Priority dispatch order, stop propagation, queued FIFO dispatch, exception
  isolation.

**Do not preserve:**
- None significant.

---

### Time (`engine.time.TimeSystem`)

**Purpose:** Multi-domain time (RealTime, GameTime, PhysicsTime) with time
scale, pause, accumulator clamping, and FPS estimation.

**Behavioral guarantees:**
- Frame time clamped to `max_delta_time` to prevent accumulator death-spiral.
- `time_scale` modulates game delta (0.0 = paused, range 0–10).
- `TimeScaleChangedEvent` published on scale change.
- FPS estimated over 0.5s windows.

**Public contract needed:**
- `tick(raw_dt) → (clamped_real_dt, game_dt)`, `pause()`, `resume()`,
- `set_time_scale(scale)`, `step_fixed_tick()`.

**Important regressions:**
- Pause must freeze game time while real time/UI continues.

**Future test requirements:**
- Time domains and dilation, accumulator clamping, pause/resume, stopwatch,
- cooldown.

**Do not preserve:**
- None significant.

---

### Input Primitives (`engine.input`)

**Purpose:** Dual-device (keyboard/mouse + gamepad) input with action/axis/
vector bindings, input contexts, deadzones, diagonal clamping, hot-plugging,
haptics.

**Behavioral guarantees:**
- Action edge detection (pressed/down/released).
- Circular stick deadzones and diagonal vector clamping.
- Gamepad hot-plugging.
- Mouse grab/capture with focus-loss release.

**Public contract needed:**
- `InputManager.bind_action(...)`, `get_axis(...)`, `get_vector2(...)`,
- `is_action_down/pressed/released(...)`, `set_mouse_grab(...)`.
- `ActionBinding`, `AxisBinding`, `Vector2Binding`, `InputContext`,
- `InputContextStack`.

**Important regressions:**
- `F1`/`F2`/`F3` must never be consumed by gameplay input contexts.

**Future test requirements:**
- Action edge detection, context stack priority, action consumption,
- bindings serialization.

**Do not preserve:**
- `RAW_XBOX_BUTTON_MAP` hardcoding (implementation detail).

---

### Camera Primitives (`engine.camera`)

**Purpose:** View/projection matrices, forward/right/up vectors, camera
management and blending.

**Behavioral guarantees:**
- Reversed-Z projection support.
- Cached view/projection matrices with dirty flags.
- `CameraManager` supports named cameras, blending, and active camera
  selection.

**Public contract needed:**
- `VirtualCamera(position, target, up, fov, near, far, aspect_ratio)`,
- `get_view_matrix()`, `get_projection_matrix(reverse_z)`,
- `get_forward_vector()`, `get_right_vector()`.
- `CameraManager.register_camera(name, camera, make_active)`,
- `active_camera`.

**Important regressions:**
- Free-fly and follow cameras invert raw device delta by convention (callers
  pass `-rel_x, -rel_y`).

**Future test requirements:**
- Camera matrices, free-fly movement, orbit angles, camera manager blending.

**Do not preserve:**
- `CharacterCamera` alias (backwards-compat shim).

---

### Physics Primitives (`engine.physics`)

**Purpose:** Rapier3D rigid-body dynamics, kinematic character motor, physics
grabber, interactive props, raycast vehicle.

**Behavioral guarantees:**
- GIL released during Rapier simulation stepping.
- `sync_to_ecs(ecs)` batch-syncs transforms into contiguous ECS memory.
- Character motor: ground clamping, curb autostepping (≤0.3m), slope sliding
  (≤45°), variable jump, air control.
- Physics grabber is opt-in and decoupled from locomotion.

**Public contract needed:**
- `PhysicsManager(gravity_x, gravity_y, gravity_z)`,
- `create_body(entity_id, body_type, position, rotation)`,
- `attach_box/sphere/capsule_collider(...)`, `step_simulation(dt)`,
- `sync_to_ecs(ecs)`, `raycast(...)`.
- `CharacterMotor(entity_id, physics, ecs, config, initial_position)`.

**Important regressions:**
- Physics step must run at fixed 60 Hz in `on_fixed_update`, never in
  `on_update`.

**Future test requirements:**
- Physics step + ECS sync, raycast queries, character motor grounding/slopes.

**Do not preserve:**
- `PhysicsGrabber` coupling to `InteractivePropManager` (opt-in, module-level).

---

### Rendering Primitives (`engine.gfx`)

**Purpose:** ModernGL 4.5 deferred pipeline: G-Buffer, CSM shadows, SSRT
(GI/AO/reflections/refraction), post-processing, MDI, render graph.

**Behavioral guarantees:**
- Reversed-Z depth (`GL_GREATER`, near=1.0, far=0.0).
- Deferred G-Buffer MRT layout: RT0 albedo+roughness, RT1 normal+metallic+AO,
  RT2 velocity, RT3 UV+layer+displacement, RT4 surface ID, depth32F.
- CSM: rotation-invariant bounding-sphere cascade fitting, texel snapping,
  bounded depth slab, receiver-plane depth bias (Isidoro 2006), PCF/PCSS
  tiers limited to near cascades.
- SSRT: shared diffuse trace (`ssrt_diffuse_trace.comp`) consumed by SSRT-GI
  (radiance) and SSRT-AO (visibility); SSRT-Reflections is independent specular
  trace.
- SSRT-GI temporal denoiser accumulates across frames; history invalidated on
  resize and toggle change.
- SSRT-AO has no dedicated spatial denoiser; uses shared diffuse temporal
  stabilization.
- Refraction affects only transmissive surfaces; invalid samples fall back
  safely (no NaN/Inf screen stretch).
- Thick-object refraction remains an approximation (screen-space limitation).

**Public contract needed:**
- `RenderContext`, `RenderPipeline`, `RenderConfig`, `GraphicsQuality`.
- `RenderServices` (the only surface render features may touch).
- `RenderFeature`, `RenderFeatureRegistry`, `RenderGraph`.

**Important regressions:**
- SSRT-AO resolution scale must be told full render size or radius clamp
  silently shrinks.
- SSRT-GI history must be invalidated on resize/toggle.
- Disabling a pass must return to baseline (no forced unrelated transport
  output).

**Future test requirements:**
- Preset scaling, reversed-Z, full frame render, resize reallocation.
- SSRT-GI/AO/reflections/refraction lifecycle, NaN/Inf safety, toggle
  independence.
- CSM cascade splits, texel snapping, bias bounds.

**Do not preserve:**
- Stage-number-based organization (`stage11`, `stage12`, etc.).
- `GIMode` enum (legacy, superseded by `ssrt_gi_enabled` toggle).

---

### Asset / VFS (`engine.assets`)

**Purpose:** Offline asset cooker (`.pm_mesh`, `.pm_tex`), VFS (`.pak` archives,
memory-mapped), ResourceCache deduplication.

**Behavioral guarantees:**
- `.pm_mesh`: 32-byte vertex stride, 64-byte header, precomputed bounding
  volumes.
- `.pm_tex`: pre-baked mipmap chain, direct level-by-level GPU upload.
- `.pak`: PMPK magic, FNV-1a hash table, Zstandard optional compression.
- `decode_material_folder()` falls back to raw PNG decoding when `.pm_tex`
  files are absent; generates identity buffers (white diffuse, flat normal,
  zero displacement, default ARM) when textures missing.

**Public contract needed:**
- `VFS.mount_pak()`, `VFS.mount_dir()`, `VFS.read(vpath)`.
- `ResourceCache.load_mesh(vpath)`, `load_texture(vpath)`, `load_gpu_texture()`.
- `PakWriter`, `PakReader`.

**Important regressions:**
- Identity fallback buffers must remain available so rendering works without
  any asset files.

**Future test requirements:**
- `.pm_mesh`/`.pm_tex` round-trip, `.pak` mount/read, ResourceCache
  deduplication.

**Do not preserve:**
- Cooker CLI as engine runtime concern (it is a tool).

---

### Audio Primitives (`engine.audio`)

**Purpose:** 3D spatial audio, hierarchical buses, procedural synthesizer,
voice pool.

**Behavioral guarantees:**
- Headless/silent mode when audio hardware unavailable (no crash).
- Spatial pan/attenuation relative to listener (camera).
- Bus hierarchy: effective volume = product of parent volumes.

**Public contract needed:**
- `AudioEngine`, `AudioMixer`, `AudioBus`, `SoundCue`, `VoicePool`,
- `AudioListener`, `calculate_spatial_pan_and_attenuation(...)`.

**Important regressions:**
- `SDL_AUDIODRIVER=dummy` in test environments.

**Future test requirements:**
- Bus effective volume, 3D pan/attenuation, procedural synthesizer.

**Do not preserve:**
- None significant.

---

### UI Primitives (`engine.ui`)

**Purpose:** Native ModernGL 2D UI: screens, panels, labels, buttons, sliders,
responsive canvas scaling (1280×720 reference).

**Behavioral guarantees:**
- All UI authored in 1280×720 reference canvas; scaled/letterboxed to any
  resolution with 100% pixel-accurate hit-testing.
- Modal screens swallow input; non-modal do not.

**Public contract needed:**
- `UIManager`, `UIScreen`, `UIPanel`, `UILabel`, `UIButton`, `UISlider`,
- `UISegmentGroup`, `UIImage`, `UIStyle`, `UITheme`.

**Important regressions:**
- Hit-testing must remain pixel-accurate across resolutions.

**Future test requirements:**
- Widget hierarchy, button click, slider value, canvas scaling.

**Do not preserve:**
- None significant.

---

### Window / Platform (`engine.window`)

**Purpose:** Pygame window/display management, VSync, fullscreen modes,
monitor queries, resize events.

**Behavioral guarantees:**
- `WindowMode.WINDOWED / BORDERLESS / EXCLUSIVE`.
- `VSyncMode.OFF / ON / ADAPTIVE`.
- `WindowResizeEvent` published on resolution change.

**Public contract needed:**
- `Window(config)`, `set_vsync()`, `set_resolution(w, h)`,
- `get_supported_resolutions()`.

**Important regressions:**
- Headless window creation must not require a display.

**Future test requirements:**
- Window init headless, resolution change, VSync toggle, resizable flag.

**Do not preserve:**
- None significant.

---

### Configuration (`engine.config`)

**Purpose:** CVar registry with TOML persistence, INI export/import.

**Behavioral guarantees:**
- CVar typing, clamping, callbacks, min/max bounds.
- INI sections derived from key prefixes (presentation only); flat dict is
  source of truth.
- Reading is permissive: unknown keys ignored.

**Public contract needed:**
- `CVarRegistry`, `CVar`, `save_to_file()`, `load_from_file()`,
- `write_ini()`, `read_ini()`, `section_for_key()`.

**Important regressions:**
- `settings_export_path` opt-in: debug menu shows "Save Settings" only when set.

**Future test requirements:**
- CVar typing/clamping/callbacks, TOML persistence, INI round-trip.

**Do not preserve:**
- None significant.

---

### Logging (`engine.logging`)

**Purpose:** Category-based structured logger with sinks, ring buffer, release
mode stripping.

**Behavioral guarantees:**
- Release mode: TRACE/DEBUG/INFO are early-out no-ops; WARN/ERROR/FATAL pass
  through.
- Ring buffer of last 1000 entries.
- `gc.collect()` teardown after every test to release WGL/GL handles.

**Public contract needed:**
- `Logger`, `LogChannel`, `LogLevel`, `LogSink`, `LogEntry`.

**Important regressions:**
- GPU handle exhaustion without explicit `gc.collect()` between tests.

**Future test requirements:**
- Log levels, channel filtering, release mode stripping.

**Do not preserve:**
- None significant.

---

### Project Root / Resource Contract

**Purpose:** Authoritative per-project root for resolving project-owned
resources independent of caller CWD.

**Behavioral guarantees:**
- `ProjectConfig.project_root` set from `Path(__file__).resolve().parent`.
- `ProjectApp.resolve_project_path(relative_path)` resolves against
  `_project_root` only; no CWD, repo root, or fallback search.
- Raises `RuntimeError` if no project root declared.

**Public contract needed:**
- `app.project_root` property, `app.resolve_project_path(relative_path)`.

**Important regressions:**
- `load_materials("assets/materials")` is CWD-relative and must be replaced
  with `resolve_project_path("assets/materials")`.

**Future test requirements:**
- Project resource resolves from active project root from any CWD.
- Missing project resource fails clearly, no CWD/repo fallback.
- Cross-project isolation (Project A cannot resolve Project B's resource).

**Do not preserve:**
- CWD-relative asset paths in examples.

---

### Debug / Profiling Primitives (`engine.debug`)

**Purpose:** Sacred F1/F2/F3 debug subsystem: SystemMonitor, EngineTweaks,
GameTweaks, DebugDraw, DebugMenu, DebugToast.

**Behavioral guarantees:**
- F1: System Monitor/Profiler; F2: Graphics Inspector & G-Buffer Visualizer;
  F3: Game Tweaks Inspector.
- Game code must never capture F1/F2/F3.
- Stripped only in release builds (`--release`).

**Public contract needed:**
- `SystemMonitor`, `ProfileScope`, `EngineTweaks`, `GameTweaks`,
- `DebugDraw`, `DebugMenu`, `DebugToast`.

**Important regressions:**
- `EngineTweaks.to_dict()/from_dict()` round-trip must preserve SSRT toggles.

**Future test requirements:**
- SystemMonitor frame metrics, EngineTweaks slots/serialization, F1/F2/F3
  hotkey ownership.

**Do not preserve:**
- `debug_menu.py` 114KB monolith as a single file (implementation detail).

---

### Native Bindings (`native/pymordial_rapier`)

**Purpose:** Rust Rapier3D physics binding consumed by `PhysicsManager`.

**Behavioral guarantees:**
- GIL released during simulation stepping.
- `PyRapierWorld(gravity_x, gravity_y, gravity_z)`.

**Public contract needed:**
- `create_rigid_body(...)`, `set_transform(...)`, `apply_impulse(...)`,
- `step_simulation(dt)`, `sync_transforms_direct` (optional).

**Important regressions:**
- Physics and ECS must stay in sync via `sync_to_ecs`.

**Future test requirements:**
- Physics step + ECS sync, raycast.

**Do not preserve:**
- None significant.

---

## 2. Future Modules Summary

### Module: Atmosphere

**Purpose:** Physically based sky, atmospheric scattering (Hillaire 2020),
24-hour solar/lunar cycle, procedural cloud deck, sun/moon vectors.

**Behavior worth preserving:**
- Continuous sun arc (no azimuth discontinuity at solar noon).
- Preset application (EARTH_DAY, EARTH_SUNSET, EARTH_NIGHT, ALIEN_*, SPACE).
- Time-of-day advancement when `day_speed > 0`.
- `EnvironmentProvider` contract: `compute_sun_vector()`, `compute_lighting()`,
- `render_sky()`, `render_clouds()`, `enabled` flag.

**Engine capabilities needed:**
- `RenderServices` surface, `EnvironmentProvider` protocol,
- `RenderPipeline.register_feature()`.

**Possible module interactions:**
- Atmosphere → Engine lighting (sun vector shared with CSM/fog/particles).
- Atmosphere → Water (shared sky reflection).

**Configuration concepts worth preserving:**
- `time_of_day`, `day_speed`, `latitude_deg`, `azimuth_deg`,
- `rayleigh_beta`, `mie_beta`, `turbidity`, `planet_radius`,
- `cloud_enabled`, `cloud_coverage`, `cloud_altitude`.

**Validation requirements:**
- Manifest validation, EnvironmentProvider protocol conformance,
- sun continuity over full 24h cycle, preset application.

**Known limitations/edge cases:**
- Azimuth-only formulation degenerates at culmination (use hour-angle
  derivation).

**Legacy implementation details to discard:**
- `engine/gfx/atmosphere.py` deprecated re-export shim.

---

### Module: Camera Behaviors

**Purpose:** Reusable camera controllers (free-fly, follow, orbit) built on
`VirtualCamera` primitives.

**Behavior worth preserving:**
- Free-fly: WASD/QE movement, mouse look, speed boost, home reset.
- Follow: third-person collision-aware orbit, zoom, pitch/yaw limits.
- Orbit: turntable around pivot, zoom, spherical coordinates.
- Camera inversion convention: callers pass `-rel_x, -rel_y`.

**Engine capabilities needed:**
- `VirtualCamera`, `CameraManager`, `InputManager`.

**Possible module interactions:**
- Camera → Character (follow target).
- Camera → Input (mouse look consumption).

**Configuration concepts worth preserving:**
- `move_speed`, `boost_multiplier`, `look_sensitivity`,
- `distance`, `target_offset_y`, `min/max_pitch_deg`.

**Validation requirements:**
- Camera matrices, free-fly movement, orbit angles, manager blending.

**Legacy implementation details to discard:**
- `CharacterCamera` alias shim.

---

### Module: Character / Player

**Purpose:** Kinematic character controller: capsule motor, ground clamping,
curb stepping, slope sliding, jumping, air control.

**Behavior worth preserving:**
- Ground clamping, curb autostepping (≤0.3m), slope sliding (≤45°).
- Variable jump cut, air control, jump buffering, coyote time.
- Fall reset below `fall_reset_y`.

**Engine capabilities needed:**
- `PhysicsManager`, `ECS`, `InputManager`, `CameraManager`.

**Possible module interactions:**
- Character → Camera (follow target).
- Character → Interaction (grab/throw).
- Character → Input (movement consumption).

**Configuration concepts worth preserving:**
- `walk_speed`, `run_speed`, `jump_force`, `capsule_half_height`,
- `capsule_radius`, `step_height`, `snap_to_ground`.

**Validation requirements:**
- Character grounding on slopes, fall reset, slope sliding.

**Legacy implementation details to discard:**
- Tight coupling to `InteractivePropManager` (opt-in).

---

### Module: Water

**Purpose:** Per-entity water surfaces with Gerstner waves, optical properties,
refraction, foam.

**Behavior worth preserving:**
- `WaterProperties` per entity: wave_amplitude, color_shallow/deep, clarity,
- foam_enabled, refraction_strength.
- Water grid generation, vertex/index structure.

**Engine capabilities needed:**
- `ECS`, `RenderPipeline`, `WaterPass`.

**Possible module interactions:**
- Water → Atmosphere (sky reflection).
- Water → SSRT refraction/transmission.

**Configuration concepts worth preserving:**
- `wave_amplitude`, `wave_speed`, `color_shallow`, `color_deep`, `clarity`,
- `foam_enabled`.

**Validation requirements:**
- Water grid generation, Gerstner displacement math, rendering execution.

**Legacy implementation details to discard:**
- None significant (already modular-ish).

---

### Module: Vehicles

**Purpose:** Raycast vehicle physics: suspension, anti-roll bars, tire slip.

**Behavior worth preserving:**
- Chassis mass, engine torque, drive type (FWD/RWD/AWD), tire grip.
- Suspension equilibrium, wheel raycasts.

**Engine capabilities needed:**
- `PhysicsManager`, `ECS`, `Rapier3D` vehicle API.

**Possible module interactions:**
- Vehicle → Camera (chase cam).
- Vehicle → Input (throttle/steer consumption).

**Configuration concepts worth preserving:**
- `chassis_mass`, `engine_torque`, `drive_type`, `tire_grip`, `wheels`.

**Validation requirements:**
- Vehicle config parametrization, suspension equilibrium.

**Legacy implementation details to discard:**
- None significant.

---

### Module: Interaction / Grabbing / Interactive Props

**Purpose:** Opt-in physics grabber, destructible props, debris, shoving.

**Behavior worth preserving:**
- Physics grabber: pick-and-carry, distance damping, velocity impulse release.
- Props: health, shattering into debris, impact damage thresholds.
- Decoupled from character locomotion (zero overhead when unused).

**Engine capabilities needed:**
- `PhysicsManager`, `ECS`, `AudioEngine` (optional).

**Possible module interactions:**
- Interaction → Character (grab target).
- Interaction → Audio (impact sounds).

**Configuration concepts worth preserving:**
- `max_reach`, `hold_distance`, `spring_stiffness`, `throw_force`.

**Validation requirements:**
- Grab/release, throw velocity, prop shattering.

**Legacy implementation details to discard:**
- Tight coupling to character motor.

---

### Module: Navigation / Waypoint Behavior

**Purpose:** A* pathfinding, lane connectivity, POI registry.

**Behavior worth preserving:**
- Directed spatial graph, nearest-neighbor lookup, A* routing.
- POI tags and types (safehouse, respray, bank, warehouse, dropoff).

**Engine capabilities needed:**
- None (pure CPU math).

**Possible module interactions:**
- Navigation → Character (path following).

**Configuration concepts worth preserving:**
- `speed_limit`, `lane_width`, `trigger_radius`, `heading_deg`.

**Validation requirements:**
- A* routing, POI lookup, graph connectivity.

**Legacy implementation details to discard:**
- None significant.

---

### Module: Particles

**Purpose:** GPU compute particle system: dust, embers, fireflies, smoke.

**Behavior worth preserving:**
- Modes: DUST_MOTES, EMBERS, FIREFLIES, OFF.
- Instanced quad rendering, reversed-Z soft depth feathering.
- Entity-attached emitters (follow entity, auto-remove on destroy).

**Engine capabilities needed:**
- `ECS`, `RenderPipeline`, `ParticleSystemPass`.

**Possible module interactions:**
- Particles → Character (footstep dust).
- Particles → Interaction (impact sparks).

**Configuration concepts worth preserving:**
- `count`, `offset`, `half_extents`, `size_multiplier`, `turbulence_strength`,
- `speed_scale`, `color`.

**Validation requirements:**
- SSBO allocation, mode switching, instanced rendering.

**Legacy implementation details to discard:**
- Camera-centered particle field (replaced by entity-attached).

---

### Module: World / Mapping Higher-Level Behavior

**Purpose:** Declarative map loading, sector streaming, triggers, scripts,
prefabs.

**Behavior worth preserving:**
- Sector lifecycle: LOADED → ACTIVE → INACTIVE.
- Trigger zones: overlap detection, signal dispatch (one-shot/repeat).
- Scripts: MovingPlatformScript, SlidingGateScript.
- Prefab registration and overrides.
- Transform math: combine_transforms, quaternion math.

**Engine capabilities needed:**
- `ECS`, `PhysicsManager`, `MapManager`.

**Possible module interactions:**
- World → Character (platform movement).
- World → Interaction (trigger signals).

**Configuration concepts worth preserving:**
- `sector_name`, `streaming_mode`, `trigger_shape`, `on_enter/on_exit`.

**Validation requirements:**
- Sector lifecycle transitions, trigger overlap/signal, prefab spawning.

**Legacy implementation details to discard:**
- None significant.

---

## 3. Graphics / SSRT Knowledge Preserved

### SSRT-GI
- Shares the SSRT diffuse trace (`ssrt_diffuse_trace.comp`) with SSRT-AO.
- Renders at half resolution by default (`ssrt_gi_resolution_scale = 0.5`).
- Temporal denoiser accumulates across frames; history invalidated on resize
  and toggle change.
- Reprojection uses G-buffer velocity; guards: depth validation, neighbourhood
  clamp, motion confidence.
- Must not run when `ssrt_gi_enabled=False`.

### SSRT-AO
- Consumes shared diffuse visibility (not radiance).
- No dedicated spatial denoiser; relies on shared diffuse temporal
  stabilization.
- Resolution scale must be told full render size or radius clamp silently
  shrinks the effect.
- Must not run when `ssrt_ao_enabled=False`.

### SSRT Reflections
- Independent specular trace (never shares rays with diffuse).
- Material roughness from G-buffer is authoritative; debug override is opt-in.
- Must not run when `ssrt_reflections_enabled=False`.

### SSRT Transmission / Refraction
- Affects only transmissive surfaces (`is_transmissive=True`).
- Invalid samples fall back safely (no NaN/Inf screen stretch).
- Per-pixel transmissive classification is authoritative (not a global flag).
- Opaque and particle content untouched.
- Thick-object refraction remains an approximation.

### Temporal Stabilization
- Shared diffuse temporal stabilization (`ssrt_diffuse_temporal.frag`):
  depth validation, neighbourhood clamp, motion confidence.
- ~72% reduction in per-pixel temporal noise vs raw visibility.
- Owned by shared diffuse transport, not by SSRT-AO or SSRT-GI individually.

### Render Lifecycle
- Four phases: fixed step (0..N×), variable update, render, UI.
- Interpolation alpha passed to render for sub-frame smoothing.
- Resize reallocates all intermediate targets (not just viewport).

### Resize
- `RenderContext.resize()` is the single entry point; forwards to
  `RenderPipeline.resize()`.
- Resizing only the viewport leaves passes at old dimensions (AO appears
  scaled to ~half height).

### Feature Enable/Disable
- Disabling a pass returns to baseline (no forced unrelated transport output).
- `EngineTweaks.to_dict()/from_dict()` round-trip preserves SSRT toggles.

### Resource Publication
- `RenderServices` exposes only the documented renderer surface.
- Texture units 0–4, 6–8, 10–13 reserved by core; units 5, 9, 15–23 available
  to features.

### NaN/Inf Safety
- All SSRT passes must produce finite output for all combinations.
- Refraction composite never reads and writes the same texture.

### Energy Stability
- BRDF energy compensation never removes energy (scale ≥ 1.0).
- Tonemap: AgX monotonic, black→black, desaturates highlights toward white;
  ACES rolls off highlights instead of clipping.

### Screen-Edge Behavior
- SSRT edge fading handles screen borders gracefully.
- Refraction does not stretch invalid samples across screen.

### History Invalidation
- SSRT-GI history invalidated on resize and toggle change.
- TAA ping-pong: reported output must be the buffer written this frame.

### Debug/Validation Behavior
- `debug_gbuffer` views 14–16: cascade index, per-cascade coverage, cascade
  bounds with `fwidth`-scaled lines.
- Golden frame capture runs in a subprocess (driver context pollution).

---

## 4. Test Knowledge Preserved

### Must Have New Coverage
- Config validation (bad resolution/tick/preset/gravity/title).
- Headless app construction and N-frame run.
- Debug subsystem absence when disabled.
- Resize reallocation of all intermediate targets.
- Module manifest validation, cycle detection, attach rollback.
- Module lifecycle from top-level namespace.
- Project resource resolution from any CWD; no CWD/repo fallback.
- Cross-project isolation.
- SSRT-GI/AO/reflections/refraction lifecycle and NaN/Inf safety.
- CSM cascade splits, texel snapping, bias bounds.
- Camera matrices, free-fly movement, orbit angles.
- Character motor grounding, fall reset, slope sliding.
- Physics step + ECS sync, raycast.
- ECS memory layout, static/dynamic slicing.
- Time domains, dilation, pause/resume.
- Input action edge detection, context stack priority.
- Audio bus effective volume, 3D pan/attenuation.
- UI widget hierarchy, button click, canvas scaling.
- Asset cooker round-trip, VFS mount/read, ResourceCache dedup.
- Logging levels, channel filtering, release mode stripping.

### Should Have New Coverage
- Window resize propagation to all passes.
- SSRT-GI temporal history invalidation.
- PCSS penumbra width vs blocker search radius.
- Tonemap curve monotonicity (AgX/ACES).

### Module-Specific Future Coverage
- Atmosphere: manifest, EnvironmentProvider, sun continuity, presets.
- Camera: free-fly/follow/orbit behaviors.
- Character: grounding, fall reset, slope sliding.
- Water: grid generation, Gerstner math, rendering.
- Vehicle: config parametrization, suspension equilibrium.
- Interaction: grab/release, throw, prop shattering.
- Navigation: A* routing, POI lookup.
- Particles: SSBO allocation, mode switching, instanced rendering.
- World: sector lifecycle, trigger signals, prefab spawning.

### Game/Project Future Coverage
- Project launch from any CWD.
- Project config validation.
- Module registry loading in project.
- Headless smoke run.

### Obsolete — Do Not Rebuild
- Stage-number-based test organization (`test_ssrt_stage12_*.py`).
- `test_horizon2_*` as a group (Horizon 2 was a transitional effort).
- `test_example_controls.py` as-is (example-specific, will be replaced).
- `test_playground_project.py` / `test_horizon2_reference_project.py` as-is
  (project-specific, will be replaced by new project tests).

### Implementation-Specific — Do Not Rebuild
- `VERTEX_DTYPE.itemsize == 32` assertion (implementation detail, though the
  32-byte stride contract is worth preserving).
- `RAW_XBOX_BUTTON_MAP` hardcoding.
- `CharacterCamera` alias.

---

## 5. Example Lessons Preserved

| Example | Lesson | Engine APIs | Modules | Assets |
|---------|--------|-------------|---------|--------|
| 01 shapes_flycam | Built-in ECS shapes, materials, free flight | `ecs.create_entity`, `CameraManager`, `FreeFlyCamera` | FlyCameraControls | None (procedural) |
| 02 physics_player | Rigid bodies, character motor, fire particles | `PhysicsManager`, `CharacterMotor`, `ecs.create_entity` | CapsulePlayerControls | None |
| 03 water_lighting_lab | Connected rooms, GI, colored bounce, practical lights | `pipeline.load_materials`, `WaterProperties`, `add_point_light` | FlyCameraControls | `assets/materials` (CWD-relative — must become project-relative) |
| 04 data_driven_platformer | JSON level loading, capsule player, fall reset | `ecs.create_entity`, `add_point_light`, JSON parse | CapsulePlayerControls | `platformer_level.json` (source-relative) |
| 05 menu_system | Menu/pause flow, UI screens, modal/non-modal | `UIManager`, `UIScreen`, `UIButton`, `GameStateManager` | MenuLevel, FlyCameraControls | None |
| 06 graphics_benchmark | FPS sampling, GI/SSR toggles, entity grid | `pipeline.config`, `ecs.create_entity`, `add_point_light` | BenchmarkOverlay, FlyCameraControls | None |
| 07 the_last_aqueduct | High-detail demo, JSON level, per-surface water | `ecs.create_entity`, `WaterProperties`, `quat_from_euler` | CapsulePlayerControls | `quick_fort.json` (source-relative) |
| 08 gi_validation_lab | Deterministic GI comparison, camera presets, GI modes | `pipeline.config`, `GraphicsQuality` | FlyCameraControls | None |
| 09 ssrt_validation_lab | SSRTGI/AO/SSR inspection, camera presets | `pipeline.config` | FlyCameraControls | None |
| 10 ssrt_feature_test_lab | SSRT feature inspection (bent normal, refraction, etc.) | `pipeline.config` | FlyCameraControls | None |

**Future examples should be smaller and intentional.** Do not preserve the
numbered structure by default. Beginner examples should use procedural content
only (no external assets). Validation apps should own their assets
project-relative.

---

## 6. Project Workflow Knowledge Preserved

### Future Project Requirements
- **name**: `ProjectConfig.title`.
- **entry point**: `main.py` with `main()` and `if __name__ == "__main__"`.
- **configuration**: `config.py` with `get_project_config()` returning
  `ProjectConfig`.
- **project-relative path resolution**: `Path(__file__).resolve().parent` for
  `project_root`; `resolve_project_path()` for resources.
- **optional module list**: `ModuleRegistry` + `app.load_modules(registry)`.
- **world/scene**: `app.set_world_builder(builder)`.
- **project-local scripts/modules**: `projects/<name>/modules/`,
  `projects/<name>/world/`.
- **user settings**: `settings_export_path` opt-in for INI save.

### Possible Future Features
- `asset_root` (not consistently project-relative in legacy).
- `scene_root` (no explicit concept in legacy).
- `script_paths` (exists on `ProjectConfig`, unused).
- Project version field (not on `ProjectConfig`).
- Manifest file format (legacy uses Python dataclasses, not separate files).

### Legacy Convention — Do Not Preserve
- try/except `ImportError` dual-path imports in project `main.py`.
- `sys.path.insert(0, repo_root)` in project entry points.
- Running projects from repo root with CWD assumptions.
- `projects/playground copy/` (stale duplicate).
- `projects/test_project/` (broken imports: `world.builder`,
  `engine.modules.player` unresolved).

---

## 7. Module Interactions Identified

| Relationship | Architectural Form |
|--------------|-------------------|
| Character → Camera | Module → Module public API (follow target) |
| Character → Interaction | Module → Module public API (grab target) |
| Vehicle → Camera | Module → Module public API (chase cam) |
| Atmosphere → Water | Module → Module public API (sky reflection) |
| Atmosphere → Engine lighting | Module → Engine public API (sun vector) |
| Water → SSRT refraction | Module → Engine public API (transmissive surfaces) |
| Particles → Character | Module → Module public API (footstep dust) |
| Interaction → Audio | Module → Engine public API (impact sounds) |
| Navigation → Character | Module → Module public API (path following) |

**Likely forms:** Module → Engine public API (most common), Module → Module
public API (character/camera, character/interaction), declared module
dependency (for ordering), event/message (input consumption, trigger signals).

**No service framework or dependency injection needed** — explicit imports and
`ModuleRegistry` dependency declarations are sufficient.

---

## 8. New Module Standard Summary

A Module is a standalone project-like package owning:

- code, configuration, module-specific assets, module-specific shaders,
- data, optional native implementation, tests, documentation, public API,
- manifest, dependency declarations.

**Portability requirement:** Copying `modules/foo/` from one compatible
PyMordial installation to another transfers all Module-owned content; no
manual copying of Module-owned files elsewhere.

**Legitimate external dependencies:** public Engine APIs, explicitly declared
Modules, explicitly documented third-party/native dependencies.

**Module interactions:** through documented public APIs and declared
dependencies (no service container, no DI, no dynamic discovery).

**Project agnosticism:** Projects must not care whether a Module is Python,
Python+C++, Python+Rust, or GPU-backed. The Python-facing Module API is
canonical.

**Definition of Done for production modules:**
- `README.md` (required): purpose, usage, dependencies, configuration,
  assets/resources, limitations.
- Public API documentation (required for substantial public APIs).
- Architecture documentation (required for complex modules).
- Native backend documentation (required when native code exists).
- Module dependencies: explicit.
- Resource ownership: explicit.
- Known limitations: explicit.

---

## 9. Legacy Material Safe to Retire

After harvest complete, the following can be deleted (not yet):

**Tests:**
- `test_horizon2_*` group (Horizon 2 transitional effort).
- `test_example_controls.py` (example-specific).
- `test_playground_project.py`, `test_horizon2_reference_project.py`
  (project-specific).
- Stage-numbered SSRT tests (`test_ssrt_stage12_*.py`) — behaviors preserved
  above, but organization obsolete.

**Examples:**
- All 10 numbered examples — will be replaced by a smaller, intentional set.
- `examples/_common.py` — shared helper, will be inlined or packaged.

**Projects:**
- `projects/playground copy/` — stale duplicate.
- `projects/test_project/` — broken imports.
- `projects/mapp.py` — level-data generator, unclear purpose.
- `projects/quota_check.py` — unrelated (OpenRouter API tool, contains
  hardcoded key — security concern).

**Old feature modules:**
- `engine/modules/atmosphere/` — will be rebuilt as top-level `modules/`
  (harvest complete, safe to delete after replacement).

**Validation scripts:**
- `scripts/run_validation.py`, `scripts/capture_gi_validation.py`,
- `scripts/benchmark_graphics.py`, `scripts/run_pom_plane.py`,
- `scripts/stage*_*.py` — stage-specific, will be replaced.

**Golden/baseline data:**
- `tests/baseline/*.npy` — tied to legacy golden capture, will be replaced.

**Documentation:**
- Legacy roadmap docs that describe implemented (not planned) features.

---

## 10. Material Requiring Replacement First

Before deleting legacy material, these replacements must exist:

1. New Core test suite (behavioral guarantees above).
2. First rebuilt production Module (Atmosphere recommended as low-risk
   proving case).
3. New Project architecture (project root contract already established in B3).
4. Fresh examples/validation apps (smaller, intentional set).
5. New golden/baseline data for visual regression.

---

## 11. Rough Rebuild Order

1. Freeze new Core/Module standards (B1–B4 complete).
2. Establish minimal new Core tests (behavioral guarantees above).
3. Rebuild first real Module (Atmosphere — low-risk proving case).
4. Add Module tests/docs (Definition of Done).
5. Continue leaning Core (extract optional subsystems).
6. Rebuild additional Modules (Camera, Character, Water, etc.).
7. Design new Project architecture (project root contract established).
8. Create fresh examples/validation apps (smaller, intentional).

Atmosphere remains the sensible first rebuilt production Module: it is already
structured as a `RENDER_FEATURE` module with a `MODULE_MANIFEST`, toggled via
`ProjectConfig.atmosphere_enabled`, and bounded by the `EnvironmentProvider`
protocol.

---

## 12. Document Created

`docs/restructuring/legacy_knowledge_harvest.md` — this file. It is the only
repository modification made by C0.

---

## 13. Git Status

Initial: clean. Final: only `docs/restructuring/legacy_knowledge_harvest.md`
added (untracked). No production code modified, no files moved/deleted, no
commit created.

---

## 14. C0 Verdict

**A. KNOWLEDGE HARVEST COMPLETE — READY FOR LEGACY RETIREMENT**

All behavioral knowledge has been harvested into durable statements covering
Lean Core requirements, Future Module requirements, Graphics/SSRT regression
knowledge, test knowledge, example lessons, project workflow, module
interactions, the new Module standard, documentation requirements, retirement
classifications, and rough rebuild priorities. No critical knowledge remains
unresolved. The legacy repository material can now be retired in Phase C1
after the replacements listed in Section 10 exist.
