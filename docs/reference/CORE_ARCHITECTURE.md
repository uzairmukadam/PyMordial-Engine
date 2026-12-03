# PyMordial Core Architecture Reference

> **Audience**: developers modifying engine internals, and AI agents that need an accurate mental model before editing `engine/`.
> **Companion docs**: [ENGINE_FEATURES.md](./ENGINE_FEATURES.md) (what each subsystem does) · [LLM_INSTRUCTIONS.md](./LLM_INSTRUCTIONS.md) (hard rules) · [../guides/DEVELOPER_GUIDE.md](../guides/DEVELOPER_GUIDE.md) (using the engine)

This document describes **PyMordial Core**: the lean, self-sufficient, high-performance engine foundation that works independently with zero production Modules and zero Game Projects.

---

## 1. What PyMordial Core Is

PyMordial Core is the permanent engine foundation. It is a **complete primitive toolkit and runtime** capable of booting, creating and running an application, creating/managing a world, creating/managing entities, updating simulation, receiving input, creating cameras, rendering geometry, using materials, creating lighting, rendering a basic environment/background, running physics, querying physics/spatial state, loading resources, resolving resource paths, playing audio, running UI, debugging/profiling, and shutting down cleanly — all using only public Core APIs.

**Core self-sufficiency requirement**: If every optional Module were deleted, a developer must still be able to build a game using Engine Core, although with more manual code. The answer after Stage C is **YES**.

---

## 2. Core / Module / Project Distinction

| Layer | Responsibility | Depends On | May Be Imported By |
|---|---|---|---|
| **Core** | Fundamental primitives required to construct/run a game | None (self-sufficient) | Modules, Projects |
| **Modules** | Optional reusable systems built from Core primitives | Core | Projects |
| **Projects** | Game-specific content, behavior, configuration | Core, Modules | None |

**Allowed dependency direction:**

```
Project -> Core
Project -> Module
Module  -> Core
```

**Forbidden:**

```
Core   -> Module
Core   -> Project
Module -> Project
```

Modules may make Core operations substantially easier, but a Module must **never** be required merely because Core is incapable of performing a fundamental engine operation.

---

## 3. Core Subsystem Map

| Subsystem | Responsibility | Public API | Performance-Sensitive Paths |
|---|---|---|---|
| `engine.core.ecs` | Contiguous flat memory tables (transforms, physics state, materials), entity lifecycle | `EntityManager`, `TransformProxy`, `ENTITY_SHAPES` | SSBO uploads, static/dynamic partition, snapshot/restore |
| `engine.core.entity_pool` | Free-list entity ID allocator | `EntityPool` | Allocation/deallocation |
| `engine.core.loop` | Deterministic fixed-timestep accumulator loop | `EngineLoop` | Fixed sub-tick, interpolation alpha |
| `engine.core.state` | Stack-based game state machine | `GameState`, `GameStateManager` | State transitions |
| `engine.core.math_utils` | Vectorized math (mat4, quaternion, look-at, perspective) | Module-level functions | Matrix composition, batch NLERP |
| `engine.core.materials` | PBR material registry, flag encoding, displacement modes | `MaterialRegistry`, `MaterialDef`, `DisplacementMode`, `encode_mat_flags`, `decode_mat_flags` | Atlas sync, flag encoding |
| `engine.core.input` | Semantic input system | `InputManager` (re-exported) | Action polling |
| `engine.app.config` | Declarative project configuration | `ProjectConfig` | Validation |
| `engine.app.project_app` | Application host & lifecycle | `ProjectApp`, `ProjectModule` | Frame step, draw batch gather |
| `engine.app.module` | Module protocol base class | `ProjectModule` | Lifecycle hooks |
| `engine.app.module_manifest` | Module metadata schema | `ModuleManifest`, `build_manifest`, `validate_manifest` | Manifest validation |
| `engine.app.module_registry` | Module dependency resolver & host | `ModuleRegistry`, `ModuleHost` | Topological sort, attach/detach |
| `engine.app.module_contracts` | Module role contracts | `GameplayModule`, `RenderFeatureModule`, `ToolModule` | Interface checks |
| `engine.app.project_validator` | Project config validation | `validate_project_config`, `ValidationReport` | Config validation |
| `engine.camera.camera` | Virtual camera (view/projection matrices) | `VirtualCamera` | Matrix computation |
| `engine.camera.camera_manager` | Camera stack & blending | `CameraManager` | Camera blending |
| `engine.physics.rapier_world` | Rapier3D physics world, body/collider lifecycle, queries | `PhysicsManager` | `step_simulation`, `sync_to_ecs` |
| `engine.gfx.pipeline` | Deferred render pipeline (G-Buffer, CSM, SSRT, resolve, post) | `RenderPipeline` | `render_frame`, MDI submission |
| `engine.gfx.context` | Window + ModernGL context | `RenderContext` | Context creation, resize |
| `engine.gfx.environment` | Environment provider contract + flat fallback | `EnvironmentProvider`, `FlatEnvironment`, `create_default_environment` | Sky LUT binding |
| `engine.gfx.quality_presets` | Graphics quality presets & render config | `GraphicsQuality`, `RenderConfig`, `get_quality_preset` | Config application |
| `engine.gfx.render_graph` | Validated render graph | `RenderGraph`, `RenderPass`, `RenderGraphContext` | Topological sort |
| `engine.gfx.render_feature` | Render feature extension point | `RenderFeature`, `RenderFeatureRegistry` | Feature registration |
| `engine.gfx.render_services` | Renderer services for modules | `RenderServices` | Resource access |
| `engine.gfx.mega_buffer` | Unified vertex/index buffer | `MegaBuffer`, `MeshAllocation` | Mesh baking, VAO rebuild |
| `engine.gfx.mdi` | Multi-draw-indirect batcher | `MultiDrawIndirect` | Command submission |
| `engine.gfx.g_buffer` | Deferred G-Buffer MRT | `GBuffer` | Texture binding |
| `engine.gfx.shadow_csm` | Cascaded shadow maps | `CascadedShadowMap` | Cascade matrices, shadow atlas |
| `engine.gfx.spot_shadows` | Spot light shadow maps | `SpotLightShadowMap` | Spot matrices |
| `engine.gfx.post_process` | Post-processing & tonemapping | `PostProcessPipeline` | Final resolve |
| `engine.gfx.exposure_pass` | GPU auto-exposure | `ExposurePass` | Histogram |
| `engine.gfx.volumetrics` | Generic volumetric medium tuning | `VolumetricSettings` | Fog parameters |
| `engine.gfx.passes.clustered_lights` | Clustered local lighting | `ClusteredLightingPass`, `PointLight`, `SpotLight` | Light clustering |
| `engine.gfx.passes.ssrt_*` | SSRT-AO, SSRT-GI, SSRT-reflections, SSRT-transmission/refraction | Pass classes | Ray tracing, denoising |
| `engine.gfx.passes.volumetric_fog_pass` | Froxel volumetric fog | `VolumetricFogPass` | Froxel integration |
| `engine.gfx.passes.decal_pass` | Screen-space deferred decals | `DecalPass` | Decal rendering |
| `engine.gfx.passes.ssdm_pass` | Screen-space displacement mapping | `SSDMPass` | Displacement |
| `engine.gfx.passes.taa_pass` | Temporal anti-aliasing | `TAAPass` | Jitter, history |
| `engine.gfx.passes.motion_blur_pass` | Velocity-buffer motion blur | `MotionBlurPass` | Velocity buffer |
| `engine.gfx.passes.bloom_pass` | HDR bloom pyramid | `BloomPass` | Blur passes |
| `engine.gfx.passes.fxaa_pass` / `smaa_pass` | Spatial anti-aliasing | `FXAAPass`, `SMAAPass` | Post-tonemap AA |
| `engine.gfx.passes.camera_optics_pass` | Cinematic camera optics (DOF, lens flare) | `CameraOpticsPass` | Optics rendering |
| `engine.gfx.passes.solar_flare_pass` | Physically-based solar flare | `SolarFlarePass` | Flare rendering |
| `engine.gfx.texture_atlas` | 2D texture array atlas for PBR materials | `TextureArrayAtlas` | Layer upload, depth upload |
| `engine.gfx.material_registry` | Central material registry | `MaterialRegistry` | Material sync |
| `engine.gfx.culling` | Frustum culling | `FrustumCuller` | AABB culling |
| `engine.gfx.gpu_profiler` | Non-blocking per-pass GPU timing | `GpuPassProfiler` | Timestamp queries |
| `engine.gfx.frame_context` | Per-frame UBO data | `FrameContext` | UBO upload |
| `engine.input.input_manager` | Dual-device input (keyboard/mouse/gamepad) | `InputManager` | Event polling |
| `engine.input.actions` | Action/axis/vector bindings | `ActionBinding`, `AxisBinding`, `Vector2Binding` | Binding lookup |
| `engine.input.context` | Input context stack | `InputContext`, `InputContextStack` | Context push/pop |
| `engine.input.codes` | Input device codes | `Key`, `MouseButton`, `GamepadButton`, `GamepadAxis`, `DeviceType` | Code mapping |
| `engine.input.haptics` | Gamepad haptics | `HapticsManager` | Rumble |
| `engine.audio.audio_engine` | 3D audio engine with buses & procedural synthesis | `AudioEngine`, `get_audio_engine` | Voice mixing |
| `engine.audio.sound` | Sound cues & procedural synthesizer | `SoundCue`, `ProceduralSoundSynthesizer` | Sound generation |
| `engine.audio.spatial` | 3D audio listener | `AudioListener` | Listener transform |
| `engine.audio.voice_pool` | Voice pool for concurrent sounds | `VoicePool`, `ActiveVoice` | Voice allocation |
| `engine.audio.bus` | Hierarchical audio mixer | `AudioMixer` | Bus mixing |
| `engine.ui.manager` | Dear ImGui UI manager | `UIManager` | UI rendering |
| `engine.ui.elements` | UI widgets | `UIButton`, `UIImage`, `UILabel`, `UIPanel`, `UIScreen`, `UISegmentGroup`, `UISlider`, `UIStyle`, `UITheme` | Widget drawing |
| `engine.ui.renderer` | UI renderer | `UIRenderer` | ImGui draw |
| `engine.ui.shaders` | UI shaders | Shader programs | UI draw calls |
| `engine.window.window` | Window management | `Window`, `VSyncMode`, `WindowMode` | Window events, swap |
| `engine.assets.vfs` | Virtual file system + .pak container | `VFS`, `PakReader`, `PakWriter` | File lookup, mmap |
| `engine.assets.resource_cache` | Asset deduplication & GPU handle cache | `ResourceCache` | Mesh/texture caching |
| `engine.assets.mesh_format` | Cooked mesh format | `PMMesh`, `build_pm_mesh` | Mesh serialization |
| `engine.assets.mesh_registry` | Mesh registry | Mesh registry | Mesh lookup |
| `engine.assets.texture_format` | Cooked texture format | `PMTex` | Texture serialization |
| `engine.assets.cooker` | Asset cooker | Cook functions | Asset cooking |
| `engine.assets.texture_atlas` | Texture atlas decoding | `decode_material_folder` | Material decoding |
| `engine.events.event_bus` | Type-safe publish-subscribe event bus | `EventBus`, `subscribe_event`, `publish_event`, `queue_event`, `flush_events` | Event dispatch |
| `engine.events.event` | Base event types | `Event`, `WindowResizeEvent`, `PlaySoundCueEvent` | Event definitions |
| `engine.logging.logger` | Structured logging | `log_info`, `log_warn`, `log_error`, `LogChannel` | Log output |
| `engine.logging.sinks` | Log sinks | Sink classes | Log destination |
| `engine.debug.debug_draw` | Immediate-mode 3D wireframe gizmos | `DebugDraw` | Debug line rendering |
| `<|constrain|>engine.debug.engine_tweaks` | Engine graphics/G-buffer/pipeline tweaks | `EngineTweaks`, `GBufferDebugMode` | Tweak application |
| `engine.debug.game_tweaks` | Game-specific developer tweaks | `GameTweaks`, `TweakType`, `TweakItem` | Tweak registry |
| `engine.debug.monitor` | System monitor & CPU profiler | `SystemMonitor`, `ProfileScope` | Stage timing |
| `engine.debug.debug_menu` | Dear ImGui debug overlay (F1/F2/F3) | `DebugMenu` | UI rendering |
| `engine.debug.toast` | On-screen notification toasts | `DebugToast` | Toast display |
| `engine.time.time_system` | Multi-domain time system | `TimeSystem`, `FPSLimiter` | Fixed/variable dt |
| `engine.world.base` | World builder interface | `BaseWorldBuilder` | World construction |
| `engine.world.default_world` | Default world builder (ground plane) | `DefaultWorldBuilder`, `make_tiled_plane_pm_mesh` | Ground plane |
| `engine.world.mapping.map_manager` | Mapping coordinator | `MapManager` | Sector registration |
| `engine.world.mapping.sector` | Sector container & lifecycle | `SectorInstance`, `SectorState` | Staged activation |
| `engine.world.mapping.prefab_manager` | Prefab template instantiator | `PrefabManager` | Template loading |
| `engine.world.mapping.streaming_director` | Sector streaming director | `StreamingDirector` | Staged activation |
| `engine.world.mapping.trigger_system` | Trigger zone evaluator | `TriggerZone`, `TriggerZoneSystem` | Overlap tests |
| `engine.world.mapping.script_runner` | Entity script host | `EntityScript`, `ScriptRunner`, `register_script_type` | Script dispatch |
| `engine.world.mapping.schema` | Map/sector/entity schema | `MapDef`, `SectorDef`, `EntityDef`, `TriggerDef`, `CollisionDef`, `VisualDef`, `PhysicsDef`, `ScriptDef`, `TransformDef` | Schema validation |
| `engine.world.mapping.transform_math` | Transform math helpers | `combine_transforms`, `quat_multiply`, `rotate_vec3_by_quat` | Transform composition |
| `engine.tools.project` | Project CLI tool | `cmd_create`, `cmd_validate`, `cmd_run` | Project scaffolding |
| `engine.tools.packager` | Dual-target release packager | `PackagingConfig`, `BuildResult` | Project packaging |

---

## 4. Public Core APIs

### Application / Lifecycle

- `ProjectConfig` — declarative configuration (title, size, quality preset, gravity, fixed_hz, project_root, etc.)
- `ProjectApp(config)` — application host; owns window, pipeline, ECS, physics, audio, input, cameras, UI, state, modules, map manager
- `ProjectApp.step_frame(dt)` — execute one deterministic frame step (headless-friendly)
- `ProjectApp.run()` — run the real-time main loop
- `ProjectApp.stop()` / `ProjectApp.shutdown()` — orderly shutdown
- `ProjectApp.add_module(module)` / `remove_module(module)` — attach/detach a `ProjectModule`
- `ProjectApp.load_modules(registry)` — attach a validated module graph
- `ProjectApp.register_render_feature(feature)` / `unregister_render_feature(feature)` — register a render feature
- `ProjectApp.set_world_builder(builder)` / `resolve_project_path(relative)` — world & project-root resolution
- `ProjectApp.project_root` — authoritative project root directory

### ECS

- `EntityManager(max_entities)` — contiguous flat memory tables
- `ecs.create_entity(...)` — spawn an entity with shape, transform, material
- `ecs.destroy_entity(entity_id)` — despawn an entity
- `ecs.set_entity_shape(entity_id, shape)` — change built-in primitive shape
- `ecs.set_entity_material(...)` — apply material overrides
- `TransformProxy` — zero-allocation property proxy (position, rotation, scale, dimensions)
- `ENTITY_SHAPES` — built-in primitive shapes (cube, sphere, plane, capsule, cylinder, cone, ramp, stairs, pyramid, prism, pipe, arch)

### Events

- `subscribe_event(event_type, handler, priority)` / `unsubscribe_event(...)` — type-safe pub/sub
- `publish_event(event)` — synchronous dispatch
- `queue_event(event)` / `flush_events()` — deferred phase-aligned dispatch
- `Event`, `WindowResizeEvent`, `PlaySoundCueEvent` — base event types

### Time

- `TimeSystem(fixed_dt, max_delta_time)` — multi-domain time (real/game/fixed)
- `FPSLimiter(target_fps)` — frame rate limiter
- `EngineLoop` — deterministic fixed-timestep accumulator loop

### Input

- `InputManager()` — dual-device input coordinator
- `input_manager.poll_events()` — poll & dispatch SDL2 events
- `input_manager.is_action_pressed(name)` / `is_action_down(name)` / `is_action_released(name)` — action queries
- `input_manager.set_mouse_grab(grab)` — mouse grab policy
- `ActionBinding`, `AxisBinding`, `Vector2Binding` — input bindings
- `InputContext`, `InputContextStack` — prioritized input layers

### Camera

- `VirtualCamera(position, target, up, fov, near, far, aspect_ratio)` — view/projection matrices
- `camera.get_view_matrix()` / `camera.get_projection_matrix(reverse_z=True)` — cached matrices
- `camera.get_forward_vector()` / `camera.get_right_vector()` — orientation vectors
- `CameraManager()` — camera stack & blending
- `camera_manager.register_camera(name, camera, make_active)` — register a named camera
- `camera_manager.switch_to(name)` / `blend_to(name, duration)` — cut or blend
- `camera_manager.active_camera` — currently active or blended camera

### Physics

- `PhysicsManager(gravity_x, gravity_y, gravity_z)` — Rapier3D physics world
- `physics.create_body(entity_id, body_type, position, rotation)` — rigid body creation
- `physics.create_collider(...)` / `physics.attach_box_collider(...)` / `attach_sphere_collider(...)` / `attach_plane_collider(...)` — collider creation
- `physics.set_transform(entity_id, position, rotation)` — set body transform
- `physics.apply_impulse(entity_id, impulse)` / `physics.apply_torque_impulse(...)` — forces
- `physics.set_linvel(entity_id, velocity)` / `physics.get_linvel(entity_id)` — velocity
- `physics.step_simulation(dt)` — step the physics world
- `physics.sync_to_ecs(ecs)` — batch-sync transforms to ECS memory
- `physics.remove_body(entity_id)` — body removal

### Rendering

- `RenderContext(width, height, title, hidden, config)` — window + GL 4.5 context
- `RenderPipeline(render_ctx, config)` — deferred render pipeline
- `pipeline.render_frame(ecs, camera_pos, camera_target, time_elapsed, sun_dir, sun_lux, fovy_deg, draw_batches, debug_draw, dt)` — execute full frame
- `pipeline.resize(width, height)` — handle resolution change
- `pipeline.apply_config(config)` — apply dynamic graphics config
- `pipeline.add_point_light(...)` / `pipeline.add_spot_light(...)` — dynamic local lights
- `pipeline.clear_lights()` — clear dynamic lights
- `pipeline.add_decal(...)` — deferred decal
- `pipeline.load_cooked_mesh(name, vpath)` / `pipeline.load_cooked_texture(vpath)` — resource loading
- `pipeline.load_materials(textures_dir, resolution)` — PBR material loading
- `pipeline.register_feature(feature)` / `unregister_feature(feature)` — render feature extension
- `pipeline.environment` — environment provider (generic sky/lighting contract)
- `pipeline.gpu_profiler` — non-blocking per-pass GPU timing

### Render Feature / Extension

- `RenderFeature` — base class for module render features
- `RenderFeatureRegistry` — feature registration with graph validation
- `RenderServices` — renderer services exposed to modules (ctx, config, g_buffer, csm, hdr_fbo, etc.)

### Material

- `MaterialRegistry()` — central PBR material registry
- `MaterialDef(name, material_id, ...)` — PBR material definition
- `DisplacementMode` — NONE, POM, SSDM, Tessellation
- `encode_mat_flags(...)` / `decode_mat_flags(...)` — material flag bitfield encoding

### Lighting

- `pipeline.add_point_light(position, radius, color, intensity)` — point light
- `pipeline.add_spot_light(position, direction, radius, inner_cone, outer_cone, color, intensity, cast_shadow)` — spot light
- `ClusteredLightingPass` — clustered local point & spot lighting (SSBO 3)
- `PointLight`, `SpotLight` — light data structures

### Environment

- `EnvironmentProvider` (Protocol) — generic sky/lighting contract (enabled, config, update, compute_sun_vector, compute_lighting, render_sky, render_clouds, apply_resolve_uniforms, bind_luts, destroy)
- `FlatEnvironment(ctx, ...)` — minimal flat fallback environment (constant sky color, neutral lighting)
- `create_default_environment(ctx, config)` — resolves the default Core environment provider

### Assets / VFS

- `VFS()` — unified virtual file system (mount .pak + directories)
- `vfs.mount_pak(path)` / `vfs.mount_dir(path)` — mount sources
- `vfs.exists(vpath)` / `vfs.read(vpath)` / `vfs.open_stream(vpath)` / `vfs.list_files(prefix)` — file access
- `ResourceCache()` — deduplicated asset cache with GPU handle deduplication
- `cache.load_mesh(vpath)` / `cache.load_texture(vpath)` / `cache.load_gpu_texture(vpath, ctx)` — asset loading
- `cache.mount_pak(path)` / `cache.mount_dir(path)` — mount via cache
- `PMMesh` / `build_pm_mesh(...)` — cooked mesh format
- `PMTex` — cooked texture format

### Audio

- `get_audio_engine()` — singleton 3D audio engine
- `audio.register_cue(cue)` / `audio.get_cue(name)` — sound cue registration
- `audio.play_sound(name)` — play a named cue
- `audio.stop_all()` — stop all voices
- `SoundCue(name, sound, bus_name, is_3d, min_distance, max_distance, ...)` — sound cue definition
- `ProceduralSoundSynthesizer.create_footstep()` / `create_jump()` / `create_impact()` / ... — procedural sound generation
- `AudioListener()` — 3D audio listener
- `VoicePool(mixer, max_channels)` — concurrent voice allocation
- `AudioMixer()` — hierarchical bus mixer

### UI

- `UIManager(ctx, width, height)` — Dear ImGui UI manager
- `ui.attach_app(app)` — bind to application
- `ui.update(dt)` / `ui.render()` — update & render
- `ui.handle_event(event)` — event handling
- `UIButton`, `UIImage`, `UILabel`, `UIPanel`, `UIScreen`, `UISegmentGroup`, `UISlider`, `UIStyle`, `UITheme` — UI widgets

### Config

- `CVar(name, default_value, description, flags, min_val, max_val)` — strongly typed console variable
- `CVarRegistry()` — central CVar repository
- `get_cvar_registry()` / `get_cvar(name)` / `get_cvar_value(name, fallback)` / `set_cvar_value(name, val)` — global registry access
- `CVarFlags.ARCHIVE` / `READ_ONLY` / `CHEAT` / `RUNTIME_ONLY` — persistence flags
- `write_ini(path, data)` / `read_ini(path)` — INI serialization for debug tweaks

### Debug / Profiling

- `SystemMonitor()` — rolling frame metrics, stage timings, resource diagnostics
- `ProfileScope(name, monitor)` — reusable CPU stage timer (context manager)
- `EngineTweaks()` — engine graphics/G-buffer/pipeline tweaks
- `GameTweaks()` — game-specific developer tweaks registry
- `DebugDraw(ctx)` — immediate-mode 3D wireframe gizmo renderer
- `DebugMenu(ctx, monitor, engine_tweaks, game_tweaks, toast, input_mgr, ...)` — Dear ImGui debug overlay (F1/F2/F3)
- `DebugToast()` — on-screen notification toasts
- `GBufferDebugMode` — G-Buffer debug visualization modes

### Module Host

- `ProjectModule` — base class for pluggable game features (on_attach, on_fixed_update, on_update, on_ui, on_event, on_detach)
- `ModuleManifest(id, version, api_version, role, entry, dependencies, capabilities, config_schema, description)` — module metadata
- `ModuleRole.GAMEPLAY` / `RENDER_FEATURE` / `TOOL` — module role
- `build_manifest(...)` / `validate_manifest(manifest)` — manifest construction & validation
- `ModuleRegistry()` — module declaration & dependency resolver
- `ModuleHost(registry)` — attach/detach host with rollback guarantees
- `ModuleHost.attach_all(app)` / `detach_all(app)` — lifecycle management

### Project Root / Resource Resolution

- `ProjectConfig.project_root` — authoritative project root (Path|str|None)
- `ProjectApp.project_root` — resolved project root property
- `ProjectApp.resolve_project_path(relative_path)` — resolve project-relative path (raises RuntimeError if undeclared)

---

## 5. Internal Implementation Boundaries

- `engine/core/` must never import `engine/gfx/` — keeps the simulation headless-testable with no GL context.
- `engine/` must never import from `projects/` or `modules/` — projects and modules are user code.
- Subsystems communicate via `engine.events` or the ECS, not by importing each other's internals.
- `engine/app/` is the only layer that wires subsystems together; subsystems are independent services.
- The debug subsystem (`engine.debug/`) is optional and stripped in release builds (`--release`).
- Module infrastructure (`engine/app/module*`) is preserved but optional — Core operates with zero modules loaded.

---

## 6. World Backend Contract

### World Lifecycle

Core provides primitives for world construction and runtime management:

- **Create**: `BaseWorldBuilder.build_world(app)` constructs geometry, colliders, lighting, spawn environments.
- **Initialize**: `SectorInstance.activate(app, budget)` instantiates entities into ECS and Rapier (staged or instantaneous).
- **Update**: `MapManager.on_fixed_update(dt)` updates scripts, triggers, streaming.
- **Deactivate**: `SectorInstance.deactivate(app)` tears down ECS entities and Rapier bodies, preserving parsed definitions.
- **Destroy**: `SectorInstance.unload(app)` flushes the sector from memory.

### World Content

- Entity attachment/ownership via `MapEntityNode` and `SectorInstance`.
- Transforms/hierarchy via ECS `TransformProxy` and `MapEntityNode.world_transform`.
- Spatial placement via ECS position/rotation/scale and AABBs.
- World/scene ownership via `MapManager.active_sectors` and `active_map`.

### World Regions / Partitions

Core provides generic concepts without prescribing a physical representation:

- `SectorInstance` — a spatial chunk/sector with a 6-stage lifecycle state machine (UNLOADED → LOADING → LOADED → ACTIVATING → ACTIVE → DEACTIVATING).
- `SectorDef.bounds` — optional bounding volume for point-in-sector tests.
- `StreamingDirector` — staged sector activation/deactivation driven by observer position and triggers.

Core does **NOT** prescribe streaming radius, player-centered cells, linear next-level preload, or procedural generation rules. Those are future Module/Project strategies.

### Streaming Primitives

- `StreamingDirector.request_stream(target, mode)` — request sector ACTIVATE/LOAD/DEACTIVATE/UNLOAD.
- `StreamingDirector.on_fixed_update(dt)` — process queued staged activations with a frame budget.
- `TriggerZoneSystem` — spatial overlap evaluation for stream portals and sensor zones.
- `MapManager.load_map(map_source)` — load and activate a MapDef (monolithic or multi-sector).

### World Queries

- `MapManager.find_entity(target_id)` — search across active sectors.
- `SectorInstance.find_entity(target_id)` — search within a sector.
- `SectorInstance.contains_point(point)` — point-in-sector bounds test.
- `TriggerZone.test_overlap(point)` — spatial overlap test.

### Integration

- World ↔ ECS: entities are instantiated into ECS during sector activation.
- World ↔ rendering: draw batches registered via `app.register_draw_batch()`.
- World ↔ physics: colliders created via `physics.create_body`/`attach_*_collider`.
- World ↔ assets/VFS: sector definitions loaded from disk via `load_sector_file`.
- World ↔ lifecycle: `MapManager.teardown()` cleans up all active sectors.

---

## 7. Renderer Core Contract

Renderer Core is independently usable with zero production Modules. It provides:

- Graphics context (`RenderContext`), cameras (`VirtualCamera`), geometry (`MegaBuffer`, `MeshAllocation`), shaders (GLSL programs), textures/buffers (texture array atlas, SSBOs), generic rendering (deferred pipeline), materials (`MaterialRegistry`), lighting (point/spot/directional via environment), shadows (CSM + spot shadows), environment/background rendering primitives (`FlatEnvironment` + `EnvironmentProvider` protocol), render graph/pass infrastructure (`RenderGraph`, `RenderPass`), SSRT (AO, GI, reflections, transmission/refraction), genuinely Core post-processing (exposure, bloom, TAA, FXAA, SMAA, motion blur, camera optics, solar flare), render resource lifecycle, resize, debugging/profiling primitives (`GpuPassProfiler`, `SystemMonitor`), extension/registration points (`RenderFeature`, `RenderFeatureRegistry`).

Core is sufficient for a developer to implement custom sky rendering, cloud rendering, terrain rendering, water rendering, and post effects without private renderer access.

Core does **NOT** need to contain complete high-level systems for realistic atmosphere, skybox management policy, volumetric clouds, 2D cloud systems, ocean simulation, or day/night cycles. Core provides the rendering primitives; Modules may provide reusable implementations.

---

## 8. Environment Core Contract

"Environment" is treated generically. Core does **NOT** define SKY = ATMOSPHERE or CLOUDS = VOLUMETRIC CLOUDS.

Core provides only the fundamental rendering/resource hooks:

- `EnvironmentProvider` protocol — generic sky/lighting contract (sun vector, lighting, sky LUTs, sky rendering, cloud rendering).
- `FlatEnvironment` — minimal flat fallback (constant sky color, neutral lighting, 1x1 LUT stand-ins).
- `create_default_environment(ctx, config)` — resolves the default Core provider.

A future developer remains free to choose procedural atmosphere, simple skybox, gradient sky, HDR environment, or no sky; and volumetric clouds, 2D clouds, billboard clouds, or no clouds. Core does not implement those alternatives.

---

## 9. Physics Core Contract

Physics Core independently exposes generic:

- World lifecycle (`PhysicsManager.__init__` with gravity, `step_simulation(dt)`).
- Body creation/destruction (`create_body`, `remove_body`, `set_transform`).
- Collider creation/destruction (`attach_box_collider`, `attach_sphere_collider`, `attach_plane_collider`).
- Synchronization (`sync_to_ecs` — batch-syncs Rapier transforms into ECS contiguous memory).
- Query/raycast API (via Rapier native bindings).
- Forces/impulses (`apply_impulse`, `apply_torque_impulse`, `set_linvel`, `get_linvel`).
- Generic collision/contact/trigger capability (via Rapier native + `TriggerZoneSystem`).
- Resource ownership/lifecycle (engine-owned physics world, entity-owned bodies/colliders).

No character policy, vehicle policy, interaction policy, or gameplay movement policy. A Project is capable of implementing those systems directly using Core physics APIs.

---

## 10. Resource Ownership Model

| Resource | Created By | Owned By | Invalidated By | Destroyed By |
|---|---|---|---|---|
| GPU resources (textures, buffers, FBOs) | `RenderPipeline` / passes | Engine (pipeline) | `pipeline.resize()` / `pipeline.destroy()` | `pipeline.destroy()` |
| Physics bodies/colliders | `PhysicsManager` | Engine (physics world) | `physics.remove_body()` | Rapier world teardown |
| Entities | `EntityManager` | Engine (ECS) | `ecs.destroy_entity()` | ECS pool recycle |
| Loaded assets (meshes, textures) | `ResourceCache` | Engine (cache) | `cache.clear()` | Cache clear |
| Event registrations | `subscribe_event()` | Caller | `unsubscribe_event()` | Event bus clear |
| World/region content | `SectorInstance.activate()` | Engine (sector) | `sector.deactivate()` / `sector.unload()` | Sector teardown |
| Draw batches | `app.register_draw_batch()` | Engine (app) | `app._static_draw_batches.clear()` | World builder teardown |
| Modules | `module.on_attach(app)` | Project (module instance) | `module.on_detach(app)` | Module detach |

**Critical questions answered:**

- **WHO CREATES THIS?** The subsystem manager (pipeline, physics, ECS, cache, sector).
- **WHO OWNS IT?** The engine subsystem that created it.
- **WHO INVALIDATES IT?** The owner, on resize/teardown/deactivation.
- **WHO DESTROYS IT?** The owner, on `destroy()`/`shutdown()`/`clear()`.

---

## 11. Extension Contract

Core may expose extension points to future Modules. These extension points are **optional** — Core operation never requires a production Module.

Extension points:

- `RenderFeature` / `RenderFeatureRegistry` — module render features register with the pipeline's validated graph.
- `ModuleHost` / `ModuleRegistry` / `ModuleManifest` — module lifecycle host with dependency ordering and rollback.
- `ProjectModule` — gameplay module lifecycle hooks (on_attach, on_fixed_update, on_update, on_ui, on_event, on_detach).
- `EnvironmentProvider` — module-supplied environment (atmosphere, skybox, etc.) injected into `RenderPipeline`.
- `EntityScript` / `register_script_type` — module-supplied entity behavior scripts.
- `InputContext` / `InputContextStack` — module-supplied input layers.

**Rule for future Modules:** Anything a Module can fundamentally accomplish should also be achievable using public Core primitives, although the Module may make it dramatically easier.

---

## 12. Performance-Sensitive Paths

| Path | Concern | Mitigation |
|---|---|---|
| `EngineLoop.step_frame` fixed sub-tick | Per-frame allocations | Pre-allocated scratch, no list/dict allocation in hot loop |
| `ECS` SSBO uploads | Python→GPU data transfer | NumPy `tobytes()` + `buffer.write()`, static/dynamic partition |
| `RenderPipeline.render_frame` MDI submission | Draw call overhead | Single `glMultiDrawElementsIndirect` per pass |
| `PhysicsManager.step_simulation` | GIL contention | Native Rapier steps with GIL released |
| `PhysicsManager.sync_to_ecs` | Transform sync | Batch contiguous memory copy |
| `FrustumCuller.cull_aabbs` | Per-entity culling | Vectorized NumPy AABB culling |
| `MapManager.on_fixed_update` | Script/trigger dispatch | Zero-allocation overlap tests, reused scratch lists |
| `GpuPassProfiler` | Query stalls | Ring buffer of older frames, never stalls pipeline |
| `ResourceCache` | VRAM duplication | GPU handle deduplication via cache keys |

---

## 13. Architecture Rules

1. **Core is self-sufficient.** Zero production Modules required to build and run a game.
2. **Dependency direction is strict.** Core → Module and Core → Project are forbidden.
3. **No service locators, DI frameworks, or proxy layers.** Prefer direct calls, explicit imports, coarse-grained APIs.
4. **No per-entity polymorphic dispatch on hot paths.** Use data-oriented structures and NumPy vectorization.
5. **Debug subsystem is optional.** Stripped in release builds (`--release`).
6. **Module infrastructure is preserved but optional.** Core operates identically with zero modules loaded.
7. **Environment is generic.** Core provides primitives, not finished atmosphere/sky/cloud implementations.
8. **Physics is generic.** Core provides bodies/colliders/queries, not character/vehicle/interaction policy.
9. **Documentation describes reality.** If code and doc disagree, the doc is wrong.

## 13. Deferred Core Renderer Capabilities (Stage D)

The following capabilities fundamentally affect Core renderer concerns (internal render resolution, output resolution, G-buffer sizing, temporal history, motion vectors, post processing, SSRT resolution, render-target lifecycle). They are **Core renderer capabilities**, not Module candidates:

- **Temporal upscaling** (implemented in D1) — reconstructs lower internal render resolution to output resolution using Core motion/depth/history contracts. See `engine.gfx.passes.temporal_upscale_pass.TemporalUpscalePass`.
- **Dynamic resolution** (implemented in D1) — separates output resolution from internal render resolution; adapts internal resolution within bounded limits. See `engine.gfx.dynamic_resolution.DynamicResolutionController`.
- **Hardware fallback paths** — cheaper rendering paths for lower-end hardware (SSRT-first preserved; no SSAO/GTAO/SSGI/alternate reflections reintroduced). Deferred to Stage D/E.

## 14. Generic Volumetric API (implemented in D1)

Core provides a generic participating-media foundation through `engine.gfx.volumetrics`:

- `VolumetricSettings` — density/extinction, height falloff, anisotropy, ambient, distance.
- `VolumetricMedium` — a named participating medium contributed by Core or a Module.
- `VolumetricMediumRegistry` / `get_volumetric_medium_registry()` — public boundary for Modules to register mediums (weather, clouds, smoke, effects) without Core importing them.
- Core registers the default `pymordial.fog` medium so Core is self-sufficient with zero Modules.

Python performs coarse registration/submission only. Heavy volumetric work remains GPU-side. No per-froxel Python callbacks.

## 15. Realistic Core Benchmark (implemented in D1, corrected in D2)

`scripts/benchmarks/` provides a realistic, reproducible Core benchmark using only public Engine Core APIs:

- `scripts/benchmarks/workloads.py` — deterministic workload generators (`create_ecs_workload`, `create_physics_workload`, `create_render_workload`, `create_lighting_workload`, `create_integrated_core_workload`) and presets (`CORE_LIGHT`, `CORE_MEDIUM`, `CORE_HEAVY`, `CORE_STRESS`).
- `scripts/benchmarks/cpu_benchmark.py` — corrected benchmark runner with median/mean/p95/p99/max statistics.

### 15.1 Corrected timing semantics (D2)

The D1 benchmark reported a single `submit` figure (~365 ms) that was **not** pure CPU work: it timed the entire `RenderPipeline.render_frame()` call, which includes CPU preparation for every pass (G-buffer, shadows, SSRT, resolve, post) **plus** GPU command submission. The D2 correction separates three conceptually distinct categories and never conflates them:

| Category | What it measures | How |
|---|---|---|
| **A. Setup / initialization** | One-time cost: app construction, ECS workload creation, physics body/collider creation, light creation, initial resource upload. Reported once, not per frame. | `measure_setup_cost()` |
| **B. Steady-state CPU work** | Per-frame CPU-side engine work, split per stage: `ecs_update`, `physics_step`, `physics_sync`, `lighting_prep`, `render_prep`, `submit_cpu`. `submit_cpu` is the CPU preparation + submission-call overhead of `render_frame`, **excluding** forced GPU completion. | `bench_steady_state()` CPU stage timers |
| **C. GPU work** | Per-pass GPU time harvested from the existing non-blocking `GpuPassProfiler` (timestamp queries in a ring, `frame_lag=3`, never stalls). Regions include G-buffer, Direct radiance, SSRT-GI, AO, Deferred resolve, Volumetrics (inject/integrate/composite), Temporal upscale. | `pipeline.gpu_profiler.results()` |
| **D. Frame pacing** | Wall-clock frame duration including unavoidable synchronization/presentation. **Never** labelled CPU work. | outer `perf_counter` around `step_frame` |

### 15.2 Workload presets and overrides

`CORE_MEDIUM` is the primary Stage D regression workload. Any `RenderConfig` or `WorkloadConfig` field can be overridden from the CLI with repeatable `--set KEY=VALUE` (types are coerced from the dataclass annotations). `--external-medium` registers a TEST-ONLY external volumetric medium to exercise the registry→GPU path. Corrected baseline and feature-on results are persisted under `build/benchmarks/` (`d2_corrected_baseline.json`, `d2_final_*.json`, `d2_scale_*.json`).

## 15a. CORE_API_VERSION

`engine.CORE_API_VERSION` (currently `1`) is the public Core API compatibility identifier. Modules and Projects may declare the Core API version they were authored against.

- **Import location**: `from engine import CORE_API_VERSION`.
- **What compatibility means**: a Module/Project authored against `CORE_API_VERSION = N` may rely on the public Core surface (documented in this file) remaining source-compatible for that version.
- **When it increments**: only for **breaking** changes to the public Core surface (removed/renamed public symbols, changed public signatures, changed public semantics). Additive, backward-compatible changes do **not** increment it.

There is no package manager, resolver, marketplace, or remote registry — this is a minimal in-repo compatibility marker only.

## 16. Public Render Extension API

Core provides the smallest public extension surface for rendering Modules:

- `RenderFeature` / `RenderFeatureRegistry` — module render features register with the pipeline's validated graph (`engine.gfx.render_feature`).
- `RenderServices` — documented renderer surface exposed to features (ctx, config, frame_context, g_buffer, csm, hdr_fbo, hdr_texture, depth_texture, mega_buffer, texture_atlas, material_registry) (`engine.gfx.render_services`).
- `claim_texture_unit` / `claim_next_texture_unit` — texture unit reservation with reserved-unit conflict detection.
- `has_capability` / `require_capability` — GPU capability queries (compute, tessellation, multi_draw_indirect, shader_draw_parameters, float_textures).
- `engine.gfx.shader_utils.load_shader` / `expand_includes` — shader loading with recursive `#include` expansion; Modules supply shader sources from explicitly provided Module-owned paths (`modules/<id>/shaders/`).

Modules must not reach into `RenderPipeline` internals.

## 17. Material Extension

Core material APIs (`MaterialRegistry`, `MaterialDef`, `DisplacementMode`, `encode_mat_flags`, `decode_mat_flags`) are generic. Future Water/Terrain Modules use these without editing Core enums or G-buffer code for every Module. No unlimited dynamic shader/material complexity is introduced; G-buffer/hot-path performance is preserved.

## 18. Environment / Lighting Extension

`EnvironmentProvider` protocol + `FlatEnvironment` + `create_default_environment()` provide the generic sky/lighting contract. A future Environment Lighting Module contributes through this public API without Engine knowing the Module exists. Engine environment fallback remains generic.

