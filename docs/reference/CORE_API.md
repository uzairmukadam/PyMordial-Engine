# Core API Quick Reference

Everything is imported from `engine`.

## Runtime

```python
engine.AppConfig(name="game", fixed_hz=60.0, max_delta_time=0.20,
                 max_frames=None, headless=False, debug=False)
engine.Application(config)
engine.EngineLoop
engine.LoadingState(tasks, *, prepare=None, activate=None, deactivate=None, name="loading")
engine.LoadingPhase  # IDLE, LOADING, READY, FAILED, CANCELLED
```

`Application`: `start()`, `step(frame_time=None)`, `run()`, `stop()`, `shutdown()`;
`start_graphics(width=1280, height=720, headless=False, device=None, presenter=None)`,
`start_physics(device=None)`, `start_input(device=None)`, `start_audio(device=None)`,
`start_world()`; `add_module`, `add_module_instance`, `get_module`, `has_module`.
Attributes: `ecs`, `world`, `resources`, `tasks`, `events`, `modules`, `loop`,
`diagnostics`, `config_registry`, `logging`, `time`, `physics_sync`.

`EngineLoop` hooks: `on_render(dt)`, `on_frame_end(dt)`.

## Modules

```python
engine.Module                  # on_attach(app), on_fixed_update(app, dt), on_update(app, dt), on_detach(app)
engine.ModuleManifest          # id, version, api_version, entry, dependencies, optional_dependencies, description
engine.ModuleDependency        # module_id, version, optional
engine.build_manifest(...)     # -> ModuleManifest
engine.validate_manifest(m)    # -> list[str]
engine.MODULE_API_VERSION
engine.ModuleRegistry          # register, register_instance, unregister, resolve, get
engine.ModuleHost              # attach_all, detach_all, detach_module, fixed_hooks, update_hooks
engine.NativeModuleBridge      # dispatch bridge for native/future modules
engine.load_module_entry(entry)
engine.NATIVE_MODULE_ABI_VERSION
```

## Shared services

```python
engine.Event / EventBus        # subscribe, unsubscribe, publish, queue, flush
engine.CVar                    # config_registry.register(CVar("game.foo", 1, "..."))
engine.ConfigRegistry
engine.Logger / LogLevel
engine.Time / Stopwatch
engine.Diagnostics             # diagnostics.register(name, callback)
```

## Tasks

```python
engine.TaskSystem(max_workers=None, io_workers=None)
    .start(), .shutdown(wait=True), .submit(fn, *args, on_complete=None,
                                            priority=0, pool="cpu", **kwargs)
    .cancel(handle), .finalize_on_main(cb)
    .finalize_main_thread(max_time_s=None, max_callbacks=None)
engine.TaskHandle              # state, status, progress, is_done, result, exception, wait(), request_cancellation()
engine.TaskState               # PENDING, RUNNING, COMPLETED, FAILED, CANCELLED
engine.CancellationToken       # is_cancellation_requested
engine.CancelledError
```

Task body kwargs available by declaring the parameter: `cancellation`, `progress`.

## Resources

```python
engine.ResourceKey(type, path)
engine.ResourceManager         # mount_directory, request(key), load(key), get, is_ready,
                               # handle_for, release, unload, register_loader, register_value
engine.ResourceHandle          # state, is_ready, value, error, wait(timeout)
engine.ResourceState           # REQUESTED, LOADING, CPU_READY, FINALIZING, READY, FAILED, CANCELLED, ...
engine.VFS                     # mount_directory, unmount_directory, read_bytes, read_chunks,
                               # read_range, file_size, exists, list_files, open_stream
engine.CpuMesh / engine.MeshBounds / engine.CpuTexture
```

Asset importers: `engine.resources.gltf.load_gltf`, `png.decode_png`,
`ktx.decode_ktx`, `audio_format.load_audio`; packaging:
`engine.resources.pak.{PakReader, PakWriter, cook_directory}`.

## ECS

```python
engine.World                   # ECS also aliased as engine.World; game wrapper is engine.GameWorld
    .create_entity(), .destroy_entity(e), .is_alive(e), .active_count, .active_entities()
    .add_component(e, type, value), .get_component, .has_component, .remove_component
    .add_transform(e), .has_transform, .get_transform, .set_position, .set_rotation,
    .set_scale, .set_trs, .refresh_transforms, .positions_view(), .rotations_view(),
    .scales_view(), .matrices_view(), .query(*component_types)
    .set_parent(child, parent), .get_parent, .children_of, .world_matrix, .world_position
engine.Entity
engine.TransformStorage / engine.TransformView
engine.trs_to_mat4
```

## World / scenes / streaming

```python
engine.GameWorld               # app.world; activate, deactivate, create_entity, destroy_entity,
                               # create_body_for_entity, body_for_entity, update, shutdown, ecs
engine.Scene / SceneNode / Prefab / SpawnPoint
engine.serialize_scene / deserialize_scene / serialize_prefab / deserialize_prefab
engine.instantiate_scene(scene, ecs, *, root_parent=None)
engine.SpatialIndex            # insert, update, remove, query_aabb, query_point, query_radius, clear
engine.ChunkSource / StaticChunkSource / ChunkStatus
engine.WorldStreamer / SingleWorldStreamer
```

## Graphics

```python
engine.Graphics                # properties: device, capabilities, display_config, display_metrics,
                               # width/height, display_width/height, framebuffer_width/height,
                               # render_width/height, frame_pacer
                               # display: apply_display_config, sync_drawable_size, resize,
                               # set_resolution, set_render_scale, set_main_resolution,
                               # set_window_mode, set_vsync, set_fps_limit, set_refresh_rate,
                               # set_output_refresh_rate, set_display_index
                               # frame: begin_frame, end_frame, clear, readback
engine.DisplayConfig / DisplayMetrics / DisplayCapabilities / DisplayMode
engine.WindowMode / ScalingMode / ColorSpace / FramePacer
engine.resolve_render_size / compute_render_size / compute_letterbox_viewport
engine.resolve_effective_scale / resolve_vsync_mode
engine.graphics.opengl.OpenGLBackend
engine.graphics.window.PygameWindowPresenter / ensure_pygame_window
engine.graphics.renderer.FirstPartyRenderer / RendererSettings / RendererMaterial / RenderLight ...
engine.PerspectiveCamera / OrthographicCamera / DirectionalLight / PointLight / SpotLight
engine.Material / default_unlit_material / default_lit_material
engine.RenderPass / RenderGraph / RenderFeature / RenderFeatureRegistry
engine.FrustumCuller / ShaderSource / ShaderCompiler / ShaderIncludeError
```

## Physics

```python
engine.Physics                 # start, shutdown, set_gravity/get_gravity, step(dt),
                               # bodies, colliders, joints, queries, events, sleep_body,
                               # set_body_additional_mass, set_solver_iterations,
                               # get_solver_iterations, interpolation_alpha(accumulator, fixed_dt)
engine.PhysicsDevice / engine.PhysicsDeviceError
engine.BodyHandle / engine.ColliderHandle / engine.JointHandle
engine.BodyDescription         # body_type, position, rotation, velocities, gravity_scale,
                               # damping, can_sleep, ccd_enabled, additional_mass
engine.BodyType                # STATIC, DYNAMIC, KINEMATIC
engine.ColliderDescription / ColliderShape  # BOX, SPHERE, CAPSULE, CONVEX_HULL, TRIANGLE_MESH
engine.CollisionFilter / CollisionLayer
engine.JointDescription / JointType         # FIXED, REVOLUTE, PRISMATIC, SPHERICAL, DISTANCE
engine.QueryFilter / RayHit / OverlapResult / ShapeCastHit / CollisionEvent / SensorEvent
engine.PhysicsCapabilities
engine.PhysicsBody / PhysicsSync
```

Queries: `raycast`, `raycast_all`, `shape_cast`, `overlap_point`, `overlap_shape` (all accept
`filter` and optional `query_filter`). Events: `poll_collision_events(predicate=None)`,
`poll_sensor_events(predicate=None)`; collision events expose `point`, `normal`, `distance`.

## Audio

```python
engine.Audio                   # start, shutdown, is_started, capabilities, available_devices
                               # load_sound/unload_sound
                               # play(sound, *, volume, looping, position, bus, spatial, velocity)
                               # play_music(sound, *, volume, looping, bus), stop_all
                               # stop/pause/resume/is_playing, set_volume/get_volume/set_looping
                               # set_source_position/velocity/attenuation
                               # set_listener/get_listener, update(dt)
engine.AudioDevice / engine.AudioDeviceError / engine.AudioCapabilities
engine.Sound(source bytes|array, format), PlaybackHandle, NULL_SOUND, NULL_PLAYBACK
engine.ListenerState, engine.SpatialSettings
engine.compute_spatial_gain_pan(listener, source_position, spatial)
engine.compute_left_right_gains(gain, pan)
```

## Input

```python
engine.Input                    # key_down/pressed/released, mouse_button_*, mouse_position,
                                # mouse_delta, mouse_scroll, set_window_title,
                                # set_mouse_captured/mouse_captured, quit_requested,
                                # gamepad_devices, gamepad_button_*, gamepad_axis, snapshot
engine.InputDevice / InputDeviceError
engine.Key / KeyState / KeyEvent
engine.MouseButton / MouseButtonState / MouseButtonEvent / MouseMotionEvent / MouseWheelEvent
engine.GamepadButton / GamepadAxis / GamepadDeviceInfo / GamepadState
engine.InputState / KeyboardState / MouseState
```

## Input preset

```python
# built-in pygame input backend lives at:
engine.input.pygame.PygameInputDevice
```
