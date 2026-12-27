# Developer Guide — Building a Game with Core

This guide covers the Core-only path. No extra packages are required: the
built-in backends for graphics, physics, audio and input are registered
automatically.

## 1. Application and the frame loop

```python
import engine

app = engine.Application(engine.AppConfig(
    name="my-game",
    fixed_hz=60.0,
    max_delta_time=0.20,
    headless=False,
))

graphics = app.start_graphics(width=1280, height=720)  # window + GL context + presenter
physics = app.start_physics()                          # Rapier backend
input_device = app.start_input()                       # pygame input + window
audio = app.start_audio()                              # pygame mixer
app.start_world()                                      # activate GameWorld

app.start()          # starts tasks, attaches modules
# custom loop:
app.step(frame_time=1.0 / 60.0)   # deterministic frame
app.shutdown()       # deterministic cleanup
```

`app.run()` runs `start()`, the real-time loop (`loop.run`), then `shutdown()`.

Each `step` performs: input begin/poll → ECS↔Physics sync → module fixed
updates → physics step → module variable updates → task finalization → events →
input end → world/audio updates → render hook → frame-end hook.

### Hooks

```python
def draw(dt):
    ...  # render

app.loop.on_render = draw            # called once per frame (after updates)
app.loop.on_frame_end = lambda dt: ...  # after render hook
```

### Services on Application

`app.ecs`, `app.world` (GameWorld), `app.resources`, `app.tasks`, `app.events`,
`app.modules`, `app.diagnostics`, `app.config_registry`, `app.logging`.

## 2. ECS and transforms

```python
ecs = app.ecs
e = ecs.create_entity()
ecs.add_transform(e)
ecs.set_trs(e, (0, 5, 0), (0, 0, 0, 1), (1, 1, 1))

ecs.set_parent(child, parent)   # hierarchy
ecs.world_position(e)           # parent-chain applied
ecs.add_component(e, MyData, MyData(...))
ecs.get_component(e, MyData)
ecs.query(MyData)               # yields (entity,) for matching entities
```

Resources on ECS are dense `float32` arrays (`positions_view()` etc.) for
batched physics/graphics crossings.

## 3. Physics (Rapier)

```python
from engine import (
    BodyDescription, BodyType, ColliderDescription, ColliderShape,
    JointDescription, JointType, QueryFilter,
)

body = physics.create_body(BodyDescription(
    body_type=BodyType.DYNAMIC, position=(0, 5, 0),
))
collider = physics.create_collider(body, ColliderDescription(
    shape=ColliderShape.BOX, dimensions=(0.5, 0.5, 0.5),
))

# attach to an entity and let the fixed loop sync transforms
app.world.create_body_for_entity(entity, BodyDescription(
    body_type=BodyType.DYNAMIC, position=(0, 5, 0),
))

physics.raycast(origin, direction, max_distance=100.0)
physics.raycast_all(origin, direction, query_filter=QueryFilter(exclude_collider=collider))
physics.shape_cast(shape_description, position, rotation, direction)
physics.create_joint(JointDescription(
    joint_type=JointType.REVOLUTE, body_a=a, body_b=b, axis=(1, 0, 0),
    limits=(-1.0, 1.0), motor_velocity=1.0, motor_max_force=5.0,
))
for ev in physics.poll_collision_events():
    if ev.point is not None:
        ...
physics.set_solver_iterations(8)
alpha = engine.Physics.interpolation_alpha(accumulator, fixed_dt)
```

Transform authority: `STATIC`/`KINEMATIC` are driven from ECS before the
fixed step; `DYNAMIC` bodies drive ECS after the step.

## 4. Graphics and rendering

```python
gfx = app.start_graphics(width=1280, height=720)
gfx.set_resolution(1920, 1080)                # window/display size
gfx.set_main_resolution(1920, 1080, 0.75)     # internal render resolution (1440x810)
gfx.set_render_scale(1.0)                     # relative to main resolution
gfx.set_vsync(True)                           # True / False / "adaptive"
gfx.set_output_refresh_rate(144)
gfx.set_fps_limit(0)                          # 0 = unlimited
gfx.set_window_mode(engine.WindowMode(fullscreen=True))
```

Read display metrics via `gfx.display_width`, `gfx.framebuffer_width`,
`gfx.render_width`, `gfx.display_config`, `gfx.display_metrics`.

### Deferred renderer

The Core deferred renderer lives in `engine.graphics.renderer`:

```python
import numpy as np
import engine
from engine.graphics.renderer import (
    FirstPartyRenderer, RendererSettings, RendererMaterial, RenderLight,
)

renderer = FirstPartyRenderer(gfx, app.ecs, RendererSettings())
mesh = renderer.create_box_mesh()
renderer.register_entity(
    entity, mesh,
    RendererMaterial("mat", base_color=(0.8, 0.3, 0.2, 1.0)),
    cast_shadow=True,
)
renderer.register_scene_light(RenderLight(
    kind="directional", direction=(0, -1, 0), color=(1, 1, 1), intensity=3.0,
))
renderer.initialize()

def draw(_dt):
    renderer.extract_scene()
    camera = engine.PerspectiveCamera(
        position=np.array([0, 3, 8], dtype=np.float32),
        target=np.array([0, 0, 0], dtype=np.float32),
    )
    view = renderer.create_view(camera)
    renderer.render_frame(view)   # includes presentation and dev overlay

app.loop.on_render = draw
```

The renderer includes G-buffer/deferred lighting, shadows, SSRT
transparency/refraction, volumetric fog, particles and the 2D overlay/UI
renderer. `renderer.ui_renderer` accepts `UIRect` / `UIText`.

## 5. Input

```python
input_device = app.start_input()
if input_device.key_pressed(engine.Key.SPACE):
    ...
if input_device.mouse_button_down(engine.MouseButton.LEFT):
    ...
dx, dy = input_device.mouse_delta()
input_device.set_mouse_captured(True)
input_device.set_window_title("My Game")

for pad in input_device.gamepad_devices():
    x = input_device.gamepad_axis(pad.device_id, engine.GamepadAxis.LEFT_X)
```

Action mapping, rebinding and dead-zones are intentionally Module-level policy.

## 6. Audio

```python
audio = app.start_audio()
sound = engine.Sound(source=wav_bytes, format="wav")
audio.load_sound(sound)

handle = audio.play(
    sound, volume=0.8, looping=False, bus="sfx",
    position=(5.0, 1.0, 0.0),
    spatial=engine.SpatialSettings(min_distance=1.0, max_distance=40.0),
)
audio.set_source_position(handle, (2.0, 1.0, 0.0))
audio.set_listener(engine.ListenerState(
    position=(0, 0, 0), forward=(0, 0, -1), up=(0, 1, 0),
))
audio.set_bus_volume("sfx", 0.6)
audio.set_bus_muted("music", False)
audio.play_music(engine.Sound(source=ogg_bytes, format="ogg"), volume=0.4)
audio.update(1.0 / 60.0)   # called by the loop automatically
```

The built-in mixer provides stereo spatialization (distance attenuation +
panning). `audio.capabilities` reports `spatial_mode="stereo"`, `hrtf=False`.

## 7. Loading screens and async work

Use `LoadingState` with `on_render` drawing the loading UI:

```python
state = engine.LoadingState(
    app.tasks,
    deactivate=lambda: level.hide(),
    prepare=lambda: load_next_level_data(),   # runs on the IO pool
    activate=lambda data: level.show(data),    # runs on main thread
)
state.begin()

def draw(_dt):
    renderer.render_frame(view)
    if state.is_loading:
        draw_loading_bar(state.progress)

app.loop.on_render = draw
```

The loop keeps stepping/rendering while the background task runs. See
[Resources & Async](RESOURCES_AND_ASYNC.md) for details.
