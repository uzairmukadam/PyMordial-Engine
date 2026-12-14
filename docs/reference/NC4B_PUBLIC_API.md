# NC-4B Public API Reference

PyMordial Core public surface for NC-4B (Input, Async, World, Audio). All types
are importable from `engine` (top-level) or their respective submodules.

## Version

`ENGINE_API_VERSION = "1.0.0-nc4b"` (NC-4B additions on top of NC-4A)

## Input

### `Input`

High-level input service. Owns an `InputDevice` (pygame backend by default).

```python
Input()
```

Properties:
- `device` -> `InputDevice`

Methods:
- `start()` / `shutdown()` / `is_started()`
- `begin_frame()` / `end_frame()`
- `process_event(event)`
- `key_down(key)` / `key_pressed(key)` / `key_released(key) -> bool`
- `mouse_button_down(button)` / `mouse_button_pressed(button)` / `mouse_button_released(button) -> bool`
- `mouse_position() -> (x, y)`
- `mouse_delta() -> (dx, dy)`
- `mouse_scroll() -> (x, y)`
- `snapshot() -> InputState`

### `InputDevice` contract

Internal surface between high-level Input and the backend. Implemented by
`PygameInputDevice`.

Methods: `start`, `shutdown`, `is_started`, `begin_frame`, `end_frame`,
`process_event`, `key_down`, `key_pressed`, `key_released`,
`mouse_button_down`, `mouse_button_pressed`, `mouse_button_released`,
`mouse_position`, `mouse_delta`, `mouse_scroll`, `snapshot`.

### Types

Enums: `Key`, `MouseButton`, `InputDevice`.

Dataclasses: `KeyEvent`, `MouseButtonEvent`, `MouseMotionEvent`,
`MouseWheelEvent`, `KeyState`, `MouseButtonState`, `MouseState`,
`KeyboardState`, `InputState`.

## Async (TaskSystem)

Already established in NC-1. `TaskSystem` provides:
- `submit(fn, *args, **kwargs) -> TaskHandle`
- `cancel(handle) -> bool`
- `finalize_on_main(callback)`
- `finalize_main_thread() -> int`
- `start()` / `shutdown(wait=True)`

`TaskHandle` exposes `PENDING`/`RUNNING`/`COMPLETED`/`FAILED`/`CANCELLED`
states, result, exception, and cooperative cancellation via `CancellationToken`.

## World

### `World`

High-level world service. Owns an NC-2 ECS world and coordinates its runtime
lifecycle.

```python
World(name="world")
```

Properties:
- `ecs` -> NC-2 `World`
- `is_active -> bool`

Methods:
- `activate()` / `deactivate()`
- `create_entity() -> Entity`
- `destroy_entity(entity) -> bool`
- `is_alive(entity) -> bool`
- `active_count -> int`
- `bind_physics(physics)`
- `create_body_for_entity(entity, description, collider=None) -> BodyHandle`
- `body_for_entity(entity) -> BodyHandle or None`
- `update(dt)`
- `shutdown()`

## Audio

### `Audio`

High-level audio service. Owns an `AudioDevice` (pygame.mixer backend by
default).

```python
Audio()
```

Properties:
- `device` -> `AudioDevice`
- `is_started() -> bool`

Methods:
- `start()` / `shutdown()`
- `load_sound(sound)` / `unload_sound(sound)`
- `play(sound, *, volume=1.0, looping=False, position=None) -> PlaybackHandle`
- `stop(handle)` / `pause(handle)` / `resume(handle)`
- `is_playing(handle) -> bool`
- `set_volume(handle, volume)` / `get_volume(handle) -> float`
- `set_looping(handle, looping)`
- `set_listener(state)` / `get_listener() -> ListenerState`
- `update(dt)`

### `AudioDevice` contract

Internal surface between high-level Audio and the backend. Implemented by
`PygameAudioDevice`.

### Types

Dataclasses: `Sound(source, format="wav")`,
`PlaybackHandle(id, generation)`, `NULL_PLAYBACK`,
`ListenerState(position, forward, up)`.

## Application integration

`Application` owns all NC-4B subsystems lazily:

- `app.start_input() -> Input` / `app.input`
- `app.start_physics() -> Physics` / `app.physics`
- `app.start_world() -> World` / `app.world`
- `app.start_audio() -> Audio` / `app.audio`

All are `None` until explicitly started. All are shut down during
`Application.shutdown()`.

## What NC-4B does not implement

Gameplay action mapping, rebinding UI, character controllers, AI, networking,
map/terrain streaming, save games, physically based audio, advanced audio
mixers, music/dialogue systems, editor tooling, games/demo projects.
