# Application and Runtime API

This reference describes the stable normal and Core-facing Application API.

## Standard entry point

```python
import pymordial

app = pymordial.Application(pymordial.AppConfig(name="game"))
```

The standard entry point installs bundled provider factories. Importing `engine`
directly provides Core-only APIs and requires explicit Device injection unless a
standard bootstrap has been installed.

## AppConfig

```python
pymordial.AppConfig(
    name="game",
    fixed_hz=60.0,
    max_delta_time=0.20,
    max_frames=None,
    headless=False,
    debug=False,
)
```

## Application

Primary methods:

- `start()` — start shared services and attach Modules
- `step(frame_time=None)` — execute one frame
- `run()` — run until stopped or the configured frame limit
- `stop()` — request loop stop
- `shutdown()` — deterministic subsystem and service cleanup
- `add_module(...)`, `add_module_instance(...)`
- `get_module(module_id)`, `has_module(module_id)`

Subsystem lifecycle:

- `start_graphics(..., device=None)`
- `start_physics(device=None)`
- `start_input(device=None)`
- `start_audio(device=None)`
- `start_world()`

Supplied Devices implement the corresponding Core contract. Without a standard
bootstrap or explicit Device, explicitly starting a provider-backed subsystem
raises a clear configuration error.

## EngineLoop

`EngineLoop.step_frame(frame_time=None)` runs the fixed accumulator and frame
phases. It does not know about provider-native event APIs.
