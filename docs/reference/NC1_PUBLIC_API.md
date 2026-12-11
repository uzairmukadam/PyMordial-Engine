# NC-1 Public API Reference

Only actual implemented public APIs. No speculative Graphics/Physics/Audio APIs.

## Version

`engine.ENGINE_API_VERSION` — `"1.0.0-nc1"`

## Application

`engine.AppConfig(name, fixed_hz, max_delta_time, max_frames, headless, debug)`
- Strongly typed NC-1 application configuration.

`engine.Application(config=None)`
- Composition root owning config, time, events, config_registry, logging,
  diagnostics, tasks, modules, loop.
- `app.config`, `app.time`, `app.events`, `app.config_registry`, `app.logging`,
  `app.diagnostics`, `app.tasks`, `app.modules`, `app.loop`
- `app.logger` (alias for `app.logging`)
- `app.is_running`
- `app.add_module(module_id, factory, manifest=None)`
- `app.add_module_instance(instance, module_id=None)`
- `app.get_module(module_id)` -> instance or None
- `app.has_module(module_id)` -> bool
- `app.start()`
- `app.step(frame_time=None)` -> fixed tick count
- `app.run(max_frames=None)`
- `app.stop()`
- `app.shutdown()`

## Engine loop

`engine.EngineLoop(app)`
- `loop.step_frame(frame_time=None)` -> int
- `loop.run(max_frames=None)`
- `loop.stop()`
- `loop.is_running`, `loop.total_frames`, `loop.fixed_tick_count`
- `loop.on_frame_end` — generic frame-end hook (future stages)

## Module

`engine.Module`
- `enabled`
- `on_attach(app)`, `on_fixed_update(app, dt)`, `on_update(app, dt)`,
  `on_detach(app)`

## Module manifest

`engine.MODULE_API_VERSION` — `"1.0"`

`engine.ModuleManifest(id, version, api_version, entry, dependencies,
optional_dependencies, description)`

`engine.ModuleDependency(module_id, version, optional)`

`engine.build_manifest(module_id, *, version, api_version, entry,
dependencies, optional_dependencies, description)`

`engine.validate_manifest(manifest)` -> list[str]

## Module registry / host

`engine.ModuleRegistry`
- `register(module_id, factory, manifest=None)`
- `register_instance(instance, module_id=None)`
- `get(module_id)`, `ids()`, `validate()`, `resolve()`

`engine.ModuleHost(app=None)`
- `registry`, `attached`, `failed_module_id`
- `attach_all(app)` -> list[instance]
- `detach_all(app)`
- `forget()`

`engine.ModuleAttachError`, `engine.ModuleResolutionError`

## Shared — Events

`engine.Event(timestamp, handled)`
- `stop_propagation()`

`engine.EventBus`
- `subscribe(event_type, handler, priority=0)`
- `unsubscribe(event_type, handler)` -> bool
- `publish(event)`
- `queue(event)`
- `flush()` -> int
- `clear()`

`engine.get_event_bus()`, `engine.subscribe_event(...)`, `engine.unsubscribe_event(...)`,
`engine.publish_event(...)`, `engine.queue_event(...)`, `engine.flush_events()`

## Shared — Config

`engine.CVar(name, default, description, min, max)`
- `value`, `get()`, `set(new_value)` -> bool, `reset()`
- `add_callback(callback)` -> removal token
- `remove_callback(callback)` -> bool

`engine.ConfigRegistry`
- `register(cvar)`, `get(name)`, `get_value(name, fallback)`, `set_value(name, value)`,
  `all()`

## Shared — Logging

`engine.LogLevel` — TRACE, DEBUG, INFO, WARN, ERROR, FATAL

`engine.LogEntry(timestamp, level, channel, message)`

`engine.LogSink(min_level)` — `emit(entry)`, `flush()`, `close()`

`engine.ConsoleSink(min_level, use_colors)`

`engine.RingBufferSink(capacity, min_level)`
- `get_entries(min_level, channel, count)`, `clear()`

`engine.Logger(console, ring_buffer, min_level)`
- `min_level`, `ring_buffer`
- `trace/debug/info/warn/error/fatal(channel, message)`
- `log(level, channel, message)`, `add_sink`, `remove_sink`, `flush`, `shutdown`

## Shared — Time

`engine.Time(fixed_dt, max_delta_time)`
- `real_time`, `real_delta_time`, `game_time`, `game_delta_time`, `fixed_time`
- `time_scale`, `is_paused`, `frame_count`, `fixed_tick_count`
- `tick(raw_dt)` -> (real_dt, game_dt)
- `step_fixed_tick()`, `set_time_scale(scale)`, `pause()`, `resume()`,
  `toggle_pause()`, `reset()`

`engine.Stopwatch`
- `start()`, `stop()`, `reset()`, `restart()`
- `elapsed_seconds`, `elapsed_ms`

## Shared — Diagnostics

`engine.Diagnostics(enabled=True)`
- `scope(name)` -> context manager
- `increment(name, amount)`, `set_counter(name, value)`, `get_counter(name)`
- `snapshot()` -> dict, `reset()`

## Tasks

`engine.TaskState` — PENDING, RUNNING, COMPLETED, FAILED, CANCELLED

`engine.TaskHandle(task_id)`
- `id`, `state`, `status`, `is_done`, `result`, `exception`
- `request_cancellation()` -> bool
- `is_cancellation_requested()`, `wait(timeout)` -> bool

`engine.CancelledError`

`engine.CancellationToken(handle)`
- `is_cancellation_requested`

`engine.TaskSystem(max_workers=None)`
- `is_shutdown`
- `start()`, `submit(fn, *args, **kwargs)` -> TaskHandle
- `cancel(handle)` -> bool
- `finalize_on_main(callback)`
- `finalize_main_thread()` -> int
- `shutdown(wait=True)`
