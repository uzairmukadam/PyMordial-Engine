# Level Lifecycle

Purpose: provide bounded activation, ownership and async preparation for a
playable level.

Public API:

- `Level`
- `LevelManager`
- `SpawnPoint`

`Level` owns runtime entities it creates through the authoritative
Application/GameWorld ECS. Deactivation destroys those entities and releases
registered resource handles. Persistent entities must remain outside Level
ownership.

Named spawn points carry transform and lightweight metadata. `LevelManager`
supports staged transitions: deactivate the current level, prepare the next
level, then activate it on the main thread.

Async preparation uses Core `TaskSystem` finalizers or `ResourceManager`
handles. Worker callbacks never mutate ECS, Physics or Graphics. Resource and
task integration completes in the deterministic variable/finalization phase.

Tests: `tests/modules/test_wave1_level.py`,
`tests/modules/test_wave1_integration.py`.
