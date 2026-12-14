# Gameplay Utilities

The existing gameplay package gains bounded interaction and timing utilities.

## Public API

`Interactable`, `InteractionContext`, `TriggerVolume`, `TriggerKind`, `Timer`,
`Cooldown`, `SimpleStateMachine`.

## Physics integration

Trigger volumes consume Core `SensorEvent` data through the public Physics
service. They do not poll or inspect providers and do not implement a collision
solver.

## Timing

Timers and cooldowns advance only through explicit `update(dt)` calls. They use
game dt and contain no threads or wall-clock sleeps.
