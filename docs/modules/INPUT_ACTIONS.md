# Input Actions and Control Schemes

Purpose: convert Core keyboard, mouse and gamepad state into stable semantic
gameplay values.

Public API:

- `ActionSet`
- `ActionMap`
- `ActionBinding`
- `ControlScheme`
- `SchemeMode`
- `InputActionsModule`

Action maps support digital, 1D and 2D values. Bindings are programmatic and
may target keys, mouse buttons/delta, or provider-neutral gamepad buttons/axes.
Only the active map and active control scheme contribute to action values.

Automatic switching uses key/button presses, mouse delta above a 3-unit
threshold, and analog magnitude above a 0.35 threshold. A 0.25-second
anti-oscillation cooldown bounds scheme changes. `lock_scheme()` disables
automatic switching and `unlock_auto()` restores it.

Lifecycle: `InputActionsModule` samples Core Input in fixed updates before
player/controller fixed hooks, and also in variable updates. It requires
`app.start_input()`. It has no provider dependency.

Tests: `tests/modules/test_wave1_actions.py`,
`tests/input/test_gamepad_contract.py`.
