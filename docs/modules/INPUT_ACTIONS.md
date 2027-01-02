# Input Actions

Package: `pymordial-module-input-actions` → import `pymordial_input_actions`.

Semantic gameplay actions and control schemes layered over Core Input.

## Public API

- `InputActionsModule` — Core module; samples the active map in fixed and variable updates
- `ActionSet` — holds `ActionMap`s, active map/scheme, sampled values
- `ActionMap` — named action declarations + bindings (`bind`, `rebind`,
  `unbind`); `exclusive` maps block lower contexts
- `ActionBinding` — keyboard/mouse/gamepad bindings and key composites; full
  `to_dict` / `from_dict` serialization
- `ActionValueType` — `DIGITAL`, `AXIS_1D`, `AXIS_2D`
- `ActionType` — compatibility alias
- `ControlScheme` — `KEYBOARD_MOUSE`, `GAMEPAD`
- `SchemeMode` — `AUTO`, `LOCKED`
- `DigitalState` — `(pressed, held, released, held_seconds)`

## Contexts, buffering and persistence

- **Context stack**: `push_context(name)` / `pop_context(name=None)` /
  `active_contexts()` / `set_context_stack(names)` / `has_context(name)`.
  The topmost context wins for an action name; an enabled `exclusive` map
  (e.g. `menu`) blocks all lower contexts. `set_active_map` still replaces the
  stack with one context.
- **Digital helpers**: `held_duration(name)`, `buffered(name)`,
  `consume_buffer(name)` with configurable `buffer_window` (input/jump
  buffering).
- **Rebinding**: `rebind(action, *bindings, context=None)`,
  `rebind_in(context, action, *bindings)`, `reset_rebindings()`,
  `capture_binding(input_service, scheme=None)` (next pressed key/mouse button/
  gamepad input), `find_conflicts(binding, exclude_action=None, context=None)`.
- **Serialization**: `to_dict()` / `from_dict()`, `to_json()` / `from_json()`
  persist maps, bindings, context stack, scheme and buffer window.
- F3 `INPUT` section reports active contexts and control scheme.
- Binding persistence: `action_set.save_bindings(path)` /
  `load_bindings(path)` and `apply_bindings(data)` merge saved bindings onto an
  existing action set (keeping unknown/new actions and non-keyboard bindings).
- Menu module exposes `RebindingItem` (press-to-capture row using generic
  `start`/`poll` callbacks) for Options rebinding screens.
- Menu integration: `menu_module.bind_input_actions(action_set, "menu")` makes
  the menu module navigate through `ui_up/ui_down/ui_left/ui_right/ui_accept/
  ui_cancel` actions when the `menu` context is active (raw key fallback still
  works). The template switches `menu` (exclusive) and `gameplay` contexts on
  state/pause transitions and routes flycam movement/look through actions.

## Example

```python
from engine import Key
from pymordial_input_actions import (
    ActionBinding, ActionMap, ActionSet, ActionValueType, InputActionsModule,
)

gameplay = ActionMap("gameplay")
gameplay.bind(
    "move",
    ActionValueType.AXIS_2D,
    ActionBinding.key_composite(Key.W, Key.S, axis="y"),
    ActionBinding.key_composite(Key.D, Key.A, axis="x"),
    ActionBinding.gamepad_axis(engine.GamepadAxis.LEFT_X),
    ActionBinding.gamepad_axis(engine.GamepadAxis.LEFT_Y),
)
gameplay.bind("jump", ActionValueType.DIGITAL, ActionBinding.key_binding(Key.SPACE))
gameplay.bind("look", ActionValueType.AXIS_1D, ActionBinding.mouse_delta("x", scale=0.005))

actions = ActionSet([gameplay])
app.start_input()
app.add_module_instance(InputActionsModule(actions))
app.start()

# In game code:
pressed = actions.pressed("jump")
held = actions.held("jump")
x, y = actions.axis2d("move")
look = actions.axis("look")
```

## Bindings

- `key_binding(key)`, `mouse_button_binding(button)`
- `mouse_delta("x" | "y" | "delta", scale=...)`
- `gamepad_button(button, device_id=None)`
- `gamepad_axis(axis, scale=1.0, deadzone=0.12, device_id=None)`
- `key_composite(positive, negative, axis="x")`

Only the active map and active control scheme contribute values. Automatic
scheme switching uses keyboard/mouse activity vs gamepad activity with a
cooldown; `lock_scheme(scheme)` disables auto switching and
`unlock_auto(scheme=None)` restores it.
