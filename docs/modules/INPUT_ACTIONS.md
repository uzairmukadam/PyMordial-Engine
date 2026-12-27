# Input Actions

Package: `pymordial-module-input-actions` → import `pymordial_input_actions`.

Semantic gameplay actions and control schemes layered over Core Input.

## Public API

- `InputActionsModule` — Core module; samples the active map in fixed and variable updates
- `ActionSet` — holds `ActionMap`s, active map/scheme, sampled values
- `ActionMap` — named action declarations + bindings (`bind`, `rebind`, `unbind`)
- `ActionBinding` — keyboard/mouse/gamepad bindings and key composites
- `ActionValueType` — `DIGITAL`, `AXIS_1D`, `AXIS_2D`
- `ActionType` — compatibility alias
- `ControlScheme` — `KEYBOARD_MOUSE`, `GAMEPAD`
- `SchemeMode` — `AUTO`, `LOCKED`
- `DigitalState` — `(pressed, held, released)`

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
