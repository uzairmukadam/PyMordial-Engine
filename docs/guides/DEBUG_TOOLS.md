# Core Debug Tools (F1 / F2 / F3)

Core ships an opt-in developer overlay with three debug menus. It is built on
the engine's own screen-space overlay renderer (bitmap font atlas), so it needs
no external UI library and works wherever the built-in renderer does.

## Enabling

Debug tools are disabled by default and cost nothing when off. Enable them
either with an environment variable:

```powershell
$env:PYMORDIAL_DEBUG_MENU = "1"
# or
$env:PYMORDIAL_DEBUG = "1"
```

or with the application configuration:

```python
app = engine.Application(engine.AppConfig(debug_menu=True))
# or at runtime:
app.enable_debug_menu()
```

When enabled, `app.debug_menu` is a `DebugMenuSystem`. The built-in
`Renderer` picks it up automatically from the `Graphics` service
(`renderer.overlay_provider is app.debug_menu`).

## Menus and keys

| Key | Action |
|---|---|
| `F1` | Cycle performance menu: **basic** → **extended** → **off** |
| `F2` | Toggle the graphics debug menu |
| `F3` | Toggle the module / custom options menu |
| `Esc` | Close the active menu |
| `Up` / `W`, `Down` / `S` | Move selection |
| `Left` / `A`, `Right` / `D` | Adjust the selected option |
| `Enter` / `Space` | Activate / toggle the selected option |
| Mouse | Hover and click rows |

### F1 — Performance

- **Basic:** FPS, frame time, CPU usage (system + process), GPU device,
  RAM usage, tracked VRAM, resolution, draw calls and triangles.
- **Extended:** rolling frame-time average/min/max and 1% low, system and
  process CPU, system and process RAM, tracked GPU allocations (textures,
  buffers, meshes), renderer diagnostics (draw calls, passes, instances,
  batches, culling, lights, shadows, Hi-Z, SSRT, volumetrics, particles),
  display/render resolution and backend capabilities.

### F2 — Graphics

Edits the live `RendererSettings` owned by the renderer. Window rows read the
actual output state (`display_metrics`), so they reflect resolution, render
scale, vsync and window mode even when a project changed them outside the menu;
the option list rebuilds each time the menu opens:

- Toggles: SSRT, GI, AO, SSR, refraction, volumetrics, shadows, FXAA,
  displacement, UI overlay, tone mapping, gamma correction.
- Parameters: SSRT quality, SSRT max steps, environment intensity, exposure.
- Choices: debug view (`DebugView`) and triangle debug (`TriangleDebugMode`).

Changes take effect on the next rendered frame.

### F3 — Module / custom options

Modules and projects contribute their own sectioned options through
`DebugOptions`. A contributor can be an object with a
`register_debug_options(options)` method or a plain callable:

```python
class MyDebugPanel:
    def __init__(self, state):
        self.state = state

    def register_debug_options(self, options):
        options.add_toggle(
            "GAMEPLAY",
            "GOD MODE",
            lambda: self.state.god_mode,
            lambda value: setattr(self.state, "god_mode", value),
        )
        options.add_number(
            "GAMEPLAY", "TIME SCALE", 0.0, 4.0,
            lambda: self.state.time_scale,
            lambda value: setattr(self.state, "time_scale", value),
            step=0.1,
        )
        options.add_choice(
            "GAMEPLAY", "DIFFICULTY", ("easy", "normal", "hard"),
            lambda: self.state.difficulty,
            lambda value: setattr(self.state, "difficulty", value),
        )
        options.add_action("GAMEPLAY", "RESET RUN", self.state.reset)

app.register_debug_options(MyDebugPanel(state))
```

Modules are also discovered automatically: if a Module defines
`register_debug_options(self, options)`, Core calls it when the application
starts (after modules attach). The Atmosphere module, for example, exposes its
cloud, time-of-day, moon and lighting controls this way.

Option getters are evaluated every frame, so rows stay in sync with the live
project state rather than caching values at registration time.

Option helpers available on `DebugOptions`:

- `add_toggle(section, label, getter, setter)`
- `add_choice(section, label, choices, getter, setter, formatter=None)`
- `add_number(section, label, minimum, maximum, getter, setter, step=..., integer=..., formatter=...)`
- `add_action(section, label, callback)`
- `add_info(section, label, getter)` (read-only row)
- `add(section, DebugOption)` for custom subclasses

## Mouse capture behaviour

Opening any debug menu automatically releases the game's mouse capture
(`app.input.set_mouse_captured(False)`) so the cursor is free to hover and click
menu rows. Pressing `F2`/`F3`/`Esc` to close the menu restores capture if it
was active before. The Input Actions module pauses gameplay actions while a
debug menu is open (`actions.clear()` each frame), so camera/movement input
does not leak into gameplay when navigating menus.

## Public API

```python
from engine.debug import (
    DebugMenuSystem,
    DebugOptions,
    DebugOption, ToggleOption, ChoiceOption, NumberOption, ActionOption, InfoOption,
    ENV_DEBUG_MENU, ENV_DEBUG, debug_menu_enabled_from_env,
)
```

The same core names are re-exported from `engine`.

## Testing notes

`tests/debug/test_debug_tools.py` covers env activation, menu cycling, feature
toggles, custom option registration, mouse capture release/restore, mouse
hover/click and headless renderer overlay submission.
