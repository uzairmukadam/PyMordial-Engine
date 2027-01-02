# PyMordial Game Template

A minimal starting point for a PyMordial game. It uses Core plus the menu
module and opens a single window with one `Application`. It demonstrates a
main menu, a placeholder gameplay state, and a pause menu.

## Requirements

- Python 3.11+
- PyMordial Core (`pymordial-core`)

## Quick start

From the repository root:

```powershell
$env:PYTHONPATH="projects/game-template"
.venv\Scripts\python.exe -m game_template
```

Or with `uv`:

```powershell
uv run python -m game_template
```

The window opens at 1280×720 and closes when you click the window close button.

### Options

```powershell
python -m game_template --width 1280 --height 720
python -m game_template --headless --frames 3
```

## Project structure

```text
projects/game-template/
  pyproject.toml
  README.md
  game_template/
    __init__.py      # public exports
    __main__.py      # python -m game_template entry point
    cli.py           # argument parsing -> GameConfig
    config.py        # defaults and Application config conversion
    app.py           # thin entry point
    shell.py         # single Application + state switching
    states/
      __init__.py
      base.py        # GameState interface
      main_menu.py   # main menu state
      gameplay.py    # gameplay state + pause menu
```

The outer `game-template/` folder is the project root (metadata, docs, future
assets/tests). The inner `game_template/` folder is the importable Python
package. Keep the package name unique if you copy this project into a shared
workspace.

## What each file does

- `config.py` — defines `GameConfig` (window size, title, headless/frame
  limits) and converts it to `engine.AppConfig`.
- `cli.py` — parses command-line arguments and produces a `GameConfig`.
- `app.py` — thin entry point that starts the `GameShell`.
- `shell.py` — owns one `Application`, renderer, atmosphere and menu module,
  and switches between states. The atmosphere module provides the procedural
  sky, drifting clouds with cloud shadows, optional volumetric fog with light
  shafts, and sun/moon lighting.
- `states/` — `GameState` interface, `MainMenuState`, and placeholder
  `GameplayState` with a pause menu.
- `__main__.py` — delegates to `cli.main()`.

## States and menus

The template uses `pymordial-menu` for both the main menu and pause menu.
`GameShell` switches states inside the same `Application`:

```text
MainMenuState -> GameplayState -> MainMenuState
```

In gameplay, press **ESC** to open the pause menu and return to the main menu.

All menus use a shared bottom-left corner style. The main menu has **New
Game**, **Continue**, **Options**, and **Exit**. New Game and Continue enter a
streamed showcase world (10x10 grid of 32 m cells, 320 x 320 m) exercising the
full `pymordial-map` feature set: neighbor-ring streaming, pinned spawn cell,
data layers (`always` landmark tower, `trigger_only` vault), nested/inherited
prefabs with overrides, biome-driven atmosphere (clear/forest/snow/dusk), and
trigger volumes (welcome dialog, gate that loads the vault, shrine biome
override, cooldown wind gust).

Third-person character controls (driven by `pymordial-input-actions`
contextual actions, keyboard/mouse and gamepad):

- **W/A/S/D** or left stick — move the character (camera-relative, 8-way)
- **Mouse** or right stick — orbit the third-person camera
- **Left Shift / Left Bumper** — sprint
- **Space / South** — jump
- **C or Left Ctrl / East** — toggle crouch
- **Left Alt / West** — roll
- **ESC** — pause menu (menu navigation uses the exclusive `menu` context:
  arrows/WASD/DPAD, Enter/Space/South accept, ESC/East back)

The test character uses `game_template/assets/character.glb` (human model) with
the Quaternius Universal Animation Library (UAL 1 + 2, CC0) as the only
locomotion animation set. The needed clips are pre-baked into
`assets/animation_library.json` (idle, walk, jog, sprint, strafe, turns, jump,
crouch) for fast startup; regenerate with the UAL source GLBs if needed. The
procedural skinned figure (`game_template/skinned_demo.py`) is the final
fallback when no character asset exists.

The **Options** screen is owned by the template itself and uses the module's
generic `ChoiceItem`, `SliderItem` and `RebindingItem` controls to edit
resolution, scaling, window type and keyboard bindings without changing the
menu module. **Controls** opens a rebinding submenu: select an action, press
the new key, and the binding is applied and saved to
`~/.pymordial/game_template_bindings.json`. Changes to display settings are
staged locally; **Apply** commits them and **Back** discards them.

The template's atmosphere is intentionally fixed: a clear sky with 50% cumulus
cloud cover at 14:00 and no day/night cycle. The Atmosphere module still exposes
all sky, cloud, weather and night parameters through its API for games that want
dynamic weather.

## Debug menus

The template uses Core's `Renderer`, so the developer debug menus
work out of the box when enabled:

```powershell
$env:PYMORDIAL_DEBUG_MENU = "1"
.venv\Scripts\python.exe -m game_template
```

Use **F1** (performance), **F2** (graphics/display) and **F3** (custom) to
open the debug overlays.

## Next steps for your own game

1. Rename `game_template` and `GameConfig` to your game's name.
2. Register entities and meshes on the existing `Renderer`.
3. Add modules under `packages/modules/` and register them on the Application
   once, before `app.start()`.
4. Keep one `Application` for the whole game and switch between states (menu,
   gameplay) by creating and tearing down session-owned entities rather than
   creating a new Application.
