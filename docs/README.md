# PyMordial Core Documentation

PyMordial Core is a Python-first engine Core with built-in backends. Games and
Modules are built on top of the `engine` package.

## Start here

| Need | Read |
|---|---|
| Build a game with Core | [Developer Guide](guides/DEVELOPER_GUIDE.md) |
| Write an optional Module | [Module Authoring](guides/MODULE_AUTHORING.md) |
| Structure a game project | [Game Project Guide](guides/GAME_PROJECT_GUIDE.md) |
| Resources, assets, async | [Resources & Async](guides/RESOURCES_AND_ASYNC.md) |
| Graphics, scenes, world | [Graphics & World](guides/GRAPHICS_AND_WORLD.md) |
| F1/F2/F3 debug tools | [Debug Tools](guides/DEBUG_TOOLS.md) |
| API cheat-sheet | [Core API Reference](reference/CORE_API.md) |
| AI agents working on Core | [Agent Guide](AGENT_GUIDE.md) |

## Modules (first-party)

- [Input Actions](modules/INPUT_ACTIONS.md)
- [Camera](modules/CAMERA.md)
- [Character](modules/CHARACTER.md)
- [Atmosphere](modules/ATMOSPHERE.md)
- [Map](modules/MAP.md)
- [Level](modules/LEVEL.md)

## Mental model

```text
Game project
   |  uses
   v
Modules (optional, reusable policy / gameplay)
   |  depend on
   v
Core (`engine`): runtime, ECS/world, resources/tasks, graphics, physics,
                 audio, input, module host, native seam
```

- **Core** owns lifecycle, contracts and built-in backends (OpenGL, Rapier,
  pygame mixer, pygame input). Backend objects are never exposed through
  game-facing APIs.
- **Modules** are optional, reusable capabilities layered over Core.
- **Games/Projects** own game-specific content, rules and UI.

Import path is always `engine` (e.g. `from engine import Application`).
