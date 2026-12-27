# PyMordial Core Roadmap

This directory tracks the multi-phase effort to make the **Core self-sufficient**
(full graphics, physics, audio, world generation, async, file loading, asset
parsing) so a game can be built from Core alone. Implementation is tracked with
checkboxes: mark `[x]` when code **and** its tests are complete.

## Locked decisions

- **Core owns engine systems + built-in implementations.** Backends live inside
  `engine` with internal separation (e.g. `engine/graphics/{core,deferred,opengl,window}`,
  `engine/physics/{core,rapier,reference}`, `engine/audio/{core,mixer}`).
  `Device` contracts remain as internal seams.
- Rule relaxed: ~~"Core never imports providers"~~ → **"game-facing APIs never
  expose backend types; backends stay swappable."**
- Third-party runtime deps (`moderngl`, `rapier3d`, `pygame-ce`) move into
  `packages/core/pyproject.toml`.
- **OpenGL 4.3** is the baseline capability target; bump only if a required
  feature demands it.
- **Rapier stays the solver**; the full physics-engine surface moves into Core.

## Phases

| # | Document | Status |
|---|----------|--------|
| 1 | [Audit current state](PHASE_1_AUDIT.md) | 🟢 Complete |
| 2 | [Complete graphics](PHASE_2_GRAPHICS.md) | 🟢 Complete |
| 3 | [Complete physics](PHASE_3_PHYSICS.md) | 🟢 Complete |
| 4 | [Complete audio](PHASE_4_AUDIO.md) | 🟢 Complete |
| 5 | [Remaining subsystems](PHASE_5_REMAINING.md) | 🟢 Complete |
| 6 | [Clean residues](PHASE_6_CLEANUP.md) | ⬜ Planned |
| 7 | [Optimize](PHASE_7_OPTIMIZE.md) | ⬜ Planned |

Status legend: ⬜ Planned · 🟡 In progress · 🟢 Complete

## Ordering

```
1 Audit ─► 2 Graphics ─► 5a Async/Loading ◄─┐
        ├─► 3 Physics ─► 5c World Base ────┤
        ├─► 4 Audio ───────────────────────┤
        └─► 5b Formats / 5d Input / 5e Native ─► 6 Clean ─► 7 Optimize
```

- Phase 2 establishes the Core render phase and window/presenter that 5a needs.
- Phase 6 runs only after 2/3/4/5 promotions so removals are safe.
- Phase 7 is last, measured, after all capability work.
