# Character

Package: `pymordial-module-character` → import `pymordial_character`.

Capsule-based character controller layered over Core World/ECS/Physics and the
semantic Input Actions module. Characters are dynamic capsule rigid bodies with
camera-relative movement and jumping.

## Public API

- `CharacterSettings` — capsule size and movement tunables
- `CharacterController` — spawns/binds a capsule body and drives it from actions
- `CharacterModule` — Core module; auto-wires Input Actions and updates characters

## Example

```python
from pymordial_character import (
    CharacterController,
    CharacterModule,
    CharacterSettings,
)

character = CharacterController(CharacterSettings(
    radius=0.35,
    half_height=0.55,
    move_speed=5.5,
    sprint_speed=8.5,
    jump_speed=7.0,
))
player_entity = character.spawn(app, position=(0.0, 1.0, 6.0))

character_module = CharacterModule()
character_module.add_character(character)
app.add_module_instance(character_module)
```

The module reads the semantic actions `move` (`AXIS_2D`), `jump` (`DIGITAL`)
and optionally `sprint` (`DIGITAL`). Names are configurable in
`CharacterSettings`.

## Behaviour

- **Capsule body**: spawns a dynamic `CAPSULE` collider
  (`dimensions=(half_height, radius)`), transform on the ECS entity. Register
  the visual capsule mesh at the same radius/half-height in your project.
- **Movement**: horizontal velocity accelerates toward camera-relative input
  (`acceleration`), with reduced `air_control` while airborne. The movement
  frame uses the camera rig's yaw, assigned automatically when the
  CharacterModule sees a single `pymordial.camera` rig (or set explicitly via
  `character.set_camera_rig(rig)` / `set_camera_yaw_resolver(fn)`).
- **Jumping**: grounded is detected with a downward `physics.raycast` from the
  capsule center excluding the character body. Pressing `jump` while grounded
  sets the upward velocity to `jump_speed`.
- **Upright**: the capsule body's rotation is locked via
  `physics.set_body_rotation_locked(body, True)` so collisions cannot tip it
  over. Collision response itself is handled entirely by physics.
- **Expose state**: `character.grounded`, `character.velocity`,
  `character.position(app)`, `character.facing_yaw`.

## Binding to an existing capsule

If you create the capsule yourself (e.g. via the Level module), bind it:

```python
character = CharacterController(CharacterSettings())
character.bind(app, player_entity)
```

`CharacterModule.on_attach` calls `set_actions(...)` with the Input Actions
module's `actions` and connects the single camera rig when present.
