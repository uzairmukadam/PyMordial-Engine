# Wave 1 Module Overview

Package structure:

- `pymordial-module-gameplay`
- `pymordial-module-level`
- `pymordial-module-animation`
- `pymordial-module-ui`
- `pymordial-module-developer`

Dependency graph:

```text
PlayerController -> InputActions
PlayerController -> CharacterMotor
CameraRig -> InputActions (optional)
CameraRig -> ECS
LevelManager -> Core Application/World/Resources/Tasks
```

No gameplay package depends on providers. Level never depends on Character or
Camera.

Canonical lifecycle order:

1. Application begins the frame and Core polls Input.
2. ECS-owned static/kinematic transforms synchronize to Physics.
3. `InputActionsModule.on_fixed_update` samples semantic intent.
4. `PlayerControllerModule.on_fixed_update` sends intent to CharacterMotor.
5. CharacterMotor writes velocities through Core Physics.
6. Physics steps.
7. Dynamic Physics transforms synchronize to ECS.
8. Variable modules update CameraRig and Level resource state.
9. Core finalizes Tasks and resource callbacks on the main thread.
10. Input end-frame and existing Core world/audio phases complete.

Detach order is reversed by Core ModuleHost. Level and gameplay modules should
release their runtime resources before provider and application shutdown.
