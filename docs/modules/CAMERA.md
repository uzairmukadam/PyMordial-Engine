# Camera

Package: `pymordial-module-camera` → import `pymordial_camera`.

Reusable gameplay camera rig layered over Core `PerspectiveCamera` and ECS. One
rig supports both a third-person orbit/follow camera and a free-flying flycam.

## Public API

- `CameraMode` — `THIRD_PERSON` (default) or `FLYCAM`
- `CameraRig` — follow/orbit rig with switchable flycam mode
- `CameraRigModule` — Core module that updates registered rigs in variable updates

## Example

```python
import numpy as np
import engine
from pymordial_camera import CameraMode, CameraRig, CameraRigModule

camera = engine.PerspectiveCamera(
    position=np.array([0.0, 4.0, 9.0], dtype=np.float32),
    target=np.array([0.0, 1.0, 0.0], dtype=np.float32),
)
rig = CameraRig(
    camera=camera,
    ecs=app.ecs,
    target_entity=player_entity,
    distance=6.0,
    focus_offset=(0.0, 0.7, 0.0),
)
rig.set_actions(actions)   # ActionSet with axis2d("camera") and axis2d("move")
rig.set_mode(CameraMode.THIRD_PERSON)   # or CameraMode.FLYCAM
# rig.toggle_mode() switches and returns the new mode.

camera_module = CameraRigModule()
camera_module.add_rig(rig)
app.add_module_instance(camera_module)
```

## Modes

### Third-person (default)

- Follows an ECS entity (or `target_resolver`) using ECS transforms.
- Applies focus offset + orbital distance using yaw/pitch.
- Smoothing uses dt-aware exponential damping; `snap_to_target()` / `reset()`
  bypass smoothing.
- Reads orbit input from semantic `axis2d("camera")`; gamepad input uses
  deadzone + response curve, mouse input uses sensitivity.

### Flycam

- Free-flying first-person-style camera at the rig's yaw/pitch.
- `axis2d("move")` moves along the camera's forward/right basis.
- `held("jump")` flies up and `held("descend")` flies down (action names
  configurable via `fly_up_action` / `fly_down_action`).
- Optional `held("sprint")` uses `fly_sprint_speed` instead of `fly_speed`.
- Switching to flycam seeds the fly position from the current camera position so
  the view does not jump.

### Fields

- `mode`, `fly_speed`, `fly_sprint_speed`, `fly_position`
- `move_action`, `fly_up_action`, `fly_down_action`, `fly_sprint_action`
- Existing orbit fields: `distance`, `yaw`, `pitch`, `pitch_min/max`,
  `focus_offset`, `responsiveness`, `sensitivity`, gamepad fields.

Camera collision is intentionally deferred to a future module.
