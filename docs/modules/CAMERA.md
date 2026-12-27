# Camera

Package: `pymordial-module-camera` → import `pymordial_camera`.

Target-following gameplay camera rigs layered over Core `PerspectiveCamera` and ECS.

## Public API

- `CameraRig` — follow/orbit rig (yaw/pitch/distance/focus offset/damping)
- `CameraRigModule` — Core module that updates registered rigs in variable updates

## Example

```python
import numpy as np
import engine
from pymordial_camera import CameraRig, CameraRigModule

camera = engine.PerspectiveCamera(
    position=np.array([0.0, 4.0, 9.0], dtype=np.float32),
    target=np.array([0.0, 1.0, 0.0], dtype=np.float32),
)
rig = CameraRig(camera=camera, ecs=app.ecs, target_entity=player_entity)
rig.set_actions(actions)   # optional ActionSet with axis2d("camera")

camera_module = CameraRigModule()
camera_module.add_rig(rig)
app.add_module_instance(camera_module)
```

## Behaviour

- Follows an ECS entity (or `target_resolver`) using ECS transforms.
- Applies focus offset + orbital distance using yaw/pitch.
- Reads orbit input from semantic `axis2d("camera")`; gamepad input uses
  deadzone + response curve, mouse input uses sensitivity.
- Smoothing uses dt-aware exponential damping; `snap_to_target()` / `reset()`
  bypass smoothing.
- Camera collision is intentionally deferred to a future module.
