# Gameplay Camera

Purpose: target tracking, orbit and yaw/pitch behavior for Core PerspectiveCamera.

Public API:

- `CameraRig`
- `CameraRigModule`

A rig follows an ECS entity or target resolver, applies a focus offset and
distance, updates yaw/pitch, and writes Core camera position/target. Orbit input
comes only from semantic `axis2d("camera")` actions. Follow smoothing is
dt-aware using exponential damping. Snap/reset support bypasses smoothing.

The camera Module never imports a renderer or provider. Update is variable,
after fixed character state exists. Basic camera collision is intentionally
deferred.

Tests: `tests/modules/test_wave1_character_camera.py`.
