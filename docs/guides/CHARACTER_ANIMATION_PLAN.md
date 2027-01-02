# Character Animation & Player System Plan

## Direction

Data-driven characters built on a small, engine-owned FK/animation core with
an optional external asset pipeline. Games supply character profiles, skeletons
and clips; the player and NPC controllers share one runtime.

## Open-source / external projects evaluated

| Project | What it gives | Integration approach |
|---|---|---|
| **Mesh2Motion** (open-source web app) | Rig + animate models in browser; exports GLB/GLTF (skeleton, skinned mesh, animations) | Primary asset source for early clips. Core now imports GLB skeleton + animation channels (`load_gltf_animations`). |
| **Google GNM** (GNM Head / GNM Body preview) | Parametric human head/body model with identity, skeleton scale, face/expression spaces (Python) | Offline generation/fitting: bake to mesh + skeleton + morph targets and import as a character profile. Not a runtime dependency. |
| **ozz-animation** (C++ / Rust ports) | Production skeletal animation runtime: sampling, blending, IK, additive layers | Algorithmic reference. Could be wrapped as native extension later if Python FK/blending becomes a bottleneck. |
| **OpenMotion / motion-matching research repos** | Motion matching and procedural animation references | Use to design the future animation graph/blend-space data model; not integrated now. |
| **KineTexture / analytic IK samples** | Two-bone IK / bone-frame retargeting math | Reference for the IK phase. |

## Current implementation (Phase FK)

`engine.animation`:
- `Skeleton` / `Bone`: hierarchy, rest TRS, inverse bind matrices, JSON round-trip.
- `BoneChannel` / `AnimationClip`: keyframed translation/rotation/scale channels,
  linear + quaternion slerp sampling, looping, JSON serialization.
- `sample_pose(clip, skeleton, time)` → local TRS pose with rest fallback.
- `Pose` / `compute_global_transforms`: forward kinematics → world matrices and
  skin palette.
- `load_gltf_animations(path)`: imports skeleton hierarchy, skin joint order,
  inverse bind matrices and animation clips from GLB/glTF (Mesh2Motion exports).
- `load_gltf_character(path)`: imports the above plus a **skinned CPU mesh**
  (positions/normals/uvs/joints/weights remapped to the imported skeleton
  order). Skinned meshes upload with a bone-index/weight vertex layout and the
  renderer draws them through skinned G-buffer and shadow programs driven by
  `Pose.skin_palette()` (`u_SkinPalette[64]`).

## Data-driven character format (next phases)

```json
{
  "profile": "player_default",
  "skeleton": "characters/humanoid/skeleton.json",
  "meshes": { "body": "characters/humanoid/body.glb" },
  "animations": {
    "idle": "anims/idle.json",
    "walk": "anims/walk.json",
    "run": "anims/run.json"
  },
  "animation_graph": "characters/humanoid/locomotion.graph.json",
  "movement": { "walk_speed": 4.0, "run_speed": 7.0, "jump": true },
  "ik": { "feet": { "enabled": true }, "look_at": { "enabled": true } },
  "camera": { "rig": "third_person", "distance": 4.5 },
  "input": { "context": "gameplay", "move": "move", "jump": "jump" }
}
```

- Skeleton/clip JSON is the canonical runtime format; GLB is an importer
  source (Mesh2Motion, Blender exports, GNM-baked characters).
- Future animation graph: states, blend spaces, layers/masks, events.
- IK phase adds two-bone limb, look-at, foot placement and hand/prop IK on
  top of FK poses.
- Two controllers share the animation runtime:
  - `PlayerCharacter` — input actions + camera rigs (third/first person).
  - `NPCCharacter` — AI locomotion, throttled animation LOD.
- Advanced camera module additions: third-person orbit/over-shoulder with
  collision and aim zoom.
