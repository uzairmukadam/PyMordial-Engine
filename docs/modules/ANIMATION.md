# Animation

The Animation package provides renderer-neutral skeleton, pose, clip, playback,
blend, event and state data.

## Public API

`Skeleton`, `SkeletonBone`, `Pose`, `BoneTransform`, `AnimationClip`,
`ClipTrack`, `AnimationEvent`, `ClipPlayer`, `BlendPlayer`,
`AnimationStateMachine`, `AnimationModule`.

## Ownership

Animation owns animation data and playback state only. Character Motor remains
authoritative for Physics and movement. Games/Modules may adapt Character state
into parameters for the generic state machine.

## Boundaries

The module emits local/global pose transforms and root-motion extension data can
be consumed by game code. It does not skin meshes, render poses, move Physics
bodies, play audio or apply game effects.
