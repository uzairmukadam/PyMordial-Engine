# Data Architecture

Core data services provide the CPU resource and entity foundations for games,
rendering and physics.

## ECS

The ECS owns entity identity, component storage and transform storage.
Components are generic Python objects. ECS mutation is main-thread-owned.
Dense transform views support batch synchronization with Graphics and Physics.

The authoritative ECS belongs to Application. Standalone World instances may
own a separate ECS.

## Resources and VFS

ResourceManager owns resource identity, handles, residency, reference counts,
loaders, cancellation and unload behavior.

VFS maps virtual paths to mounted directories or in-memory resources.
Resource handles expose loading state and failures without exposing loader
thread state.

Workers may decode resource data, but CPU/GPU finalization follows main-thread
ownership rules.

## PAK/Zstandard

PAK reading remains part of Core Resource infrastructure for now. Zstandard
is used as a format implementation dependency, not as a separate Core
subsystem.
