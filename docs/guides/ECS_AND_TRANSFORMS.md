# ECS and Transforms (NC-2)

ECS owns generic entity/component/transform data. Future Graphics owns render
state; future Physics owns body/collider state. ECS owns none of those.

## Create / destroy entities

```python
from engine import World

ecs = World()
e = ecs.create_entity()
assert ecs.is_alive(e)
ecs.destroy_entity(e)
assert ecs.is_alive(e) is False
```

Handles are generational: a destroyed-and-reused index gets a new generation, so
stale handles are rejected.

## Components

```python
class Position:
    def __init__(self, x, y):
        self.x, self.y = x, y

ecs.add_component(e, Position, Position(1, 2))
p = ecs.get_component(e, Position)
assert ecs.has_component(e, Position)
ecs.remove_component(e, Position)
```

No base class is required. Entity destruction removes all its components.

## Queries

```python
for (e,) in ecs.query(Position, Velocity):
    ...
```

`query` yields entities having all components, iterating the smallest component
set first.

## Transform

```python
ecs.add_transform(e)
ecs.set_trs(e, [1, 2, 3], [0, 0, 0, 1], [1, 1, 1])
tr = ecs.get_transform(e)
matrix = tr.matrix
```

Transform storage is contiguous float32 arrays. Batch views:

```python
positions = ecs.positions_view()   # (N, 3) float32, contiguous
rotations = ecs.rotations_view()   # (N, 4) float32 quaternions
scales = ecs.scales_view()         # (N, 3) float32
matrices = ecs.matrices_view()     # (N, 16) float32 column-major
```

Call `ecs.refresh_transforms()` before reading `matrices_view()` if transforms
may be dirty.

## Thread model

ECS is main-thread only: entity creation/destruction, component mutation, and
transform mutation. Workers never mutate live ECS.

## What ECS deliberately does not own

PBR materials, draw batches, GPU instance data, rigid bodies, colliders, physics
state, audio emitters, map/sector identity, gameplay state.
