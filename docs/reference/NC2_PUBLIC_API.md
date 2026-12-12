# NC-2 Public API Reference

Only implemented public APIs for Resources, VFS, ECS, and Transforms. No
speculative Graphics/Physics/Audio APIs.

## Resources

`engine.ResourceKey(type, path)`
- Immutable, hashable resource identity. `type` and `path` are validated and
  normalized on construction.

`engine.normalize_virtual_path(vpath)` -> str
`engine.validate_resource_type(type_name)` -> str

`engine.ResourceState`
- UNLOADED, REQUESTED, LOADING, CPU_READY, FINALIZING, READY, FAILED, CANCELLED

`engine.ResourceHandle`
- `key`, `generation`, `state`, `is_ready`, `is_done`, `value`, `error`,
  `wait(timeout)` -> bool

`engine.ResourceManager(vfs=None, tasks=None)`
- `vfs`, `tasks`
- `start()`, `shutdown()`
- `mount_directory(virtual_prefix, physical_path)`
- `unmount_directory(virtual_prefix)` -> bool
- `register_loader(type_name, loader)`
- `has_loader(type_name)` -> bool
- `request(key)` -> ResourceHandle
- `get(key)` -> value or None
- `is_ready(key)` -> bool
- `handle_for(key)` -> ResourceHandle or None
- `load(key)` -> value (synchronous)
- `register_value(key, value, generation=0)` -> ResourceHandle
- `release(key)`
- `unload(key)`

`engine.VFS`
- `mount_directory(virtual_prefix, physical_path)`
- `unmount_directory(virtual_prefix)` -> bool
- `exists(virtual_path)` -> bool
- `read_bytes(virtual_path)` -> bytes
- `open_stream(virtual_path)` -> BinaryIO
- `list_files(prefix="")` -> list[str]
- `close()`

`engine.VFSError`

## CPU formats

`engine.CpuMesh(vertex_count, index_count, vertex_format, vertices, indices=None, bounds=None)`
- `is_indexed`, `vertex_bytes`, `index_bytes`

`engine.MeshBounds(sphere_center, sphere_radius, aabb_min, aabb_max)`
`engine.compute_bounds(positions)` -> MeshBounds

`engine.CpuTexture(width, height, format, mip_levels)`
- `base`, `mip_count`, `channels`, `base_bytes`

`engine.MipLevel(width, height, data)`

## Loaders

`engine.resources.loaders.Loader` (protocol)
- `load_bytes(data, key)` -> Any

`engine.resources.loaders.loader(load_bytes, *, finalize=None, cleanup=None)` -> Loader
`engine.resources.loaders.loader_finalize(loader, resource, key)`
`engine.resources.loaders.loader_cleanup(loader, resource)`

`engine.resources.format_loaders.register_builtin_loaders(manager)`

## ECS

`engine.Entity(index, generation=0)`

`engine.World(initial_capacity=4096)`
- `create_entity()` -> Entity
- `destroy_entity(entity)` -> bool
- `is_alive(entity)` -> bool
- `active_count`, `active_entities()`
- `clear()`
- `add_component(entity, component_type, value)`
- `get_component(entity, component_type)` -> value or None
- `has_component(entity, component_type)` -> bool
- `remove_component(entity, component_type)` -> bool
- `component_count(component_type)` -> int
- `add_transform(entity)`
- `has_transform(entity)` -> bool
- `get_transform(entity)` -> TransformView or None
- `set_position(entity, position)`
- `set_rotation(entity, rotation)`
- `set_scale(entity, scale)`
- `set_trs(entity, position, rotation, scale)`
- `refresh_transforms()` -> int
- `positions_view()`, `rotations_view()`, `scales_view()`, `matrices_view()`
- `query(*component_types)` -> iterator of (entity,)

`engine.TransformStorage`
`engine.TransformView(position, rotation, scale)`
- `.matrix`

## Transform math

`engine.quat_identity()`, `engine.quat_normalize(q)`, `engine.quat_multiply(q1, q2)`,
`engine.quat_to_mat3(q)`, `engine.trs_to_mat4(translation, rotation, scale)`

## Application (NC-2 additions)

`engine.Application`
- `app.resources` — ResourceManager
- `app.ecs` — World

Shutdown order: stop loop → Resources → TaskSystem → Modules → ECS clear → logging.
