from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from engine.graphics.renderer.materials import RendererMaterial


@dataclass(slots=True)
class RenderInstance:
    entity: object
    mesh: object
    material: RendererMaterial
    transform: np.ndarray
    bounds: tuple[float, float, float, float, float, float] | None = None
    visible: bool = True
    skinned: bool = False
    skin_palette: np.ndarray | None = None
    cast_shadow: bool = True
    receive_shadow: bool = True


@dataclass(slots=True)
class RenderLight:
    kind: str
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    direction: tuple[float, float, float] = (0.0, -1.0, 0.0)
    color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    intensity: float = 1.0
    radius: float = 10.0
    inner_angle: float = 30.0
    outer_angle: float = 45.0
    cast_shadow: bool = False


@dataclass(slots=True)
class SurfaceData:
    """Renderer-neutral surface contract; physical packing is renderer-owned."""

    depth: float = 1.0
    normal: tuple[float, float, float] = (0.0, 1.0, 0.0)
    base_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    metallic: float = 0.0
    roughness: float = 0.5
    emissive: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ao: float = 1.0
    material_features: int = 0
    object_id: int = 0
    velocity: tuple[float, float] = (0.0, 0.0)


@dataclass(slots=True)
class RenderView:
    camera: object
    viewport: tuple[int, int]
    visible_instances: list[RenderInstance] = field(default_factory=list)
    lights: list[RenderLight] = field(default_factory=list)
    frame_settings: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True)
class RenderScene:
    instances: list[RenderInstance] = field(default_factory=list)
    lights: list[RenderLight] = field(default_factory=list)
    cameras: list[object] = field(default_factory=list)
    _instance_cache: dict[int, RenderInstance] = field(
        default_factory=dict, init=False, repr=False
    )

    def clear(self) -> None:
        self.instances.clear()
        self.lights.clear()
        self.cameras.clear()
        self._instance_cache.clear()

    def extract_from_ecs(self, ecs, registrations: dict) -> "RenderScene":
        """Bounded extraction: ECS is queried once; renderer objects are reused.

        Lights are independently managed via register_scene_light() /
        clear_scene_lights() and must not be cleared by instance extraction.
        """
        self.instances.clear()
        cache = self._instance_cache
        live_keys: list[int] = []
        # Compose dirty transform matrices once in bulk, then copy cached
        # matrix rows instead of recomputing quaternion math per entity.
        ecs.refresh_transforms()
        matrices = ecs.matrices_view()
        stale_registrations: list[object] = []
        for entity, registration in registrations.items():
            if not ecs.is_alive(entity) or not ecs.has_transform(entity):
                stale_registrations.append(entity)
                continue
            slot = ecs.transform_slot(entity)
            if slot is None:
                continue
            key = entity.index
            instance = cache.get(key)
            if instance is None:
                instance = RenderInstance(
                    entity=entity,
                    mesh=registration["mesh"],
                    material=registration["material"],
                    transform=np.eye(4, dtype=np.float32),
                )
                cache[key] = instance
            else:
                instance.entity = entity
                instance.mesh = registration["mesh"]
                instance.material = registration["material"]
            instance.transform[:] = matrices[slot].reshape(4, 4)
            instance.skinned = bool(registration.get("skinned", False))
            instance.skin_palette = registration.get("skin_palette")
            instance.cast_shadow = bool(registration.get("cast_shadow", True))
            instance.receive_shadow = bool(registration.get("receive_shadow", True))
            instance.bounds = registration.get("bounds")
            self.instances.append(instance)
            live_keys.append(key)
        if stale_registrations:
            for entity in stale_registrations:
                registrations.pop(entity, None)
        if len(cache) != len(live_keys):
            live = set(live_keys)
            for key in list(cache):
                if key not in live:
                    cache.pop(key, None)
        return self

    def create_view(self, camera: object, viewport: tuple[int, int]) -> RenderView:
        view = RenderView(camera=camera, viewport=viewport)
        visible = view.visible_instances
        for instance in self.instances:
            if instance.visible:
                visible.append(instance)
        view.lights = list(self.lights)
        return view
