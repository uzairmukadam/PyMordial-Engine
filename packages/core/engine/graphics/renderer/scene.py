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

    def clear(self) -> None:
        self.instances.clear()
        self.lights.clear()
        self.cameras.clear()

    def extract_from_ecs(self, ecs, registrations: dict) -> "RenderScene":
        """Bounded extraction: ECS is queried once; renderer objects are reused.

        Lights are independently managed via register_scene_light() /
        clear_scene_lights() and must not be cleared by instance extraction.
        """
        self.instances.clear()
        for entity, registration in tuple(registrations.items()):
            if not ecs.is_alive(entity):
                continue
            transform = ecs.get_transform(entity)
            if transform is None:
                continue
            model = np.eye(4, dtype=np.float32)
            model[:3, 3] = transform.position
            model[:3, :3] = np.eye(3, dtype=np.float32) * transform.scale
            from engine.ecs.transforms import trs_to_mat4
            model = trs_to_mat4(transform.position, transform.rotation, transform.scale)
            self.instances.append(RenderInstance(
                entity=entity,
                mesh=registration["mesh"],
                material=registration["material"],
                transform=model,
                skinned=bool(registration.get("skinned", False)),
                skin_palette=registration.get("skin_palette"),
                cast_shadow=bool(registration.get("cast_shadow", True)),
                receive_shadow=bool(registration.get("receive_shadow", True)),
                bounds=registration.get("bounds"),
            ))
        return self

    def create_view(self, camera: object, viewport: tuple[int, int]) -> RenderView:
        view = RenderView(camera=camera, viewport=viewport)
        view.visible_instances = [i for i in self.instances if i.visible]
        view.lights = list(self.lights)
        return view
