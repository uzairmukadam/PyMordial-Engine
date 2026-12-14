from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from engine import (
    ShaderStage,
    TextureFormat,
    VertexFormat,
    VertexAttribute,
    VertexLayout,
)
from engine.resources.mesh_format import build_cpu_mesh

from .materials import (
    AlphaMode,
    RendererMaterial,
    ShaderVariantCache,
    ShaderVariantKey,
    ShadingModel,
)
from .scene import RenderScene, RenderView
from .shadows import ShadowSystem
from .graph import RendererGraph


PBR_VERTEX = """
#version 450 core
in vec3 position;
in vec3 normal;
in vec2 uv0;
uniform mat4 u_Model;
uniform mat4 u_ViewProjection;
out vec3 v_WorldPosition;
out vec3 v_Normal;
out vec2 v_UV;
void main() {
    vec4 world = u_Model * vec4(position, 1.0);
    v_WorldPosition = world.xyz;
    v_Normal = normalize(mat3(u_Model) * normal);
    v_UV = uv0;
    gl_Position = u_ViewProjection * world;
}
"""

PBR_FRAGMENT = """
#version 450 core
in vec3 v_WorldPosition;
in vec3 v_Normal;
in vec2 v_UV;
layout(location=0) out vec4 out_Color;
uniform vec4 u_BaseColor;
uniform float u_Metallic;
uniform float u_Roughness;
uniform vec3 u_Emissive;
uniform vec3 u_CameraPosition;
uniform vec3 u_DirectionalDirection;
uniform vec3 u_DirectionalColor;
uniform float u_DirectionalIntensity;
uniform vec3 u_PointPosition;
uniform vec3 u_PointColor;
uniform float u_PointIntensity;
uniform float u_PointRadius;
uniform vec3 u_SpotPosition;
uniform vec3 u_SpotDirection;
uniform vec3 u_SpotColor;
uniform float u_SpotIntensity;
uniform float u_SpotRadius;
uniform float u_SpotInnerCos;
uniform float u_SpotOuterCos;
uniform mat4 u_ShadowMatrix;
uniform sampler2D u_ShadowMap;
uniform int u_ShadowEnabled;

const float PI = 3.141592653589793;
float distributionGGX(vec3 n, vec3 h, float roughness) {
    float a = roughness * roughness;
    float a2 = a*a;
    float ndh = max(dot(n,h), 0.0);
    float ndh2 = ndh*ndh;
    float d = (ndh2*(a2-1.0)+1.0);
    return a2/max(PI*d*d, 0.0001);
}
float geometrySchlick(float ndv, float roughness) {
    float r = roughness + 1.0;
    float k = (r*r)/8.0;
    return ndv/max(ndv*(1.0-k)+k, 0.0001);
}
float geometrySmith(vec3 n, vec3 v, vec3 l, float roughness) {
    return geometrySchlick(max(dot(n,v),0.0),roughness)
         * geometrySchlick(max(dot(n,l),0.0),roughness);
}
vec3 fresnel(vec3 f0, float cosTheta) {
    return f0 + (1.0-f0)*pow(clamp(1.0-cosTheta,0.0,1.0),5.0);
}
vec3 pbr(vec3 n, vec3 v, vec3 l, vec3 radiance, vec3 albedo, float metallic, float roughness) {
    vec3 h = normalize(v+l);
    vec3 f0 = mix(vec3(0.04), albedo, metallic);
    float ndf = distributionGGX(n,h,roughness);
    float g = geometrySmith(n,v,l,roughness);
    vec3 f = fresnel(f0,max(dot(h,v),0.0));
    vec3 spec = ndf*g*f/max(4.0*max(dot(n,v),0.0)*max(dot(n,l),0.0),0.001);
    vec3 kd = (vec3(1.0)-f)*(1.0-metallic);
    float ndl=max(dot(n,l),0.0);
    return (kd*albedo/PI+spec)*radiance*ndl;
}
float shadowFactor(vec3 worldPosition, vec3 normal) {
    if(u_ShadowEnabled==0) return 1.0;
    vec4 lp=u_ShadowMatrix*vec4(worldPosition+normal*0.015,1.0);
    vec3 p=lp.xyz/lp.w;
    p=p*0.5+0.5;
    if(p.x<0.0||p.x>1.0||p.y<0.0||p.y>1.0||p.z>1.0) return 1.0;
    float depth=texture(u_ShadowMap,p.xy).r;
    float bias=max(0.0015*(1.0-max(dot(normal,normalize(-u_DirectionalDirection)),0.0)),0.0005);
    return p.z-bias > depth ? 0.25 : 1.0;
}
void main() {
    vec3 n=normalize(v_Normal);
    vec3 v=normalize(u_CameraPosition-v_WorldPosition);
    vec3 albedo=u_BaseColor.rgb;
    vec3 result=vec3(0.025)*albedo;
    vec3 dl=normalize(-u_DirectionalDirection);
    float shadow=shadowFactor(v_WorldPosition,n);
    result += pbr(n,v,dl,u_DirectionalColor*u_DirectionalIntensity,albedo,u_Metallic,u_Roughness)*shadow;

    vec3 pl=u_PointPosition-v_WorldPosition;
    float pd=length(pl);
    if(pd<u_PointRadius) {
        vec3 pld=pl/max(pd,0.001);
        float attenuation=pow(clamp(1.0-pd/u_PointRadius,0.0,1.0),2.0);
        result += pbr(n,v,pld,u_PointColor*u_PointIntensity*attenuation,albedo,u_Metallic,u_Roughness);
    }
    vec3 sl=u_SpotPosition-v_WorldPosition;
    float sd=length(sl);
    vec3 sld=sl/max(sd,0.001);
    float spot=clamp((dot(sld,normalize(-u_SpotDirection))-u_SpotOuterCos)/(u_SpotInnerCos-u_SpotOuterCos),0.0,1.0);
    if(sd<u_SpotRadius && spot>0.0) {
        float attenuation=pow(clamp(1.0-sd/u_SpotRadius,0.0,1.0),2.0);
        result += pbr(n,v,sld,u_SpotColor*u_SpotIntensity*attenuation*spot,albedo,u_Metallic,u_Roughness);
    }
    result += u_Emissive;
    out_Color=vec4(result, u_BaseColor.a);
}
"""

UNLIT_VERTEX = PBR_VERTEX
UNLIT_FRAGMENT = """
#version 450 core
in vec3 v_WorldPosition;
in vec3 v_Normal;
in vec2 v_UV;
layout(location=0) out vec4 out_Color;
uniform vec4 u_BaseColor;
uniform vec3 u_Emissive;
void main() {
    out_Color=vec4(u_Emissive+u_BaseColor.rgb,u_BaseColor.a);
}
"""

SKINNED_VERTEX = """
#version 450 core
in vec3 position;
in vec3 normal;
in vec2 uv0;
in ivec4 boneIndices;
in vec4 boneWeights;
uniform mat4 u_Model;
uniform mat4 u_ViewProjection;
uniform mat4 u_SkinPalette[64];
out vec3 v_WorldPosition;
out vec3 v_Normal;
out vec2 v_UV;
void main() {
    mat4 skin =
        u_SkinPalette[boneIndices.x]*boneWeights.x +
        u_SkinPalette[boneIndices.y]*boneWeights.y +
        u_SkinPalette[boneIndices.z]*boneWeights.z +
        u_SkinPalette[boneIndices.w]*boneWeights.w;
    vec4 skinned=skin*vec4(position,1.0);
    vec4 world=u_Model*skinned;
    v_WorldPosition=world.xyz;
    v_Normal=normalize(mat3(u_Model)*mat3(skin)*normal);
    v_UV=uv0;
    gl_Position=u_ViewProjection*world;
}
"""

POST_FRAGMENT = """
#version 450 core
in vec2 v_UV;
layout(location=0) out vec4 out_Color;
uniform sampler2D u_HDR;
uniform vec2 u_InverseScreenSize;
uniform float u_Exposure;
uniform int u_FxaaEnabled;
vec3 aces(vec3 x) {
    float a=2.51,b=0.03,c=2.43,d=0.59,e=0.14;
    return clamp((x*(a*x+b))/(x*(c*x+d)+e),0.0,1.0);
}
float luma(vec3 c) { return dot(c,vec3(0.2126,0.7152,0.0722)); }
void main() {
    vec3 c=texture(u_HDR,v_UV).rgb;
    if(u_FxaaEnabled==1) {
        vec3 nw=texture(u_HDR,v_UV+vec2(-u_InverseScreenSize.x,-u_InverseScreenSize.y)).rgb;
        vec3 ne=texture(u_HDR,v_UV+vec2(u_InverseScreenSize.x,-u_InverseScreenSize.y)).rgb;
        vec3 sw=texture(u_HDR,v_UV+vec2(-u_InverseScreenSize.x,u_InverseScreenSize.y)).rgb;
        vec3 se=texture(u_HDR,v_UV+vec2(u_InverseScreenSize.x,u_InverseScreenSize.y)).rgb;
        float lm=luma(c),lnw=luma(nw),ln=luma(texture(u_HDR,v_UV+vec2(0,-u_InverseScreenSize.y)).rgb);
        float ls=luma(texture(u_HDR,v_UV+vec2(0,u_InverseScreenSize.y)).rgb);
        float lw=luma(texture(u_HDR,v_UV+vec2(-u_InverseScreenSize.x,0)).rgb);
        float le=luma(texture(u_HDR,v_UV+vec2(u_InverseScreenSize.x,0)).rgb);
        float lne=luma(ne),lse=luma(se);
        float range=max(max(max(max(lnw,ln),ls),lw),max(max(le,lne),lse))-min(min(min(min(lnw,ln),ls),lw),min(min(le,lne),lse));
        if(range>0.08) c=mix(c,(nw+ne+sw+se)*0.25,0.35);
    }
    c=aces(c*u_Exposure);
    c=pow(c,vec3(1.0/2.2));
    out_Color=vec4(c,1.0);
}
"""

SHADOW_VERTEX = """
#version 450 core
in vec3 position;
uniform mat4 u_Model;
uniform mat4 u_LightViewProjection;
void main() {
    gl_Position=u_LightViewProjection*u_Model*vec4(position,1.0);
}
"""

SHADOW_FRAGMENT = """
#version 450 core
layout(location=0) out vec4 out_Color;
void main() { out_Color=vec4(gl_FragCoord.z,0.0,0.0,1.0); }
"""


@dataclass(slots=True)
class RendererSettings:
    quality: str = "high"
    shadow_resolution: int = 1024
    exposure: float = 1.0
    fxaa_enabled: bool = True
    fxaa_quality: int = 1
    environment_intensity: float = 0.15


@dataclass(slots=True)
class RendererDiagnostics:
    submitted_instances: int = 0
    visible_instances: int = 0
    batches: int = 0
    draw_submissions: int = 0
    active_shader_variants: int = 0
    active_lights: int = 0
    shadow_allocations: int = 0
    frame_passes: int = 0

    def snapshot(self) -> dict[str, object]:
        return {
            "submitted_instances": self.submitted_instances,
            "visible_instances": self.visible_instances,
            "batches": self.batches,
            "draw_submissions": self.draw_submissions,
            "active_shader_variants": self.active_shader_variants,
            "active_lights": self.active_lights,
            "shadow_allocations": self.shadow_allocations,
            "frame_passes": self.frame_passes,
        }


class FirstPartyRenderer:
    def __init__(self, graphics, ecs, settings: RendererSettings | None = None) -> None:
        self.graphics = graphics
        self.ecs = ecs
        self.settings = settings if settings is not None else RendererSettings()
        self.scene = RenderScene()
        self.shadow_system = ShadowSystem(self.settings.shadow_resolution)
        self.variant_cache = ShaderVariantCache()
        self.diagnostics = RendererDiagnostics()
        self.graph = RendererGraph()
        self.registrations: dict[object, dict] = {}
        self._mesh_cache: dict[tuple, object] = {}
        self._programs: dict[object, object] = {}
        self._shadow_target = None
        self._hdr_target = None
        self._fullscreen_mesh = None
        self._post_program = None
        self._shadow_program = None
        self._initialized = False
        self._shadow_matrix = np.eye(4, dtype=np.float32)

    def register_entity(self, entity, mesh, material: RendererMaterial, *, skinned=False, skin_palette=None, cast_shadow=True) -> None:
        self.registrations[entity] = {
            "mesh": mesh,
            "material": material,
            "skinned": skinned,
            "skin_palette": skin_palette,
            "cast_shadow": cast_shadow,
        }

    def unregister_entity(self, entity) -> bool:
        return self.registrations.pop(entity, None) is not None

    def register_scene_light(self, light) -> None:
        self.scene.lights.append(light)

    def clear_scene_lights(self) -> None:
        self.scene.lights.clear()

    def create_box_mesh(self) -> object:
        positions = []
        normals = []
        uvs = []
        indices = []
        faces = (
            ((-1,-1,1),(1,-1,1),(1,1,1),(-1,1,1),(0,0,1)),
            ((1,-1,-1),(-1,-1,-1),(-1,1,-1),(1,1,-1),(0,0,-1)),
            ((-1,1,1),(1,1,1),(1,1,-1),(-1,1,-1),(0,1,0)),
            ((-1,-1,-1),(1,-1,-1),(1,-1,1),(-1,-1,1),(0,-1,0)),
            ((1,-1,1),(1,-1,-1),(1,1,-1),(1,1,1),(1,0,0)),
            ((-1,-1,-1),(-1,-1,1),(-1,1,1),(-1,1,-1),(-1,0,0)),
        )
        for face in faces:
            base=len(positions)
            normal=face[4]
            for corner in face[:4]:
                positions.append(corner)
                normals.append(normal)
                uvs.append((0.0,0.0))
            indices.extend((base,base+1,base+2,base,base+2,base+3))
        cpu=build_cpu_mesh(
            positions=np.asarray(positions,dtype=np.float32),
            normals=np.asarray(normals,dtype=np.float32),
            uvs=np.asarray(uvs,dtype=np.float32),
            indices=np.asarray(indices,dtype=np.uint32),
        )
        return self.graphics.create_mesh_from_cpu(cpu)

    def _compile(self, name: str, vertex: str, fragment: str) -> object:
        vs=self.graphics.device.create_shader(ShaderStage.VERTEX,vertex,name=f"{name}.vert")
        fs=self.graphics.device.create_shader(ShaderStage.FRAGMENT,fragment,name=f"{name}.frag")
        return self.graphics.device.create_program({ShaderStage.VERTEX:vs,ShaderStage.FRAGMENT:fs},name=name)

    def initialize(self) -> None:
        if self._initialized:
            return
        self._initialized=True
        self._pbr_program=self._compile("renderer_pbr",PBR_VERTEX,PBR_FRAGMENT)
        self._unlit_program=self._compile("renderer_unlit",UNLIT_VERTEX,UNLIT_FRAGMENT)
        self._skinned_program=self._compile("renderer_skinned",SKINNED_VERTEX,PBR_FRAGMENT)
        self._shadow_program=self._compile("renderer_shadow",SHADOW_VERTEX,SHADOW_FRAGMENT)
        self._post_program=self._compile("renderer_post",
            """
#version 450 core
in vec2 uv0;
out vec2 v_UV;
void main() {
    vec2 p=vec2(gl_VertexID==1 ? 3.0 : -1.0, gl_VertexID==2 ? 3.0 : -1.0);
    gl_Position=vec4(p,0.0,1.0);
    v_UV=p*0.5+0.5;
}
""", POST_FRAGMENT)
        self._shadow_target=self.graphics.create_render_target(
            self.settings.shadow_resolution,
            self.settings.shadow_resolution,
            TextureFormat.RGBA8_UNORM,
            TextureFormat.DEPTH32_FLOAT,
        )
        self._hdr_target=self.graphics.create_render_target(
            self.graphics.width,
            self.graphics.height,
            TextureFormat.RGBA8_UNORM,
            TextureFormat.DEPTH32_FLOAT,
        )
        fullscreen_positions=np.array([
            (-1.0,-1.0,0.0),(3.0,-1.0,0.0),(-1.0,3.0,0.0)
        ],dtype=np.float32)
        fullscreen_normals=np.zeros((3,3),dtype=np.float32)
        fullscreen_uvs=np.array([(0.0,0.0),(2.0,0.0),(0.0,2.0)],dtype=np.float32)
        cpu=build_cpu_mesh(
            positions=fullscreen_positions,
            normals=fullscreen_normals,
            uvs=fullscreen_uvs,
            indices=np.asarray([0,1,2],dtype=np.uint32),
        )
        self._fullscreen_mesh=self.graphics.create_mesh_from_cpu(cpu)

    def shutdown(self) -> None:
        if not self._initialized:
            return
        if self._shadow_target is not None:
            self.graphics.destroy_render_target(self._shadow_target)
        if self._hdr_target is not None:
            self.graphics.destroy_render_target(self._hdr_target)
        if self._fullscreen_mesh is not None:
            self.graphics.destroy_mesh(self._fullscreen_mesh)
        self.variant_cache.clear()
        self._initialized=False

    def extract_scene(self) -> RenderScene:
        return self.scene.extract_from_ecs(self.ecs, self.registrations)

    def create_view(self, camera) -> RenderView:
        return self.scene.create_view(camera,(self.graphics.width,self.graphics.height))

    def _batch_instances(self, view: RenderView) -> dict[tuple, list]:
        batches={}
        for instance in view.visible_instances:
            key=(instance.mesh,instance.material.name,instance.material.shading_model.value,
                 instance.material.alpha_mode.value,instance.skinned)
            batches.setdefault(key,[]).append(instance)
        return batches

    def render_frame(self, view: RenderView) -> RendererDiagnostics:
        self.initialize()
        self.diagnostics.submitted_instances=len(view.visible_instances)
        self.diagnostics.visible_instances=len(view.visible_instances)
        batches=self._batch_instances(view)
        self.diagnostics.batches=len(batches)
        self.diagnostics.active_lights=len(view.lights)
        vp=view.camera.view_projection_matrix()
        camera_position=getattr(view.camera,"position",np.array([0,0,5],dtype=np.float32))

        # Directional shadow pass.
        directional=next((l for l in view.lights if l.kind=="directional"),None)
        if directional is not None:
            key=("directional",tuple(directional.direction),tuple(directional.position))
            if self.shadow_system.allocate_directional(key):
                self.graphics.device.begin_pass(self._shadow_target,clear=True)
                light_direction=np.asarray(directional.direction,dtype=np.float32)
                target=np.array([0,0,0],dtype=np.float32)
                eye=-light_direction*20.0
                look=np.array([0,0,-1],dtype=np.float32)
                right=np.cross(look,np.asarray([0,1,0],dtype=np.float32))
                if np.linalg.norm(right)<1e-4: right=np.array([1,0,0],dtype=np.float32)
                else: right=right/np.linalg.norm(right)
                up=np.cross(right,look)
                up=up/np.linalg.norm(up)
                view_m=np.eye(4,dtype=np.float32)
                view_m[:3,0]=right
                view_m[:3,1]=up
                view_m[:3,2]=-look
                view_m[:3,3]=-np.array([
                    np.dot(right,eye),np.dot(up,eye),-np.dot(look,eye)
                ],dtype=np.float32)
                proj=np.array([
                    [0.05,0,0,0],[0,0.05,0,0],[0,0,-1.0/100.0,0],[0,0,0,1]
                ],dtype=np.float32)
                light_vp=proj@view_m
                self._shadow_matrix=light_vp
                for instance in view.visible_instances:
                    if not instance.cast_shadow:
                        continue
                    self.graphics.device.set_uniform(self._shadow_program,"u_Model",instance.transform)
                    self.graphics.device.set_uniform(self._shadow_program,"u_LightViewProjection",light_vp)
                    self.graphics.device.draw_indexed(
                        mesh=instance.mesh,
                        program=self._shadow_program,
                        index_count=self.graphics.device.mesh_index_count(instance.mesh),
                    )
                self.graphics.device.end_pass()
                self.shadow_system.mark_rendered()

        # HDR surface pass.
        self.graphics.begin_frame()
        self.graphics.clear((0.04,0.06,0.10,1.0),depth=1.0)
        self.graphics.device.begin_pass(self._hdr_target,clear=True)
        point=next((l for l in view.lights if l.kind=="point"),None)
        spot=next((l for l in view.lights if l.kind=="spot"),None)
        for key,batch in batches.items():
            first=batch[0]
            skinned=bool(key[4])
            program=self._skinned_program if skinned else (
                self._unlit_program if first.material.shading_model is ShadingModel.UNLIT else self._pbr_program
            )
            for instance in batch:
                self.graphics.device.set_uniform(program,"u_Model",instance.transform)
                self.graphics.device.set_uniform(program,"u_ViewProjection",vp)
                self.graphics.device.set_uniform(program,"u_BaseColor",first.material.base_color)
                self.graphics.device.set_uniform(program,"u_Emissive",first.material.emissive)
                is_pbr = first.material.shading_model is ShadingModel.STANDARD_PBR
                if is_pbr:
                    self.graphics.device.set_uniform(program,"u_CameraPosition",tuple(float(v) for v in camera_position))
                    self.graphics.device.set_uniform(program,"u_Metallic",first.material.metallic)
                    self.graphics.device.set_uniform(program,"u_Roughness",first.material.roughness)
                if is_pbr and directional is not None:
                    self.graphics.device.set_uniform(program,"u_DirectionalDirection",directional.direction)
                    self.graphics.device.set_uniform(program,"u_DirectionalColor",directional.color)
                    self.graphics.device.set_uniform(program,"u_DirectionalIntensity",directional.intensity)
                elif is_pbr:
                    self.graphics.device.set_uniform(program,"u_DirectionalDirection",(0.0,-1.0,0.0))
                    self.graphics.device.set_uniform(program,"u_DirectionalColor",(1.0,1.0,1.0))
                    self.graphics.device.set_uniform(program,"u_DirectionalIntensity",0.0)
                if is_pbr and point is not None:
                    self.graphics.device.set_uniform(program,"u_PointPosition",point.position)
                    self.graphics.device.set_uniform(program,"u_PointColor",point.color)
                    self.graphics.device.set_uniform(program,"u_PointIntensity",point.intensity)
                    self.graphics.device.set_uniform(program,"u_PointRadius",point.radius)
                elif is_pbr:
                    self.graphics.device.set_uniform(program,"u_PointPosition",(0.0,0.0,0.0))
                    self.graphics.device.set_uniform(program,"u_PointColor",(0.0,0.0,0.0))
                    self.graphics.device.set_uniform(program,"u_PointIntensity",0.0)
                    self.graphics.device.set_uniform(program,"u_PointRadius",0.0)
                if is_pbr and spot is not None:
                    inner=math.cos(math.radians(spot.inner_angle))
                    outer=math.cos(math.radians(spot.outer_angle))
                    self.graphics.device.set_uniform(program,"u_SpotPosition",spot.position)
                    self.graphics.device.set_uniform(program,"u_SpotDirection",spot.direction)
                    self.graphics.device.set_uniform(program,"u_SpotColor",spot.color)
                    self.graphics.device.set_uniform(program,"u_SpotIntensity",spot.intensity)
                    self.graphics.device.set_uniform(program,"u_SpotRadius",spot.radius)
                    self.graphics.device.set_uniform(program,"u_SpotInnerCos",inner)
                    self.graphics.device.set_uniform(program,"u_SpotOuterCos",outer)
                elif is_pbr:
                    self.graphics.device.set_uniform(program,"u_SpotPosition",(0.0,0.0,0.0))
                    self.graphics.device.set_uniform(program,"u_SpotDirection",(0.0,-1.0,0.0))
                    self.graphics.device.set_uniform(program,"u_SpotColor",(0.0,0.0,0.0))
                    self.graphics.device.set_uniform(program,"u_SpotIntensity",0.0)
                    self.graphics.device.set_uniform(program,"u_SpotRadius",0.0)
                    self.graphics.device.set_uniform(program,"u_SpotInnerCos",1.0)
                    self.graphics.device.set_uniform(program,"u_SpotOuterCos",0.0)
                if is_pbr and self._shadow_target.depth_texture is not None:
                    self.graphics.device.bind_texture(self._shadow_target.depth_texture,unit=0)
                if is_pbr:
                    self.graphics.device.set_uniform(program,"u_ShadowMap",0)
                    self.graphics.device.set_uniform(program,"u_ShadowEnabled",1 if directional is not None and self._shadow_target.depth_texture is not None else 0)
                    self.graphics.device.set_uniform(program,"u_ShadowMatrix",self._shadow_matrix)
                if skinned and instance.skin_palette is not None:
                    palette=np.asarray(instance.skin_palette,dtype=np.float32).reshape(-1,16)
                    for bone_index,row in enumerate(palette[:64]):
                        self.graphics.device.set_uniform(program,f"u_SkinPalette[{bone_index}]",row)
                index_count=self.graphics.device.mesh_index_count(instance.mesh)
                if index_count>0:
                    self.graphics.device.draw_indexed(instance.mesh,program,index_count,1)
                else:
                    self.graphics.device.draw(instance.mesh,program,self.graphics.device.mesh_vertex_count(instance.mesh),1)
                self.diagnostics.draw_submissions+=1
        self.graphics.device.end_pass()

        # Tone mapping + bounded FXAA to final screen.
        self.graphics.device.begin_pass(None,clear=True)
        if self._hdr_target.color_texture is not None:
            self.graphics.device.bind_texture(self._hdr_target.color_texture,unit=0)
        self.graphics.device.set_uniform(self._post_program,"u_HDR",0)
        self.graphics.device.set_uniform(self._post_program,"u_InverseScreenSize",(1.0/self.graphics.width,1.0/self.graphics.height))
        self.graphics.device.set_uniform(self._post_program,"u_Exposure",self.settings.exposure)
        self.graphics.device.set_uniform(self._post_program,"u_FxaaEnabled",1 if self.settings.fxaa_enabled else 0)
        self.graphics.device.draw_indexed(
            self._fullscreen_mesh,
            self._post_program,
            index_count=3,
            instance_count=1,
        )
        self.diagnostics.draw_submissions+=1
        self.graphics.device.end_pass()
        self.graphics.end_frame()
        self.diagnostics.active_shader_variants=len(self.variant_cache)
        self.diagnostics.shadow_allocations=self.shadow_system.diagnostics.directional_allocations+self.shadow_system.diagnostics.spot_allocations+self.shadow_system.diagnostics.point_allocations
        self.diagnostics.frame_passes=4
        return self.diagnostics
