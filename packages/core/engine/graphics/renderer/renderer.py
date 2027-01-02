from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import math
import time

import numpy as np

from engine import (
    ShaderStage,
    TextureFormat,
    PrimitiveTopology,
    VertexFormat,
    VertexAttribute,
    VertexLayout,
)
from engine.graphics.device import compute_render_size, resolve_effective_scale
from engine.graphics.types import BufferType, BufferUsage
from engine.resources.mesh_format import build_cpu_mesh

from .materials import (
    AlphaMode,
    RendererMaterial,
    ShaderVariantCache,
    ShaderVariantKey,
    ShadingModel,
)
from .scene import RenderScene, RenderView
from .shadows import (
    ShadowSystem,
    ShadowSettings,
    ShadowLight,
    ShadowManager,
)
from .graph import RendererGraph
from .hiz import HiZPyramid
from .visibility import Visibility
from .geaa import GEAAConfig, GEAAQuality
from .surface import SurfaceDataTargets, TransmissionTargets
from .ssrt import SSRTHit, SSRTTraceParams, SSRTTransport
from .ssrt_effects import SSRTGI, SSRTAmbientOcclusion, SSRTReflections, SSRTRefraction
from .ssrt_shaders import SSRT_COMMON, SSRT_TRAVERSAL, SSRT_DIFFUSE, SSRT_SPECULAR, SSRT_REFRACTION
from .ssrt_passes import SSRTGpuPasses, SSRTGpuResources, RenderQueue
from .volumetric_system import VolumetricSettings, VolumetricSystem
from .volumetrics import VolumeSourceType
from .volumetric_passes import VolumetricPasses
from .particle_system import GPUParticleSystem, ParticleEmitter, ParticleOutputMode
from .presentation import PresentationSettings, PresentationPipeline, PresentationMode
from .debug_views import DebugView, DebugViewSettings, DebugVisualization
from .background import BACKGROUND_FALLBACK_SHADER
from .triangle_viz import TriangleDebugMode, TriangleDebugSettings, TriangleVisualization
from .debug_overlay import DebugOverlaySettings, DebugOverlay
from .ui import UISettings, UIRenderer, UIAnchor, UIRect, UIText
from .overlay import OverlayPanel, OverlayRenderer, OverlaySubmission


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
    v_Normal = normalize(transpose(inverse(mat3(u_Model))) * normal);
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
uniform vec3 u_AmbientColor;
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
uniform int u_ShadowEnabled;
uniform int u_ReceiveShadow;
uniform sampler2D u_ShadowMap0;
uniform sampler2D u_ShadowMap1;
uniform sampler2D u_ShadowMap2;
uniform sampler2D u_ShadowMap3;
uniform mat4 u_ShadowMatrix0;
uniform mat4 u_ShadowMatrix1;
uniform mat4 u_ShadowMatrix2;
uniform mat4 u_ShadowMatrix3;
uniform vec4 u_CascadeSplits;
uniform vec4 u_CascadeTexel;
uniform vec4 u_CascadeDepthNear;
uniform vec4 u_CascadeDepthSpan;
uniform vec4 u_CascadeWorldTexel;
uniform vec4 u_CascadeBiasScale;
uniform vec4 u_CascadeNormalOffsetScale;
uniform int u_CascadeCount;
uniform float u_CascadeBlend;
uniform int u_FilterMode;
uniform vec4 u_CascadeFilterModes;
uniform int u_PCFKernel;
uniform int u_PCSSSamples;
uniform float u_ShadowBias;
uniform float u_ShadowNormalOffset;
uniform float u_PCSSLightSize;
uniform vec3 u_CameraForward;
uniform int u_ShadowDebug;
uniform sampler2D u_HeightTexture;
uniform int u_POMEnabled;
uniform int u_POMMode;
uniform float u_POMHeightScale;
uniform int u_POMSteps;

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
vec2 pomDisplace(vec2 uv, vec3 viewDir) {
    if(u_POMEnabled!=1 || u_POMHeightScale<=0.0001) return uv;
    vec2 viewXY=viewDir.xy/max(abs(viewDir.z),0.10);
    vec2 delta=viewXY*u_POMHeightScale/max(u_POMSteps,1);
    vec2 displaced=uv;
    float rayH=1.0;
    float stepH=1.0/max(u_POMSteps,1);
    for(int i=0;i<64;i++) {
        if(i>=u_POMSteps) break;
        float h=texture(u_HeightTexture,displaced).r;
        if(rayH<=h) break;
        displaced-=delta;
        rayH-=stepH;
    }
    if(u_POMMode==2) {
        // Bounded prism/silhouette offset: expands the apparent boundary
        // along the tangent-space view direction while retaining ordinary POM.
        float edge=clamp(length(viewXY),0.0,1.0);
        displaced+=viewXY*u_POMHeightScale*edge*0.25;
    }
    return displaced;
}

int g_CascadeIndex = 0;
float g_CascadeBlend = 0.0;

float hardShadow(sampler2D shadowMap, vec3 p, float bias) {
    float depth = texture(shadowMap, p.xy).r;
    return (p.z - bias > depth) ? 0.0 : 1.0;
}

float pcfShadow(sampler2D shadowMap, vec3 p, float texel, float bias) {
    int radius = u_PCFKernel / 2;
    float lit = 0.0;
    float count = 0.0;
    for (int y = -2; y <= 2; ++y) {
        for (int x = -2; x <= 2; ++x) {
            if (abs(x) > radius || abs(y) > radius) continue;
            float depth = texture(shadowMap, p.xy + vec2(float(x), float(y)) * texel).r;
            lit += (p.z - bias > depth) ? 0.0 : 1.0;
            count += 1.0;
        }
    }
    return lit / max(count, 1.0);
}

const float PCSS_SEARCH_RADIUS_TEXELS = 20.0;
const float PCSS_MIN_FILTER_RADIUS_TEXELS = 1.0;
const float PCSS_MAX_FILTER_RADIUS_TEXELS = 64.0;
const float PCSS_MAX_FILTER_TAPS = 96.0;
const float PCSS_GOLDEN_ANGLE = 2.39996323;
const float PCSS_CLOSENESS_SCALE = 0.05;
const int PCSS_SEARCH_TAPS = 16;

// World/texel-anchored tap phase. Identical frame to frame and stable under
// camera motion (unlike a screen-space phase, which crawls during a pan), yet
// decorrelated between neighbouring pixels so the dither does not band.
float shadowTapPhase(vec2 uv, float texel) {
    vec2 texelCoord = uv / max(texel, 1e-6);
    return fract(
        52.9829189 * fract(dot(texelCoord, vec2(0.06711056, 0.00583715)))
    ) * 6.28318530718;
}

vec2 vogelDiskSample(int sampleIndex, int sampleCount, float phase) {
    float count = float(max(sampleCount, 1));
    float r = sqrt((float(sampleIndex) + 0.5) / count);
    float theta = float(sampleIndex) * PCSS_GOLDEN_ANGLE + phase;
    return vec2(r * cos(theta), r * sin(theta));
}

bool shadowUvValid(vec2 uv) {
    return uv.x >= 0.0 && uv.x <= 1.0 && uv.y >= 0.0 && uv.y <= 1.0;
}

bool shadowDepthValid(float depth) {
    return depth >= 0.0 && depth <= 1.0;
}

float cascadeBiasScale(int index) {
    if (index <= 0) return u_CascadeBiasScale.x;
    if (index == 1) return u_CascadeBiasScale.y;
    if (index == 2) return u_CascadeBiasScale.z;
    return u_CascadeBiasScale.w;
}

float cascadeNormalOffsetScale(int index) {
    if (index <= 0) return u_CascadeNormalOffsetScale.x;
    if (index == 1) return u_CascadeNormalOffsetScale.y;
    if (index == 2) return u_CascadeNormalOffsetScale.z;
    return u_CascadeNormalOffsetScale.w;
}

float cascadeDepthNear(int index) {
    if (index <= 0) return u_CascadeDepthNear.x;
    if (index == 1) return u_CascadeDepthNear.y;
    if (index == 2) return u_CascadeDepthNear.z;
    return u_CascadeDepthNear.w;
}

float cascadeDepthSpan(int index) {
    if (index <= 0) return u_CascadeDepthSpan.x;
    if (index == 1) return u_CascadeDepthSpan.y;
    if (index == 2) return u_CascadeDepthSpan.z;
    return u_CascadeDepthSpan.w;
}

float cascadeWorldTexel(int index) {
    if (index <= 0) return u_CascadeWorldTexel.x;
    if (index == 1) return u_CascadeWorldTexel.y;
    if (index == 2) return u_CascadeWorldTexel.z;
    return u_CascadeWorldTexel.w;
}

// Accumulate one blocker candidate into both a plain average and a
// closeness-weighted average.
//
// The closeness weight falls off with the receiver-to-blocker gap measured in
// cascade texels, so a blocker touching the receiver carries weight ~1.0 while
// distant blockers contribute less. A plain average of blockers at different
// gaps synthesizes an intermediate radius that matches no real caster and
// reads as stacked contours; a pure max (closest blocker) is high-variance and
// lets one outlier tap dominate a whole pixel. The closeness-weighted blend is
// the reference PCSS estimate: it keeps the nearest caster dominant (contact
// hardening) while averaging away outlier-tap noise, so overlapping blockers
// at different depths do not produce artificial layered penumbrae.
void pcssAccumulateBlocker(
    float depth, float receiverDepth, float depthNear, float depthSpan,
    float worldTexel, float receiverLinear,
    inout float blockerSum, inout int blockerCount,
    inout float closeBlockerSum, inout float closeWeightSum
) {
    if (!shadowDepthValid(depth) || depth >= receiverDepth) return;
    blockerSum += depth;
    blockerCount += 1;
    float blockerLinear = depthNear + depth * depthSpan;
    float gapTexels = max(receiverLinear - blockerLinear, 0.0)
        / max(worldTexel, 1e-5);
    float weight = 1.0 / max(1.0 + gapTexels * PCSS_CLOSENESS_SCALE, 1e-6);
    closeBlockerSum += depth * weight;
    closeWeightSum += weight;
}

float pcssShadow(
    sampler2D shadowMap, vec3 p, float texel, float bias, int cascadeIndex
) {
    int samples = clamp(u_PCSSSamples, 1, 16);
    float receiverDepth = p.z - bias;
    float depthNear = cascadeDepthNear(cascadeIndex);
    float depthSpan = max(cascadeDepthSpan(cascadeIndex), 1e-4);
    float receiverLinear = depthNear + receiverDepth * depthSpan;
    float worldTexel = max(cascadeWorldTexel(cascadeIndex), 1e-5);
    float searchRadius = PCSS_SEARCH_RADIUS_TEXELS * texel;
    float searchPhi = shadowTapPhase(p.xy, texel);

    // ------------------------------------------------------------------
    // Step 1: blocker search.
    //
    // The centre tap is included explicitly so a receiver directly under an
    // occluder never reports "no blockers" because coarse search taps
    // straddled the silhouette. The search radius is deliberately wider than
    // the filter so the penumbra is always anchored in the region the search
    // actually covered. A fixed moderate search budget keeps cost bounded and
    // independent of the configured filter sample count.
    // ------------------------------------------------------------------
    float blockerSum = 0.0;
    int blockerCount = 0;
    float closeBlockerSum = 0.0;
    float closeWeightSum = 0.0;
    pcssAccumulateBlocker(
        texture(shadowMap, p.xy).r, receiverDepth, depthNear, depthSpan,
        worldTexel, receiverLinear, blockerSum, blockerCount,
        closeBlockerSum, closeWeightSum
    );
    for (int i = 0; i < PCSS_SEARCH_TAPS; ++i) {
        vec2 uv = p.xy
            + vogelDiskSample(i, PCSS_SEARCH_TAPS, searchPhi) * searchRadius;
        if (!shadowUvValid(uv)) continue;
        float depth = texture(shadowMap, uv).r;
        pcssAccumulateBlocker(
            depth, receiverDepth, depthNear, depthSpan, worldTexel,
            receiverLinear, blockerSum, blockerCount,
            closeBlockerSum, closeWeightSum
        );
    }
    if (blockerCount == 0) return 1.0;

    // Stable blocker-depth estimate: closeness-weighted average. Falls back to
    // the plain average when no weight could be accumulated (should not happen
    // given blockerCount > 0, but kept defensive).
    float closeBlocker = closeWeightSum > 1e-6
        ? closeBlockerSum / closeWeightSum
        : blockerSum / float(blockerCount);
    if (!shadowDepthValid(closeBlocker)) return 1.0;

    // ------------------------------------------------------------------
    // Step 2: penumbra estimation.
    //
    // Depths are already consistent linear light-space distances
    // (depthNear + depth * depthSpan), so the gap converts directly to world
    // units. The penumbra is the geometric projection of the light source:
    // penumbra_world = gap_world * lightSize. A contacting caster (gap 0)
    // yields a zero penumbra and therefore a perfectly sharp edge -- automatic
    // contact hardening -- while an elevated caster softens in proportion to
    // its gap.
    // ------------------------------------------------------------------
    float blockerLinear = depthNear + closeBlocker * depthSpan;
    float penumbraWorld = 0.0;
    if (receiverLinear > blockerLinear && blockerLinear > 0.0) {
        // Geometric projection of the light source: penumbra = gap * (lightSize
        // / blockerDistance). Dividing by the blocker's distance from the light
        // converts the authored light-size factor into an effective angular
        // size, which is what keeps contact shadows sharp for a directional
        // (effectively infinite-distance) light while letting elevated casters
        // soften in proportion to their gap.
        penumbraWorld = (receiverLinear - blockerLinear)
            * max(u_PCSSLightSize, 0.0) / blockerLinear;
    }
    if (!(penumbraWorld >= 0.0) || penumbraWorld > 1.0e30) {
        penumbraWorld = 0.0;
    }

    // World-space penumbra -> shadow texels. The filter may never outgrow the
    // region the blocker search covered (an unanchored filter reads as a
    // blurry blob), and is never narrower than one texel so a contact shadow
    // still resolves its edge instead of stair-stepping.
    float radiusTexels = PCSS_MIN_FILTER_RADIUS_TEXELS;
    if (worldTexel > 1e-5) {
        radiusTexels = penumbraWorld / worldTexel;
    }
    if (!(radiusTexels >= 0.0) || radiusTexels > 1.0e30) {
        radiusTexels = PCSS_MIN_FILTER_RADIUS_TEXELS;
    }
    float maxRadiusTexels = min(
        PCSS_MAX_FILTER_RADIUS_TEXELS,
        PCSS_SEARCH_RADIUS_TEXELS * 0.9
    );
    maxRadiusTexels = max(maxRadiusTexels, PCSS_MIN_FILTER_RADIUS_TEXELS);
    radiusTexels = clamp(
        radiusTexels,
        PCSS_MIN_FILTER_RADIUS_TEXELS,
        maxRadiusTexels
    );
    float radius = radiusTexels * texel;

    // ------------------------------------------------------------------
    // Step 3: variable-radius PCF over the estimated penumbra.
    //
    // A Vogel golden-angle disk gives well-distributed samples; the tap count
    // scales with the penumbra footprint so taps-per-texel stays roughly
    // constant (a fixed budget spread over a wide penumbra bands). A Gaussian
    // radial falloff decays smoothly to zero at the disk rim, removing the
    // hard rim / contour rings of a box or polynomial kernel. The filter phase
    // is decorrelated from the search phase so search and filter errors do not
    // Box (unweighted) average over the Vogel disk. With unweighted taps the
    // visibility is quantized to ``k / tapCount`` levels, so the configured
    // sample count stays meaningful: a single sample is binary, while more
    // samples resolve more distinct penumbra levels (more partial coverage).
    // The tap budget scales with the penumbra footprint so wide penumbrae stay
    // adequately sampled at high sample counts.
    int tapCount = 1;
    if (samples > 1) {
        float sampleScale = float(samples) / 16.0;
        int footprintTaps = int(radiusTexels * radiusTexels * 0.35 * sampleScale);
        int ceiling = min(int(PCSS_MAX_FILTER_TAPS), samples * 8);
        tapCount = clamp(footprintTaps, samples, ceiling);
    }
    float filterPhi = searchPhi + PCSS_GOLDEN_ANGLE;
    float lit = 0.0;
    float weightSum = 0.0;
    for (int i = 0; i < PCSS_MAX_FILTER_TAPS; ++i) {
        if (i >= tapCount) break;
        vec2 offset = vec2(0.0);
        if (tapCount > 1) {
            offset = vogelDiskSample(i, tapCount, filterPhi) * radius;
        }
        vec2 uv = p.xy + offset;
        if (!shadowUvValid(uv)) continue;
        float depth = texture(shadowMap, uv).r;
        if (!shadowDepthValid(depth)) continue;
        lit += ((receiverDepth > depth) ? 0.0 : 1.0);
        weightSum += 1.0;
    }
    if (weightSum <= 1e-6) {
        float centerDepth = texture(shadowMap, p.xy).r;
        if (!shadowDepthValid(centerDepth)) return 1.0;
        return (receiverDepth > centerDepth) ? 0.0 : 1.0;
    }
    return clamp(lit / max(weightSum, 1e-6), 0.0, 1.0);
}

int cascadeFilterMode(int index) {
    if (index <= 0) return int(u_CascadeFilterModes.x + 0.5);
    if (index == 1) return int(u_CascadeFilterModes.y + 0.5);
    if (index == 2) return int(u_CascadeFilterModes.z + 0.5);
    return int(u_CascadeFilterModes.w + 0.5);
}

float sampleCascade(
    sampler2D shadowMap, mat4 shadowMatrix, float texel,
    vec3 worldPosition, float bias, int cascadeIndex, int filterMode
) {
    vec4 lp = shadowMatrix * vec4(worldPosition, 1.0);
    vec3 p = lp.xyz / lp.w;
    p = p * 0.5 + 0.5;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 ||
        p.z < 0.0 || p.z > 1.0) return 1.0;
    if (filterMode == 0) return hardShadow(shadowMap, p, bias);
    if (filterMode == 1) return pcfShadow(shadowMap, p, texel, bias);
    return pcssShadow(shadowMap, p, texel, bias, cascadeIndex);
}

float cascadeVisibility(int index, vec3 worldPosition, float bias) {
    int filterMode = cascadeFilterMode(index);
    if (index == 0)
        return sampleCascade(u_ShadowMap0, u_ShadowMatrix0, u_CascadeTexel.x, worldPosition, bias, 0, filterMode);
    if (index == 1)
        return sampleCascade(u_ShadowMap1, u_ShadowMatrix1, u_CascadeTexel.y, worldPosition, bias, 1, filterMode);
    if (index == 2)
        return sampleCascade(u_ShadowMap2, u_ShadowMatrix2, u_CascadeTexel.z, worldPosition, bias, 2, filterMode);
    return sampleCascade(u_ShadowMap3, u_ShadowMatrix3, u_CascadeTexel.w, worldPosition, bias, 3, filterMode);
}

float directionalBias(int index, float ndl) {
    float scale = cascadeBiasScale(index);
    float base = u_ShadowBias * scale;
    return max(base * (1.0 - ndl), base * 0.3333);
}

float shadowVisibility(vec3 worldPosition, vec3 normal) {
    g_CascadeIndex = 0;
    g_CascadeBlend = 0.0;
    if (u_ShadowEnabled == 0 || u_ReceiveShadow == 0) return 1.0;
    float depth = dot(worldPosition - u_CameraPosition, u_CameraForward);
    int count = max(u_CascadeCount, 1);
    int index = 0;
    if (count > 1 && depth > u_CascadeSplits.x) index = 1;
    if (count > 2 && depth > u_CascadeSplits.y) index = 2;
    if (count > 3 && depth > u_CascadeSplits.z) index = 3;
    if (index >= count) return 1.0;
    g_CascadeIndex = index;
    vec3 wp = worldPosition + normal * (u_ShadowNormalOffset * cascadeNormalOffsetScale(index));
    float ndl = max(dot(normal, normalize(-u_DirectionalDirection)), 0.0);
    float visibility = cascadeVisibility(index, wp, directionalBias(index, ndl));
    if (index + 1 < count && u_CascadeBlend > 0.0) {
        float boundary = (index == 0) ? u_CascadeSplits.x
                       : (index == 1 ? u_CascadeSplits.y : u_CascadeSplits.z);
        float start = boundary * (1.0 - u_CascadeBlend);
        if (depth > start) {
            float t = clamp((depth - start) / max(boundary - start, 1e-4), 0.0, 1.0);
            int nextIndex = index + 1;
            vec3 nextWp = worldPosition + normal * (
                u_ShadowNormalOffset * cascadeNormalOffsetScale(nextIndex)
            );
            float nextBias = directionalBias(nextIndex, ndl);
            visibility = mix(visibility, cascadeVisibility(nextIndex, nextWp, nextBias), t);
            g_CascadeBlend = t;
        }
    }
    return visibility;
}

float shadowFactor(vec3 worldPosition, vec3 normal) {
    return mix(0.25, 1.0, shadowVisibility(worldPosition, normal));
}

vec3 cascadeDebugColor(int index) {
    if (index == 0) return vec3(1.0, 0.25, 0.25);
    if (index == 1) return vec3(0.25, 1.0, 0.35);
    if (index == 2) return vec3(0.25, 0.45, 1.0);
    return vec3(1.0, 0.95, 0.25);
}
void main() {
    vec3 n=normalize(v_Normal);
    vec3 v=normalize(u_CameraPosition-v_WorldPosition);
    vec2 surfaceUV=pomDisplace(v_UV,v);
    vec3 albedo=u_BaseColor.rgb;
    vec3 result=u_AmbientColor*albedo;
    vec3 dl=normalize(-u_DirectionalDirection);
    float shadow=shadowFactor(v_WorldPosition,n);
    if (u_ShadowDebug == 1) { out_Color=vec4(cascadeDebugColor(g_CascadeIndex),1.0); return; }
    if (u_ShadowDebug == 2) { out_Color=vec4(vec3(shadow),1.0); return; }
    if (u_ShadowDebug == 3) { out_Color=vec4(vec3(g_CascadeBlend),1.0); return; }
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

# Deferred direct-lighting resolve. Reuses the PBR + shadow helper functions
# from PBR_FRAGMENT (everything before its main()) on the SurfaceData G-buffer.
# This is the deferred replacement for the old forward lighting path: it
# evaluates the directional light plus arrays of point and spot lights.
_PBR_FRAGMENT_PRELUDE = PBR_FRAGMENT.split("void main() {", 1)[0]

DEFERRED_MAX_POINT_LIGHTS = 32
DEFERRED_MAX_SPOT_LIGHTS = 16

DEFERRED_LIGHT_VERTEX = """#version 450 core
out vec2 v_UV;
void main() {
    vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
    gl_Position = vec4(p, 0.0, 1.0);
    v_UV = p * 0.5 + 0.5;
}
"""

DEFERRED_LIGHT_FRAGMENT = _PBR_FRAGMENT_PRELUDE + """
uniform sampler2D u_GBufferDepth;
uniform sampler2D u_GBufferNormal;
uniform sampler2D u_GBufferBaseColor;
uniform sampler2D u_GBufferMaterial;
uniform sampler2D u_GBufferEmission;
uniform mat4 u_InvProjection;
uniform mat4 u_InvView;
uniform int u_PointLightCount;
uniform int u_SpotLightCount;
uniform vec4 u_PointPosRadius[32];
uniform vec4 u_PointColorIntensity[32];
uniform vec4 u_SpotPosRadius[16];
uniform vec4 u_SpotDirInnerCos[16];
uniform vec4 u_SpotColorIntensity[16];
uniform vec4 u_SpotOuterCosArr[16];
uniform int u_PointShadowLightIndex;
uniform float u_PointShadowBias;
uniform float u_PointShadowNormalOffset;
uniform mat4 u_PointShadowMatrix0;
uniform mat4 u_PointShadowMatrix1;
uniform mat4 u_PointShadowMatrix2;
uniform mat4 u_PointShadowMatrix3;
uniform mat4 u_PointShadowMatrix4;
uniform mat4 u_PointShadowMatrix5;
uniform sampler2D u_PointShadow0;
uniform sampler2D u_PointShadow1;
uniform sampler2D u_PointShadow2;
uniform sampler2D u_PointShadow3;
uniform sampler2D u_PointShadow4;
uniform sampler2D u_PointShadow5;
uniform int u_SpotShadowLightIndex0;
uniform int u_SpotShadowLightIndex1;
uniform int u_SpotShadowLightIndex2;
uniform int u_SpotShadowLightIndex3;
uniform mat4 u_SpotShadowMatrix0;
uniform mat4 u_SpotShadowMatrix1;
uniform mat4 u_SpotShadowMatrix2;
uniform mat4 u_SpotShadowMatrix3;
uniform sampler2D u_SpotShadow0;
uniform sampler2D u_SpotShadow1;
uniform sampler2D u_SpotShadow2;
uniform sampler2D u_SpotShadow3;
uniform float u_SpotShadowBias;
uniform float u_SpotShadowNormalOffset;
uniform float u_SpotShadowTexel;

float sampleSpotShadow(
    sampler2D shadowMap, mat4 shadowMatrix, vec3 world_pos, vec3 normal, float bias
) {
    vec3 wp = world_pos + normal * u_SpotShadowNormalOffset;
    vec4 lp = shadowMatrix * vec4(wp, 1.0);
    if (lp.w <= 1e-6) return 1.0;
    vec3 p = lp.xyz / lp.w;
    p = p * 0.5 + 0.5;
    if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0 ||
        p.z < 0.0 || p.z > 1.0) return 1.0;
    if (u_FilterMode == 0) return hardShadow(shadowMap, p, bias);
    return pcfShadow(shadowMap, p, u_SpotShadowTexel, bias);
}

float pointShadowFactor(vec3 world_pos, vec3 normal, vec3 light_pos) {
    vec3 sample_pos = world_pos + normal * u_PointShadowNormalOffset;
    vec3 d = sample_pos - light_pos;
    vec3 ad = abs(d);
    int face;
    if (ad.x >= ad.y && ad.x >= ad.z) {
        face = d.x >= 0.0 ? 0 : 1;
    } else if (ad.y >= ad.z) {
        face = d.y >= 0.0 ? 2 : 3;
    } else {
        face = d.z >= 0.0 ? 4 : 5;
    }
    mat4 m;
    if (face == 0) m = u_PointShadowMatrix0;
    else if (face == 1) m = u_PointShadowMatrix1;
    else if (face == 2) m = u_PointShadowMatrix2;
    else if (face == 3) m = u_PointShadowMatrix3;
    else if (face == 4) m = u_PointShadowMatrix4;
    else m = u_PointShadowMatrix5;
    vec4 clip = m * vec4(sample_pos, 1.0);
    vec3 ndc = clip.xyz / max(abs(clip.w), 1e-6);
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return 1.0;
    }
    float receiver = ndc.z * 0.5 + 0.5;
    float stored;
    if (face == 0) stored = texture(u_PointShadow0, uv).r;
    else if (face == 1) stored = texture(u_PointShadow1, uv).r;
    else if (face == 2) stored = texture(u_PointShadow2, uv).r;
    else if (face == 3) stored = texture(u_PointShadow3, uv).r;
    else if (face == 4) stored = texture(u_PointShadow4, uv).r;
    else stored = texture(u_PointShadow5, uv).r;
    return (receiver - u_PointShadowBias > stored) ? 0.0 : 1.0;
}

void main() {
    vec2 uv = v_UV;
    float depth = texture(u_GBufferDepth, uv).r;
    if (depth <= 0.0 || depth >= 1.0) {
        out_Color = vec4(backgroundEvaluate(uv, u_InvProjection, u_InvView), 1.0);
        return;
    }
    // Reconstruct world position from the G-buffer depth.
    vec4 ndc = vec4(uv * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    vec4 view4 = u_InvProjection * ndc;
    vec3 view_pos = view4.xyz / max(abs(view4.w), 1e-6);
    vec4 world4 = u_InvView * vec4(view_pos, 1.0);
    vec3 world_pos = world4.xyz / max(abs(world4.w), 1e-6);

    vec3 raw_n = texture(u_GBufferNormal, uv).rgb * 2.0 - 1.0;
    if (dot(raw_n, raw_n) < 1e-6) {
        out_Color = vec4(backgroundEvaluate(uv, u_InvProjection, u_InvView), 1.0);
        return;
    }
    vec3 n = normalize(raw_n);
    vec3 albedo = texture(u_GBufferBaseColor, uv).rgb;
    vec4 mat = texture(u_GBufferMaterial, uv);
    float metallic = clamp(mat.r, 0.0, 1.0);
    float roughness = clamp(mat.g, 0.0, 1.0);
    float flags = mat.a;
    bool is_unlit = mod(floor(flags), 2.0) > 0.5;
    bool receives_shadow = mod(floor(flags / 2.0), 2.0) > 0.5;
    vec3 emission = texture(u_GBufferEmission, uv).rgb;

    if (is_unlit) {
        out_Color = vec4(albedo + emission, 1.0);
        return;
    }

    vec3 v = normalize(u_CameraPosition - world_pos);
    vec3 dl = normalize(-u_DirectionalDirection);
    float shadow = 1.0;
    if (receives_shadow && u_ShadowEnabled == 1) {
        shadow = shadowFactor(world_pos, n);
    }
    if (u_ShadowDebug == 1) { out_Color = vec4(cascadeDebugColor(g_CascadeIndex), 1.0); return; }
    if (u_ShadowDebug == 2) { out_Color = vec4(vec3(shadow), 1.0); return; }
    if (u_ShadowDebug == 3) { out_Color = vec4(vec3(g_CascadeBlend), 1.0); return; }

    vec3 result = u_AmbientColor * albedo;
    result += pbr(n, v, dl, u_DirectionalColor * u_DirectionalIntensity, albedo, metallic, roughness) * shadow;

    // Point lights (physical inverse-square core with a smooth radius window).
    for (int i = 0; i < u_PointLightCount; ++i) {
        vec4 posr = u_PointPosRadius[i];
        vec3 pl = posr.xyz - world_pos;
        float d2 = dot(pl, pl);
        float radius = max(posr.w, 1e-4);
        if (d2 < radius * radius) {
            float d = sqrt(max(d2, 1e-8));
            vec3 l = pl / d;
            float window = pow(clamp(1.0 - d / radius, 0.0, 1.0), 2.0);
            float atten = window / max(d2, 0.01);
            vec4 ci = u_PointColorIntensity[i];
            float point_visibility = 1.0;
            if (i == u_PointShadowLightIndex) {
                point_visibility = pointShadowFactor(world_pos, n, posr.xyz);
            }
            result += pbr(n, v, l, ci.rgb * ci.a * atten, albedo, metallic, roughness) * point_visibility;
        }
    }

    // Spot lights (same attenuation with a smooth cone window).
    for (int i = 0; i < u_SpotLightCount; ++i) {
        vec4 posr = u_SpotPosRadius[i];
        vec3 sl = posr.xyz - world_pos;
        float d2 = dot(sl, sl);
        float radius = max(posr.w, 1e-4);
        if (d2 < radius * radius) {
            float d = sqrt(max(d2, 1e-8));
            vec3 l = sl / d;
            vec4 dirinner = u_SpotDirInnerCos[i];
            float inner_cos = dirinner.w;
            float outer_cos = u_SpotOuterCosArr[i].x;
            float spot = clamp(
                (dot(l, normalize(-dirinner.xyz)) - outer_cos)
                / max(inner_cos - outer_cos, 1e-4), 0.0, 1.0
            );
            if (spot > 0.0) {
                float window = pow(clamp(1.0 - d / radius, 0.0, 1.0), 2.0);
                float atten = window / max(d2, 0.01);
                vec4 ci = u_SpotColorIntensity[i];
                float spot_visibility = 1.0;
                float spot_bias = max(
                    u_SpotShadowBias * (1.0 - max(dot(n, l), 0.0)),
                    u_SpotShadowBias * 0.3333
                );
                if (i == u_SpotShadowLightIndex0) {
                    spot_visibility = sampleSpotShadow(u_SpotShadow0, u_SpotShadowMatrix0, world_pos, n, spot_bias);
                } else if (i == u_SpotShadowLightIndex1) {
                    spot_visibility = sampleSpotShadow(u_SpotShadow1, u_SpotShadowMatrix1, world_pos, n, spot_bias);
                } else if (i == u_SpotShadowLightIndex2) {
                    spot_visibility = sampleSpotShadow(u_SpotShadow2, u_SpotShadowMatrix2, world_pos, n, spot_bias);
                } else if (i == u_SpotShadowLightIndex3) {
                    spot_visibility = sampleSpotShadow(u_SpotShadow3, u_SpotShadowMatrix3, world_pos, n, spot_bias);
                }
                result += pbr(n, v, l, ci.rgb * ci.a * atten * spot, albedo, metallic, roughness) * spot_visibility;
            }
        }
    }

    result += emission;
    out_Color = vec4(result, 1.0);
}
"""

BATCHED_SURFACE_VERTEX = """#version 450 core
in vec3 position;
in vec3 normal;
in vec2 uv0;
in vec4 base_color;
in vec3 emissive;
in vec4 params;
uniform mat4 u_ViewProjection;
out vec3 v_Normal;
out vec2 v_UV;
flat out vec4 v_BaseColor;
flat out vec3 v_Emissive;
flat out vec4 v_Params;
void main() {
    gl_Position = u_ViewProjection * vec4(position, 1.0);
    v_Normal = normalize(normal);
    v_UV = uv0;
    v_BaseColor = base_color;
    v_Emissive = emissive;
    v_Params = params;
}
"""

BATCHED_SURFACE_FRAGMENT = """#version 450 core
in vec3 v_Normal;
in vec2 v_UV;
flat in vec4 v_BaseColor;
flat in vec3 v_Emissive;
flat in vec4 v_Params;
layout(location=0) out vec4 out_DepthColor;
layout(location=1) out vec4 out_Normal;
layout(location=2) out vec4 out_BaseColor;
layout(location=3) out vec4 out_Material;
layout(location=4) out vec4 out_Emission;
layout(location=5) out vec4 out_Identity;
void main() {
    out_DepthColor = vec4(0.0);
    out_Normal = vec4(normalize(v_Normal) * 0.5 + 0.5, 1.0);
    out_BaseColor = v_BaseColor;
    out_Material = vec4(v_Params.x, v_Params.y, 1.0, v_Params.z);
    out_Emission = vec4(v_Emissive, 1.0);
    out_Identity = vec4(v_Params.w, 0.0, 0.0, 1.0);
}
"""

SKINNED_SHADOW_VERTEX = """
#version 450 core
in vec3 position;
in vec3 normal;
in vec2 uv0;
in vec4 boneIndices;
in vec4 boneWeights;
uniform mat4 u_Model;
uniform mat4 u_LightViewProjection;
uniform mat4 u_SkinPalette[64];
void main() {
    int b0 = int(boneIndices.x + 0.5);
    int b1 = int(boneIndices.y + 0.5);
    int b2 = int(boneIndices.z + 0.5);
    int b3 = int(boneIndices.w + 0.5);
    mat4 skin =
        u_SkinPalette[b0]*boneWeights.x +
        u_SkinPalette[b1]*boneWeights.y +
        u_SkinPalette[b2]*boneWeights.z +
        u_SkinPalette[b3]*boneWeights.w;
    mat4 world_transform = u_Model * skin;
    gl_Position = u_LightViewProjection * world_transform * vec4(position, 1.0);
}
"""

INSTANCED_SURFACE_VERTEX = """#version 450 core
in vec3 position;
in vec3 normal;
in vec2 uv0;
in vec4 instance_row0;
in vec4 instance_row1;
in vec4 instance_row2;
in vec4 instance_row3;
uniform mat4 u_ViewProjection;
out vec3 v_Normal;
out vec2 v_UV;
void main() {
    mat4 model = mat4(instance_row0, instance_row1, instance_row2, instance_row3);
    vec4 world = model * vec4(position, 1.0);
    v_Normal = normalize(transpose(inverse(mat3(model))) * normal);
    v_UV = uv0;
    gl_Position = u_ViewProjection * world;
}
"""

INSTANCED_SURFACE_FRAGMENT = """#version 450 core
in vec3 v_Normal;
in vec2 v_UV;
uniform vec4 u_BaseColor;
uniform vec3 u_Emissive;
uniform vec4 u_Params;
layout(location=0) out vec4 out_DepthColor;
layout(location=1) out vec4 out_Normal;
layout(location=2) out vec4 out_BaseColor;
layout(location=3) out vec4 out_Material;
layout(location=4) out vec4 out_Emission;
layout(location=5) out vec4 out_Identity;
void main() {
    out_DepthColor = vec4(0.0);
    out_Normal = vec4(normalize(v_Normal) * 0.5 + 0.5, 1.0);
    out_BaseColor = u_BaseColor;
    out_Material = vec4(u_Params.x, u_Params.y, 1.0, u_Params.z);
    out_Emission = vec4(u_Emissive, 1.0);
    out_Identity = vec4(0.0);
}
"""

INSTANCED_SHADOW_VERTEX = """#version 450 core
in vec3 position;
in vec4 instance_row0;
in vec4 instance_row1;
in vec4 instance_row2;
in vec4 instance_row3;
uniform mat4 u_LightViewProjection;
void main() {
    mat4 model = mat4(instance_row0, instance_row1, instance_row2, instance_row3);
    gl_Position = u_LightViewProjection * model * vec4(position, 1.0);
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
in vec4 boneIndices;
in vec4 boneWeights;
uniform mat4 u_Model;
uniform mat4 u_ViewProjection;
uniform mat4 u_SkinPalette[64];
out vec3 v_WorldPosition;
out vec3 v_Normal;
out vec2 v_UV;
void main() {
    int b0 = int(boneIndices.x + 0.5);
    int b1 = int(boneIndices.y + 0.5);
    int b2 = int(boneIndices.z + 0.5);
    int b3 = int(boneIndices.w + 0.5);
    mat4 skin =
        u_SkinPalette[b0]*boneWeights.x +
        u_SkinPalette[b1]*boneWeights.y +
        u_SkinPalette[b2]*boneWeights.z +
        u_SkinPalette[b3]*boneWeights.w;
    vec4 skinned=skin*vec4(position,1.0);
    mat4 world_transform=u_Model*skin;
    vec4 world=world_transform*vec4(position,1.0);
    v_WorldPosition=world.xyz;
    v_Normal=normalize(transpose(inverse(mat3(world_transform)))*normal);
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

SHADOW_STATIC_VERTEX = """
#version 450 core
in vec3 position;
uniform mat4 u_LightViewProjection;
void main() {
    gl_Position=u_LightViewProjection*vec4(position,1.0);
}
"""

SHADOW_FRAGMENT = """
#version 450 core
layout(location=0) out vec4 out_Color;
void main() { out_Color=vec4(gl_FragCoord.z,0.0,0.0,1.0); }
"""


@dataclass(slots=True)
class SSRTSettings:
    """Global SSRT traversal configuration shared by GI, AO, SSR, and refraction.

    Effect targets render at full active render resolution by default
    (``resolution_scale = 1.0``).
    """

    enabled: bool = True
    quality: str = "high"
    resolution_scale: float = 1.0
    max_steps: int = 64
    max_distance: float = 100.0
    start_bias: float = 0.001
    hit_thickness: float = 0.30
    refinement_steps: int = 4
    hierarchy_mip_bias: float = 0.0
    jitter_strength: float = 0.5
    roughness_budget_multiplier: float = 1.0
    # Sampling noise mode:
    #   "static" - per-pixel ray pattern is fixed (no temporal shimmer).
    #   "random" - ray pattern is re-randomized every frame (temporal noise).
    noise_mode: str = "static"

    def noise_is_random(self) -> bool:
        """True when the per-frame noise randomization mode is active."""
        return str(self.noise_mode or "").strip().lower() == "random"


@dataclass(slots=True)
class GISettings:
    """Effect-specific GI interpretation settings."""

    enabled: bool = True
    intensity: float = 1.0
    max_distance: float = 40.0
    sample_count: int = 8
    hemisphere_bias: float = 0.0
    indirect_multiplier: float = 1.0


@dataclass(slots=True)
class AOSettings:
    """Effect-specific AO interpretation settings."""

    enabled: bool = True
    radius: float = 0.5
    strength: float = 1.0
    distance_weighting: bool = True
    sample_count: int = 4


@dataclass(slots=True)
class SSRSettings:
    """Effect-specific SSR interpretation settings."""

    enabled: bool = True
    roughness_threshold: float = 0.9
    confidence_threshold: float = 0.25
    edge_fade: float = 0.5
    max_distance: float = 50.0


@dataclass(slots=True)
class RefractionSettings:
    """Effect-specific refraction interpretation settings."""

    enabled: bool = True
    quality: str = "medium"
    max_distance: float = 50.0
    fallback_to_environment: bool = True
    # Read-only material/snapshot parameters bound as uniforms to the GPU
    # refraction pass. These are defaults; they are never used to mutate a
    # RendererMaterial and are never read as `material.roughness` inside
    # render_ssrt (preserving test_no_material_mutation_from_lighting).
    ior: float = 1.5
    thickness: float = 0.0
    absorption_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    absorption_distance: float = 1.0
    roughness: float = 0.0


@dataclass(slots=True)
class VolumetricSettings:
    """Quality and behavior settings for the volumetric system."""

    enabled: bool = True
    quality: str = "medium"
    froxel_width: int = 64
    froxel_height: int = 64
    froxel_depth_slices: int = 32
    near_distance: float = 0.1
    far_distance: float = 500.0
    depth_distribution: str = "logarithmic"
    max_integration_distance: float = 500.0
    integration_steps: int = 32
    scattering_enabled: bool = True
    shadow_enabled: bool = True
    density_injection_enabled: bool = True
    light_injection_enabled: bool = True


class PresentationMode(str, Enum):
    """Authoritative presentation diagnostic modes."""

    HDR_INPUT = "hdr_input"  # Present the existing HDR scene (default)
    CONSTANT_COLOR = "constant_color"  # Solid magenta frame
    PROCEDURAL_GRADIENT = "procedural_gradient"  # Fullscreen procedural gradient


class DebugView(str, Enum):
    """Centralized debug-view selection."""

    NONE = "none"
    NORMALS = "normals"
    DEPTH = "depth"
    HDR_LIGHTING = "hdr_lighting"
    VOLUMETRIC_DENSITY = "volumetric_density"
    SHADOW_VISIBILITY = "shadow_visibility"
    SHADOW_CASCADE_INDEX = "shadow_cascade_index"
    SHADOW_COVERAGE = "shadow_coverage"
    SHADOW_TRANSITION = "shadow_transition"
    # Page 1 SSRT views.
    AO_VISIBILITY = "ao_visibility"
    AO_OCCLUSION = "ao_occlusion"
    GI_INDIRECT_RADIANCE = "gi_indirect_radiance"
    GI_HIT_CONFIDENCE = "gi_hit_confidence"
    SSR_REFLECTION_RADIANCE = "ssr_reflection_radiance"
    SSR_HIT_CONFIDENCE = "ssr_hit_confidence"
    REFRACTION_RADIANCE = "refraction_radiance"
    OPAQUE_HDR = "opaque_hdr"
    NET_SSRT_CONTRIBUTION = "net_ssrt_contribution"
    # Page 2 SSRT views.
    DIRECT_RADIANCE_SNAPSHOT = "direct_radiance_snapshot"
    SSRT_OCCLUDER_DEPTH = "ssrt_occluder_depth"
    HI_Z_MIP_0 = "hi_z_mip_0"
    HI_Z_MIP_ACTIVE = "hi_z_mip_active"
    WORLD_NORMALS = "world_normals"
    MATERIAL = "material"
    DEPTH_DELTA = "depth_delta"
    COMBINED_CONFIDENCE = "combined_confidence"
    TRAVERSAL_DIAGNOSTICS = "traversal_diagnostics"


class TriangleDebugMode(str, Enum):
    """Triangle visualization modes."""

    NONE = "none"
    ID_COLORS = "id_colors"
    WIREFRAME = "wireframe"
    ID_COLORS_WITH_EDGES = "id_colors_with_edges"
    BACKFACE_HIGHLIGHT = "backface_highlight"
    XRAY = "xray"


@dataclass(slots=True)
class PresentationSettings:
    """Presentation and final composition settings."""

    mode: PresentationMode = PresentationMode.HDR_INPUT
    constant_color: tuple[float, float, float, float] = (1.0, 0.0, 1.0, 1.0)
    exposure: float = 1.0
    exposure_compensation: float = 0.0
    tone_mapping_enabled: bool = True
    gamma_correction: bool = True
    debug_view: DebugView = DebugView.NONE
    triangle_debug: TriangleDebugMode = TriangleDebugMode.NONE
    triangle_edge_thickness: float = 1.0
    backface_highlight: bool = False
    xray_enabled: bool = False
    debug_overlay_enabled: bool = False
    ui_enabled: bool = True


@dataclass(slots=True)
class RendererSettings:
    quality: str = "high"
    shadow_resolution: int = 1024
    shadow: ShadowSettings | None = None
    exposure: float = 1.0
    fxaa_enabled: bool = True
    fxaa_quality: int = 1
    ambient_color: tuple[float, float, float] = (0.025, 0.025, 0.025)
    environment_intensity: float = 0.15
    geaa_quality: str = "medium"
    displacement_enabled: bool = True
    ssrt: SSRTSettings = None
    gi: GISettings = None
    ao: AOSettings = None
    ssr: SSRSettings = None
    refraction: RefractionSettings = None
    volumetric: VolumetricSettings = None
    presentation: PresentationSettings = None

    def __post_init__(self) -> None:
        if self.shadow is None:
            self.shadow = ShadowSettings(resolution=self.shadow_resolution)
        # Legacy field reflects the primary (cascade 0) shadow target size.
        self.shadow_resolution = self.shadow.effective_resolutions()[0]
        if self.ssrt is None:
            self.ssrt = SSRTSettings()
        if self.gi is None:
            self.gi = GISettings()
        if self.ao is None:
            self.ao = AOSettings()
        if self.ssr is None:
            self.ssr = SSRSettings()
        if self.refraction is None:
            self.refraction = RefractionSettings()
        if self.volumetric is None:
            self.volumetric = VolumetricSettings()
        if self.presentation is None:
            self.presentation = PresentationSettings()


@dataclass(slots=True)
class RendererDiagnostics:
    submitted_instances: int = 0
    visible_instances: int = 0
    batches: int = 0
    draw_submissions: int = 0
    active_shader_variants: int = 0
    active_lights: int = 0
    shadow_allocations: int = 0
    shadow_cascades: int = 0
    shadow_cascade_splits: tuple[float, ...] = ()
    shadow_cascade_resolutions: tuple[int, ...] = ()
    shadow_filter_mode: str = "hard"
    shadow_memory_bytes: int = 0
    shadow_draw_calls: int = 0
    frame_passes: int = 0
    hiz_mip_count: int = 0
    hiz_build_count: int = 0
    hiz_query_count: int = 0
    frustum_culled: int = 0
    geaa_edge_pixels: int = 0
    ssrt_coarse_tests: int = 0
    ssrt_fine_tests: int = 0
    ssrt_candidate_hits: int = 0
    ssrt_confirmed_hits: int = 0
    ssrt_misses: int = 0
    ssrt_hierarchy_skips: int = 0
    ssrt_pass_count: int = 0
    volumetric_active_sources: int = 0
    volumetric_froxel_count: int = 0
    volumetric_density_injection_passes: int = 0
    volumetric_light_injection_passes: int = 0
    volumetric_integration_passes: int = 0
    volumetric_composition_passes: int = 0
    particle_active_emitters: int = 0
    particle_active_particles: int = 0
    particle_simulation_dispatches: int = 0
    particle_billboard_draws: int = 0
    particle_density_injection_dispatches: int = 0
    presentation_mode: str = "hdr_input"
    debug_view: str = "none"
    triangle_debug_mode: str = "none"
    debug_overlay_enabled: bool = False
    ui_enabled: bool = True
    frame_time_ms: float = 0.0
    fps: float = 0.0
    draw_calls: int = 0
    triangle_count: int = 0

    def reset(self) -> None:
        self.submitted_instances = 0
        self.visible_instances = 0
        self.batches = 0
        self.draw_submissions = 0
        self.active_shader_variants = 0
        self.active_lights = 0
        self.shadow_allocations = 0
        self.shadow_cascades = 0
        self.shadow_cascade_splits = ()
        self.shadow_cascade_resolutions = ()
        self.shadow_filter_mode = "hard"
        self.shadow_memory_bytes = 0
        self.shadow_draw_calls = 0
        self.frame_passes = 0
        self.hiz_mip_count = 0
        self.hiz_build_count = 0
        self.hiz_query_count = 0
        self.frustum_culled = 0
        self.geaa_edge_pixels = 0
        self.ssrt_coarse_tests = 0
        self.ssrt_fine_tests = 0
        self.ssrt_candidate_hits = 0
        self.ssrt_confirmed_hits = 0
        self.ssrt_misses = 0
        self.ssrt_hierarchy_skips = 0
        self.ssrt_pass_count = 0
        self.volumetric_active_sources = 0
        self.volumetric_froxel_count = 0
        self.volumetric_density_injection_passes = 0
        self.volumetric_light_injection_passes = 0
        self.volumetric_integration_passes = 0
        self.volumetric_composition_passes = 0
        self.particle_active_emitters = 0
        self.particle_active_particles = 0
        self.particle_simulation_dispatches = 0
        self.particle_billboard_draws = 0
        self.particle_density_injection_dispatches = 0
        self.presentation_mode = "hdr_input"
        self.debug_view = "none"
        self.triangle_debug_mode = "none"
        self.debug_overlay_enabled = False
        self.ui_enabled = True
        self.frame_time_ms = 0.0
        self.fps = 0.0
        self.draw_calls = 0
        self.triangle_count = 0

    def snapshot(self) -> dict[str, object]:
        return {
            "submitted_instances": self.submitted_instances,
            "visible_instances": self.visible_instances,
            "batches": self.batches,
            "draw_submissions": self.draw_submissions,
            "active_shader_variants": self.active_shader_variants,
            "active_lights": self.active_lights,
            "shadow_allocations": self.shadow_allocations,
            "shadow_cascades": self.shadow_cascades,
            "shadow_cascade_splits": self.shadow_cascade_splits,
            "shadow_cascade_resolutions": self.shadow_cascade_resolutions,
            "shadow_filter_mode": self.shadow_filter_mode,
            "shadow_memory_bytes": self.shadow_memory_bytes,
            "shadow_draw_calls": self.shadow_draw_calls,
            "frame_passes": self.frame_passes,
            "hiz_mip_count": self.hiz_mip_count,
            "hiz_build_count": self.hiz_build_count,
            "hiz_query_count": self.hiz_query_count,
            "frustum_culled": self.frustum_culled,
            "geaa_edge_pixels": self.geaa_edge_pixels,
            "ssrt_coarse_tests": self.ssrt_coarse_tests,
            "ssrt_fine_tests": self.ssrt_fine_tests,
            "ssrt_candidate_hits": self.ssrt_candidate_hits,
            "ssrt_confirmed_hits": self.ssrt_confirmed_hits,
            "ssrt_misses": self.ssrt_misses,
            "ssrt_hierarchy_skips": self.ssrt_hierarchy_skips,
            "ssrt_pass_count": self.ssrt_pass_count,
            "volumetric_active_sources": self.volumetric_active_sources,
            "volumetric_froxel_count": self.volumetric_froxel_count,
            "volumetric_density_injection_passes": self.volumetric_density_injection_passes,
            "volumetric_light_injection_passes": self.volumetric_light_injection_passes,
            "volumetric_integration_passes": self.volumetric_integration_passes,
            "volumetric_composition_passes": self.volumetric_composition_passes,
            "particle_active_emitters": self.particle_active_emitters,
            "particle_active_particles": self.particle_active_particles,
            "particle_simulation_dispatches": self.particle_simulation_dispatches,
            "particle_billboard_draws": self.particle_billboard_draws,
            "particle_density_injection_dispatches": self.particle_density_injection_dispatches,
            "presentation_mode": self.presentation_mode,
            "debug_view": self.debug_view,
            "triangle_debug_mode": self.triangle_debug_mode,
            "debug_overlay_enabled": self.debug_overlay_enabled,
            "ui_enabled": self.ui_enabled,
            "frame_time_ms": self.frame_time_ms,
            "fps": self.fps,
            "draw_calls": self.draw_calls,
            "triangle_count": self.triangle_count,
        }


class Renderer:
    def __init__(
        self,
        graphics,
        ecs,
        settings: RendererSettings | None = None,
        *,
        overlay_provider=None,
        overlay_context_provider=None,
    ) -> None:
        self.graphics = graphics
        self.ecs = ecs
        self.settings = settings if settings is not None else RendererSettings()
        self.background_pass = None
        self._environment_texture = None
        self._environment_color_cache = None
        if overlay_provider is None:
            # Core debug menus attach to Graphics when enabled (opt-in), so
            # the built-in renderer picks them up automatically.
            overlay_provider = getattr(graphics, "debug_menu", None)
        self.overlay_provider = overlay_provider
        self.overlay_context_provider = overlay_context_provider
        if self.overlay_provider is not None:
            binder = getattr(self.overlay_provider, "bind_renderer", None)
            if callable(binder):
                try:
                    binder(self)
                except Exception:
                    pass
        self.overlay_renderer = None
        self.last_overlay_submission = None
        self._overlay_last_time: float | None = None
        self._overlay_fps: float = 0.0
        self._overlay_frame_ms: float = 0.0
        self.scene = RenderScene()
        self.shadow_system = ShadowSystem(self.settings.shadow_resolution)
        self.shadow_manager = ShadowManager(self.settings.shadow)
        self.variant_cache = ShaderVariantCache()
        self.diagnostics = RendererDiagnostics()
        self.graph = RendererGraph()
        self.registrations: dict[object, dict] = {}
        self._mesh_cache: dict[tuple, object] = {}
        self._mesh_local_bounds: dict[object, tuple] = {}
        self._bounds_array: np.ndarray | None = None
        self._batched_surface_program = None
        self._instanced_surface_program = None
        self._instanced_shadow_program = None
        self._shadow_static_program = None
        self.instance_batches: dict[int, dict] = {}
        self._next_instance_batch_id = 1
        self._static_batch_mesh = None
        self._static_batch_index_count = 0
        self._static_batch_layout = None
        self._static_shadow_mesh = None
        self._static_shadow_index_count = 0
        self._static_shadow_layout = None
        self._static_shadow_chunks: list = []
        self._static_shadow_serial = 0
        self._batched_entities: set[object] = set()
        self._batched_instances: list = []
        self._static_batch_snapshots: np.ndarray | None = None
        self._static_instance_bounds: dict[int, tuple] = {}
        self._dynamic_entities: set[object] = set()
        self._static_batch_dirty = True
        self._programs: dict[object, object] = {}
        self._shadow_targets: list = []
        self._shadow_target = None
        self._point_shadow_targets: list = []
        self._point_shadow_matrices: list[np.ndarray] = []
        self._point_shadow_light_index: int = -1
        self._point_shadow_cache: dict[int, tuple] = {}
        self._spot_shadow_targets: list = []
        self._spot_shadow_matrices: list[np.ndarray] = []
        self._spot_shadow_light_indices: list[int] = []
        self._spot_shadow_cache: dict[int, tuple] = {}
        self._spot_shadow_resolution: int = 0
        self._point_shadow_resolution: int = 0
        self._cascade_matrices: list[np.ndarray] = []
        self._cascade_splits: tuple[float, ...] = ()
        self._cascade_resolutions: tuple[int, ...] = ()
        self._cascade_depth_ranges: list[tuple[float, float]] = []
        self._cascade_world_texels: list[float] = []
        self._shadow_memory_bytes = 0
        self._hdr_target = None
        self._hdr_scratch_target = None
        self._direct_radiance_snapshot_target = None
        self._copy_program = None
        self._hiz_copy_program = None
        self._surface_targets = None
        self._transmission_targets = None
        self._fullscreen_mesh = None
        self._post_program = None
        self._shadow_program = None
        self._hiz_targets = []
        self._debug_hiz_mip = 0
        self._frame_index = 0
        self._height_texture = None
        self._initialized = False
        # Coordinated resize state for size-dependent offscreen targets.
        init_metrics = getattr(self.graphics, "display_metrics", None)
        if init_metrics is not None:
            init_dw, init_dh = init_metrics.drawable_size
            init_rw, init_rh = init_metrics.render_size
        else:
            init_dw = init_rw = self.graphics.width
            init_dh = init_rh = self.graphics.height
        self._drawable_width = init_dw
        self._drawable_height = init_dh
        self._render_width = init_rw
        self._render_height = init_rh
        self._resize_generation = -1
        self._inv_screen_size = (
            1.0 / max(init_rw, 1),
            1.0 / max(init_rh, 1),
        )
        self._shadow_matrix = np.eye(4, dtype=np.float32)
        self.hiz = HiZPyramid(init_rw, init_rh)
        self.visibility = Visibility()
        # Reusable per-frame scratch buffers (avoid reallocating each frame).
        self._batch_cache: dict[tuple, list] = {}
        self._casters: list = []
        self._receivers: list = []
        self.geaa = GEAAConfig(GEAAQuality.MEDIUM if settings.geaa_quality != "off" else GEAAQuality.OFF)
        self.ssrt = SSRTTransport(self.graphics, self.hiz, settings.ssrt)
        self.ssrt_gi = SSRTGI(self.ssrt, settings.gi)
        self.ssrt_ao = SSRTAmbientOcclusion(self.ssrt, settings.ao)
        self.ssrt_ssr = SSRTReflections(self.ssrt, settings.ssr)
        self.ssrt_refraction = SSRTRefraction(self.ssrt, settings.refraction)
        self.ssrt_gpu = None
        self.volumetric_system = VolumetricSystem(self.graphics, settings.volumetric)
        self.particle_system = GPUParticleSystem(self.graphics, max_particles=2048)
        self.volumetric_passes = VolumetricPasses(
            self.graphics, self.volumetric_system, self.particle_system, settings.volumetric
        )
        self.presentation = None
        self.debug_views = None
        self.triangle_viz = None
        self.debug_overlay = DebugOverlay()
        self.ui_renderer = None

    def create_patch_mesh(self) -> object:
        return self.create_box_mesh(PrimitiveTopology.PATCHES)

    def register_entity(self, entity, mesh, material: RendererMaterial, *, skinned=False, skin_palette=None, cast_shadow=True, receive_shadow=True, bounds=None) -> None:
        if mesh not in self._mesh_local_bounds:
            getter = getattr(self.graphics, "mesh_bounds", None)
            if callable(getter):
                local = getter(mesh)
                if local is not None:
                    self._mesh_local_bounds[mesh] = local
        self.registrations[entity] = {
            "mesh": mesh,
            "material": material,
            "skinned": skinned,
            "skin_palette": skin_palette,
            "cast_shadow": cast_shadow,
            "receive_shadow": receive_shadow,
            "bounds": bounds,
        }
        self._static_batch_dirty = True

    def unregister_entity(self, entity) -> bool:
        removed = self.registrations.pop(entity, None) is not None
        if removed:
            self._batched_entities.discard(entity)
            self._dynamic_entities.discard(entity)
            self._static_batch_dirty = True
        return removed

    # ------------------------------------------------------------------ GPU instancing
    @staticmethod
    def _instance_matrix_data(transforms) -> np.ndarray:
        array = np.asarray(transforms, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.shape[-1] != 16:
            array = array.reshape(-1, 16)
        return np.ascontiguousarray(array, dtype=np.float32)

    def register_instance_batch(
        self,
        mesh,
        material: RendererMaterial,
        transforms,
        *,
        cast_shadow: bool = False,
        receive_shadow: bool = True,
    ) -> int:
        """Register a GPU-instanced batch of repeated mesh instances.

        One instanced draw renders all transforms for the shared mesh/material
        into the G-buffer and (optionally) the shadow cascades. Use for foliage,
        rocks, props and other repeated objects.
        """
        data = self._instance_matrix_data(transforms)
        count = int(data.shape[0])
        device = self.graphics.device
        buffer = device.create_buffer(
            BufferType.VERTEX,
            BufferUsage.DYNAMIC,
            max(1, data.nbytes),
            data=data.tobytes(),
        )
        batch_id = self._next_instance_batch_id
        self._next_instance_batch_id += 1
        self.instance_batches[batch_id] = {
            "mesh": mesh,
            "material": material,
            "buffer": buffer,
            "capacity": max(1, data.nbytes),
            "count": count,
            "cast_shadow": bool(cast_shadow),
            "receive_shadow": bool(receive_shadow),
        }
        return batch_id

    def update_instance_batch(self, batch_id: int, transforms) -> None:
        batch = self.instance_batches.get(int(batch_id))
        if batch is None:
            raise KeyError(f"Unknown instance batch {batch_id}")
        data = self._instance_matrix_data(transforms)
        device = self.graphics.device
        if data.nbytes > int(batch.get("capacity", 0)):
            device.destroy_buffer(batch["buffer"])
            batch["buffer"] = device.create_buffer(
                BufferType.VERTEX,
                BufferUsage.DYNAMIC,
                max(1, data.nbytes),
                data=data.tobytes(),
            )
            batch["capacity"] = data.nbytes
        elif data.nbytes > 0:
            device.update_buffer(batch["buffer"], data.tobytes(), 0)
        batch["count"] = int(data.shape[0])

    def unregister_instance_batch(self, batch_id: int) -> bool:
        batch = self.instance_batches.pop(int(batch_id), None)
        if batch is None:
            return False
        try:
            self.graphics.device.destroy_buffer(batch["buffer"])
        except Exception:
            pass
        return True

    def clear_instance_batches(self) -> None:
        for batch_id in list(self.instance_batches):
            self.unregister_instance_batch(batch_id)

    def _render_instanced_batches(self, vp) -> None:
        if not self.instance_batches or self._instanced_surface_program is None:
            return
        if not getattr(self, "_surface_targets", None):
            return
        device = self.graphics.device
        st = self._surface_targets
        program = self._instanced_surface_program
        device.begin_pass(
            st.depth,
            clear=False,
            extra_targets=(st.normal, st.base_color, st.material, st.emission, st.identity),
        )
        device.set_uniform(program, "u_ViewProjection", vp)
        for batch in self.instance_batches.values():
            if batch["count"] <= 0:
                continue
            index_count = device.mesh_index_count(batch["mesh"])
            if index_count <= 0:
                continue
            mat = batch["material"]
            shading = getattr(mat, "shading_model", None)
            unlit = 1.0 if getattr(shading, "value", shading) == "unlit" else 0.0
            receive = 1.0 if batch.get("receive_shadow", True) else 0.0
            flags = unlit + (2.0 if receive > 0.5 else 0.0)
            device.set_uniform(program, "u_BaseColor", mat.base_color)
            device.set_uniform(program, "u_Emissive", mat.emissive)
            device.set_uniform(
                program,
                "u_Params",
                (float(mat.metallic), float(mat.roughness), flags, 0.0),
            )
            device.draw_instanced(
                batch["mesh"],
                program,
                batch["buffer"],
                int(batch["count"]),
                vertex_count=0,
                index_count=index_count,
            )
        device.end_pass()

    def register_scene_light(self, light) -> None:
        self.scene.lights.append(light)

    def register_volume_source(self, source):
        """Register a volumetric density source with the renderer."""
        system = getattr(self, "volumetric_system", None)
        if system is None:
            return None
        system.register_source(source)
        return source

    def unregister_volume_source(self, source_id: str) -> bool:
        """Remove a previously registered volumetric source by id."""
        system = getattr(self, "volumetric_system", None)
        if system is None:
            return False
        return bool(system.unregister_source(source_id))

    def clear_scene_lights(self) -> None:
        self.scene.lights.clear()

    def create_box_mesh(self, topology: PrimitiveTopology = PrimitiveTopology.TRIANGLES) -> object:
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
        handle = self.graphics.create_mesh_from_cpu(cpu, topology=topology)
        self._mesh_local_bounds[handle] = (
            (-1.0, -1.0, -1.0),
            (1.0, 1.0, 1.0),
        )
        return handle

    def _compile(self, name: str, vertex: str, fragment: str) -> object:
        vs=self.graphics.device.create_shader(ShaderStage.VERTEX,vertex,name=f"{name}.vert")
        fs=self.graphics.device.create_shader(ShaderStage.FRAGMENT,fragment,name=f"{name}.frag")
        return self.graphics.device.create_program({ShaderStage.VERTEX:vs,ShaderStage.FRAGMENT:fs},name=name)

    def _background_shader_source(self) -> str:
        if self.background_pass is not None:
            try:
                source = self.background_pass.shader_source()
                if source:
                    return str(source)
            except Exception:
                pass
        return BACKGROUND_FALLBACK_SHADER

    def _compile_deferred_light_program(self) -> object:
        fragment = DEFERRED_LIGHT_FRAGMENT.replace(
            "void main() {",
            self._background_shader_source() + "\nvoid main() {",
            1,
        )
        return self._compile(
            "renderer_deferred_light", DEFERRED_LIGHT_VERTEX, fragment
        )

    def set_background_pass(self, background_pass) -> None:
        """Install a module-provided background/sky shader pass."""
        self.background_pass = background_pass
        if self._initialized:
            self._deferred_light_program = self._compile_deferred_light_program()

    def set_ambient_light(self, color) -> None:
        """Set the sky/ambient light color applied by the deferred pass."""
        values = tuple(float(v) for v in color)
        if len(values) < 3:
            return
        rgb = (values[0], values[1], values[2])
        self.settings.ambient_color = rgb
        self._update_environment_color(rgb)

    def _update_environment_color(self, color) -> None:
        rounded = tuple(max(0.0, min(1.0, float(v))) for v in color[:3])
        if self._environment_color_cache == rounded:
            return
        self._environment_color_cache = rounded
        if self.graphics is None:
            return
        device = getattr(self.graphics, "device", None)
        if device is None:
            return
        try:
            if self._environment_texture is not None:
                device.destroy_texture(self._environment_texture)
                self._environment_texture = None
            data = bytes(
                (
                    int(round(rounded[0] * 255.0)),
                    int(round(rounded[1] * 255.0)),
                    int(round(rounded[2] * 255.0)),
                    255,
                )
            )
            self._environment_texture = device.create_texture(
                TextureFormat.RGBA8_UNORM, 1, 1, data=data
            )
        except Exception:
            self._environment_texture = None

    def initialize(self) -> None:
        if self._initialized:
            return
        self._initialized=True
        self._pbr_program=self._compile("renderer_pbr",PBR_VERTEX,PBR_FRAGMENT)
        self._deferred_light_program=self._compile_deferred_light_program()
        self._batched_surface_program=self._compile(
            "renderer_batched_surface",
            BATCHED_SURFACE_VERTEX,
            BATCHED_SURFACE_FRAGMENT,
        )
        self._instanced_surface_program=self._compile(
            "renderer_instanced_surface",
            INSTANCED_SURFACE_VERTEX,
            INSTANCED_SURFACE_FRAGMENT,
        )
        self._instanced_shadow_program=self._compile(
            "renderer_instanced_shadow",
            INSTANCED_SHADOW_VERTEX,
            SHADOW_FRAGMENT,
        )
        self._static_batch_layout = VertexLayout(
            attributes=(
                VertexAttribute(name="position", format=VertexFormat.FLOAT3, slot=0, offset=0),
                VertexAttribute(name="normal", format=VertexFormat.FLOAT3, slot=0, offset=12),
                VertexAttribute(name="uv0", format=VertexFormat.FLOAT2, slot=0, offset=24),
                VertexAttribute(name="base_color", format=VertexFormat.FLOAT4, slot=0, offset=32),
                VertexAttribute(name="emissive", format=VertexFormat.FLOAT3, slot=0, offset=48),
                VertexAttribute(name="params", format=VertexFormat.FLOAT4, slot=0, offset=60),
            ),
            stride=80,
        )
        self._unlit_program=self._compile("renderer_unlit",UNLIT_VERTEX,UNLIT_FRAGMENT)
        self._skinned_program=self._compile("renderer_skinned",SKINNED_VERTEX,PBR_FRAGMENT)
        self._shadow_program=self._compile("renderer_shadow",SHADOW_VERTEX,SHADOW_FRAGMENT)
        self._shadow_static_program=self._compile(
            "renderer_shadow_static", SHADOW_STATIC_VERTEX, SHADOW_FRAGMENT
        )
        self._static_shadow_layout = VertexLayout(
            attributes=(
                VertexAttribute(name="position", format=VertexFormat.FLOAT3, slot=0, offset=0),
            ),
            stride=12,
        )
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
        # UI program: draws screen-space colored rects with alpha blending over
        # the existing final image. Does not clear or overwrite the full frame.
        self._ui_program=self._compile("renderer_ui",
            """
#version 450 core
in vec2 uv0;
out vec2 v_UV;
void main() {
    vec2 p=vec2(gl_VertexID==1 ? 3.0 : -1.0, gl_VertexID==2 ? 3.0 : -1.0);
    gl_Position=vec4(p,0.0,1.0);
    v_UV=p*0.5+0.5;
}
""",
            """
#version 450 core
in vec2 v_UV;
layout(location=0) out vec4 out_Color;
uniform vec4 u_Color;
uniform vec2 u_RectMin;
uniform vec2 u_RectMax;
void main() {
    if (v_UV.x < u_RectMin.x || v_UV.x > u_RectMax.x ||
        v_UV.y < u_RectMin.y || v_UV.y > u_RectMax.y) {
        discard;
    }
    out_Color = u_Color;
}
""")
        surface_vert=PBR_VERTEX
        self._surface_normal_program=self._compile("renderer_surface_normal",surface_vert,"""#version 450 core
in vec3 v_Normal; layout(location=0) out vec4 out_Normal; void main(){ out_Normal=vec4(normalize(v_Normal)*0.5+0.5,1); }""")
        self._surface_base_program=self._compile("renderer_surface_base",surface_vert,"""#version 450 core
in vec2 v_UV; uniform vec4 u_BaseColor; layout(location=0) out vec4 out_Base; void main(){ out_Base=u_BaseColor; }""")
        self._surface_material_program=self._compile("renderer_surface_material",PBR_VERTEX,"""#version 450 core
uniform float u_Metallic; uniform float u_Roughness; uniform float u_Unlit; uniform float u_ReceiveShadow;
layout(location=0) out vec4 out_Material;
void main(){ out_Material=vec4(u_Metallic, u_Roughness, 1.0, (u_Unlit > 0.5 ? 1.0 : 0.0) + (u_ReceiveShadow > 0.5 ? 2.0 : 0.0)); }""")
        self._transmission_material_program=self._compile("renderer_transmission_material",PBR_VERTEX,"""#version 450 core
uniform float u_Ior; uniform float u_Thickness; uniform float u_Roughness; uniform float u_Transmission;
layout(location=0) out vec4 out_TransMaterial;
void main(){ out_TransMaterial=vec4(u_Ior, u_Thickness, u_Roughness, u_Transmission); }""")
        self._transmission_tint_program=self._compile("renderer_transmission_tint",PBR_VERTEX,"""#version 450 core
uniform vec3 u_AbsorptionColor; uniform float u_AbsorptionDistance;
layout(location=0) out vec4 out_Tint;
void main(){ out_Tint=vec4(u_AbsorptionColor, u_AbsorptionDistance); }""")
        self._surface_emission_program=self._compile("renderer_surface_emission",PBR_VERTEX,"""#version 450 core
uniform vec3 u_Emissive; layout(location=0) out vec4 out_Emission; void main(){ out_Emission=vec4(u_Emissive,1); }""")
        self._surface_identity_program=self._compile("renderer_surface_identity",PBR_VERTEX,"""#version 450 core
uniform float u_Identity; layout(location=0) out vec4 out_Identity; void main(){ out_Identity=vec4(u_Identity,0,0,1); }""")
        # Skinned variants of the G-buffer programs.
        self._skinned_surface_normal_program=self._compile("renderer_skinned_surface_normal",SKINNED_VERTEX,"""#version 450 core
in vec3 v_Normal; layout(location=0) out vec4 out_Normal; void main(){ out_Normal=vec4(normalize(v_Normal)*0.5+0.5,1); }""")
        self._skinned_surface_base_program=self._compile("renderer_skinned_surface_base",SKINNED_VERTEX,"""#version 450 core
in vec2 v_UV; uniform vec4 u_BaseColor; layout(location=0) out vec4 out_Base; void main(){ out_Base=u_BaseColor; }""")
        self._skinned_surface_material_program=self._compile("renderer_skinned_surface_material",SKINNED_VERTEX,"""#version 450 core
uniform float u_Metallic; uniform float u_Roughness; uniform float u_Unlit; uniform float u_ReceiveShadow;
layout(location=0) out vec4 out_Material;
void main(){ out_Material=vec4(u_Metallic, u_Roughness, 1.0, (u_Unlit > 0.5 ? 1.0 : 0.0) + (u_ReceiveShadow > 0.5 ? 2.0 : 0.0)); }""")
        self._skinned_surface_emission_program=self._compile("renderer_skinned_surface_emission",SKINNED_VERTEX,"""#version 450 core
uniform vec3 u_Emissive; layout(location=0) out vec4 out_Emission; void main(){ out_Emission=vec4(u_Emissive,1); }""")
        self._skinned_surface_identity_program=self._compile("renderer_skinned_surface_identity",SKINNED_VERTEX,"""#version 450 core
uniform float u_Identity; layout(location=0) out vec4 out_Identity; void main(){ out_Identity=vec4(u_Identity,0,0,1); }""")
        self._skinned_shadow_program=self._compile("renderer_skinned_shadow",SKINNED_SHADOW_VERTEX,SHADOW_FRAGMENT)
        self._hiz_downsample_program=self._compile("renderer_hiz_downsample",
            """
#version 450 core
out vec2 v_UV;
void main() {
    vec2 p=vec2(gl_VertexID==1 ? 3.0 : -1.0, gl_VertexID==2 ? 3.0 : -1.0);
    gl_Position=vec4(p,0.0,1.0);
    v_UV=p*0.5+0.5;
}
""",
            """
#version 450 core
in vec2 v_UV;
layout(location=0) out vec4 out_Depth;
uniform sampler2D u_SourceDepth;
uniform vec2 u_InvSourceSize;
void main() {
    vec2 h=0.5*u_InvSourceSize;
    float d0=texture(u_SourceDepth,v_UV+vec2(-h.x,-h.y)).r;
    float d1=texture(u_SourceDepth,v_UV+vec2(h.x,-h.y)).r;
    float d2=texture(u_SourceDepth,v_UV+vec2(-h.x,h.y)).r;
    float d3=texture(u_SourceDepth,v_UV+vec2(h.x,h.y)).r;
    float conservative=min(min(d0,d1),min(d2,d3));
    out_Depth=vec4(conservative,0.0,0.0,1.0);
}
""")
        # Mip-0 copy program: full-resolution Hi-Z mip 0 is an exact (non-reduced)
        # copy of the source depth, since mip 0 covers one source texel per target
        # texel and must not run the 2x2 min reduction.
        self._hiz_copy_program=self._compile("renderer_hiz_copy",
            """
#version 450 core
out vec2 v_UV;
void main() {
    vec2 p=vec2(gl_VertexID==1 ? 3.0 : -1.0, gl_VertexID==2 ? 3.0 : -1.0);
    gl_Position=vec4(p,0.0,1.0);
    v_UV=p*0.5+0.5;
}
""",
            """
#version 450 core
in vec2 v_UV;
layout(location=0) out vec4 out_Depth;
uniform sampler2D u_SourceDepth;
void main() {
    out_Depth=vec4(texture(u_SourceDepth,v_UV).r,0.0,0.0,1.0);
}
""")
        self._geaa_target=self.graphics.create_render_target(
            self.graphics.width,
            self.graphics.height,
            TextureFormat.RGBA8_UNORM,
        )
        self._geaa_edge_program=self._compile("renderer_geaa_edge",
            """
#version 450 core
out vec2 v_UV;
void main() {
    vec2 p=vec2(gl_VertexID==1 ? 3.0 : -1.0, gl_VertexID==2 ? 3.0 : -1.0);
    gl_Position=vec4(p,0.0,1.0);
    v_UV=p*0.5+0.5;
}
""",
            """
#version 450 core
in vec2 v_UV;
layout(location=0) out vec4 out_Mask;
uniform sampler2D u_Depth;
uniform sampler2D u_HiZ;
uniform vec2 u_InvScreenSize;
void main() {
    float d=texture(u_Depth,v_UV).r;
    float dc=texture(u_Depth,v_UV+vec2(u_InvScreenSize.x,0)).r;
    float dn=texture(u_Depth,v_UV+vec2(0,u_InvScreenSize.y)).r;
    float dl=texture(u_Depth,v_UV-vec2(u_InvScreenSize.x,0)).r;
    float ds=texture(u_Depth,v_UV-vec2(0,u_InvScreenSize.y)).r;
    float hz=texture(u_HiZ,v_UV).r;
    float discontinuity=max(max(abs(d-dc),abs(d-dn)),max(abs(d-dl),abs(d-ds)));
    float edge=step(0.002,discontinuity) * (1.0-step(hz+0.0001,d));
    out_Mask=vec4(edge,edge,edge,1.0);
}
""")
        self._geaa_resolve_program=self._compile("renderer_geaa_resolve",
            """
#version 450 core
out vec2 v_UV;
void main() {
    vec2 p=vec2(gl_VertexID==1 ? 3.0 : -1.0, gl_VertexID==2 ? 3.0 : -1.0);
    gl_Position=vec4(p,0.0,1.0);
    v_UV=p*0.5+0.5;
}
""",
            """
#version 450 core
in vec2 v_UV;
layout(location=0) out vec4 out_Color;
uniform sampler2D u_Color;
uniform sampler2D u_Mask;
uniform vec2 u_InvScreenSize;
void main() {
    vec4 c=texture(u_Color,v_UV);
    float m=texture(u_Mask,v_UV).r;
    vec4 c1=texture(u_Color,v_UV+vec2(u_InvScreenSize.x,0));
    vec4 c2=texture(u_Color,v_UV-vec2(u_InvScreenSize.x,0));
    vec4 c3=texture(u_Color,v_UV+vec2(0,u_InvScreenSize.y));
    vec4 c4=texture(u_Color,v_UV-vec2(0,u_InvScreenSize.y));
    vec4 averaged=(c1+c2+c3+c4)*0.25;
    out_Color=mix(c,averaged,clamp(m*0.35,0.0,0.35));
}
""")
        self._tessellated_program=None
        if getattr(self.graphics.capabilities,"tessellation",False):
            tess_vert=self.graphics.device.create_shader(ShaderStage.VERTEX,
                """#version 450 core
in vec3 position; in vec3 normal; in vec2 uv0; uniform mat4 u_Model; uniform mat4 u_ViewProjection; out vec3 tcPos; out vec3 tcNormal; out vec2 tcUV; void main(){ tcPos=(u_Model*vec4(position,1)).xyz; tcNormal=normalize(transpose(inverse(mat3(u_Model)))*normal); tcUV=uv0; }""")
            tess_control=self.graphics.device.create_shader(ShaderStage.TESSELLATION_CONTROL,
                """#version 450 core
layout(vertices=3) out; in vec3 tcPos[]; in vec3 tcNormal[]; in vec2 tcUV[]; out vec3 tePos[]; out vec3 teNormal[]; out vec2 teUV[]; uniform float u_TessLevel=8.0; void main(){ tePos[gl_InvocationID]=tcPos[gl_InvocationID]; teNormal[gl_InvocationID]=tcNormal[gl_InvocationID]; teUV[gl_InvocationID]=tcUV[gl_InvocationID]; if(gl_InvocationID==0){ gl_TessLevelOuter[0]=u_TessLevel; gl_TessLevelOuter[1]=u_TessLevel; gl_TessLevelOuter[2]=u_TessLevel; gl_TessLevelInner[0]=u_TessLevel; } }""")
            tess_eval=self.graphics.device.create_shader(ShaderStage.TESSELLATION_EVALUATION,
                """#version 450 core
layout(triangles, fractional_odd_spacing, ccw) in; in vec3 tePos[]; in vec3 teNormal[]; in vec2 teUV[]; out vec3 vNormal; out vec2 vUV; uniform mat4 u_ViewProjection; uniform float u_DisplacementScale; void main(){ vec3 pos=gl_TessCoord.x*tePos[0]+gl_TessCoord.y*tePos[1]+gl_TessCoord.z*tePos[2]; vec3 normal=normalize(gl_TessCoord.x*teNormal[0]+gl_TessCoord.y*teNormal[1]+gl_TessCoord.z*teNormal[2]); pos+=normal*u_DisplacementScale; vNormal=normal; vUV=gl_TessCoord.x*teUV[0]+gl_TessCoord.y*teUV[1]+gl_TessCoord.z*teUV[2]; gl_Position=u_ViewProjection*vec4(pos,1); }""")
            tess_frag=self.graphics.device.create_shader(ShaderStage.FRAGMENT,
                """#version 450 core
in vec3 vNormal; in vec2 vUV; layout(location=0) out vec4 out_Color; void main(){ out_Color=vec4(0.5+0.5*vNormal,1); }""")
            self._tessellated_program=self.graphics.device.create_program({
                ShaderStage.VERTEX:tess_vert,
                ShaderStage.TESSELLATION_CONTROL:tess_control,
                ShaderStage.TESSELLATION_EVALUATION:tess_eval,
                ShaderStage.FRAGMENT:tess_frag,
            },name="renderer_tessellation")
        resolutions = self.settings.shadow.effective_resolutions()
        self._cascade_resolutions = tuple(resolutions)
        self._cascade_splits = self.settings.shadow.effective_splits()
        self._shadow_targets = [
            self.graphics.create_depth_target(
                int(resolution),
                int(resolution),
                TextureFormat.DEPTH32_FLOAT,
            )
            for resolution in resolutions
        ]
        self._shadow_target = self._shadow_targets[0] if self._shadow_targets else None
        point_shadow_resolution = int(self.settings.shadow.point_shadow_resolution)
        self._point_shadow_resolution = point_shadow_resolution
        point_shadow_lights = max(0, min(1, int(self.settings.shadow.max_shadowed_point_lights)))
        self._point_shadow_targets = [
            self.graphics.create_depth_target(
                point_shadow_resolution,
                point_shadow_resolution,
                TextureFormat.DEPTH32_FLOAT,
            )
            for _ in range(6 * point_shadow_lights)
        ]
        spot_shadow_resolution = int(self.settings.shadow.spot_shadow_resolution)
        self._spot_shadow_resolution = spot_shadow_resolution
        spot_shadow_lights = max(0, min(4, int(self.settings.shadow.max_shadowed_spot_lights)))
        self._spot_shadow_targets = [
            self.graphics.create_depth_target(
                spot_shadow_resolution,
                spot_shadow_resolution,
                TextureFormat.DEPTH32_FLOAT,
            )
            for _ in range(spot_shadow_lights)
        ]
        # DEPTH32F (4 bytes) per pixel; shadow targets are depth-only.
        self._shadow_memory_bytes = sum(int(r) * int(r) * 4 for r in resolutions)
        self._shadow_memory_bytes += (
            len(self._point_shadow_targets)
            * point_shadow_resolution
            * point_shadow_resolution
            * 4
        )
        self._shadow_memory_bytes += (
            len(self._spot_shadow_targets)
            * spot_shadow_resolution
            * spot_shadow_resolution
            * 4
        )
        self._hdr_target=self.graphics.create_render_target(
            self._render_width,
            self._render_height,
            TextureFormat.RGBA8_UNORM,
            TextureFormat.DEPTH32_FLOAT,
        )
        self._hdr_scratch_target=self.graphics.create_render_target(
            self._render_width,
            self._render_height,
            TextureFormat.RGBA8_UNORM,
        )
        # Snapshot of direct radiance (pre-SSRT) for debug views. Copied before
        # render_ssrt overwrites _hdr_target with the final composed scene.
        self._direct_radiance_snapshot_target=self.graphics.create_render_target(
            self._render_width,
            self._render_height,
            TextureFormat.RGBA8_UNORM,
        )
        self._copy_program=self._compile("renderer_copy",
            """
#version 450 core
out vec2 v_UV;
void main() {
    vec2 p=vec2(gl_VertexID==1 ? 3.0 : -1.0, gl_VertexID==2 ? 3.0 : -1.0);
    gl_Position=vec4(p,0.0,1.0);
    v_UV=p*0.5+0.5;
}
""",
            """
#version 450 core
in vec2 v_UV;
layout(location=0) out vec4 out_Color;
uniform sampler2D u_Source;
void main() {
    out_Color = texture(u_Source, v_UV);
}
""",
        )
        self._height_texture=self.graphics.device.create_texture(TextureFormat.R8_UNORM,1,1,data=b"\x80")
        self._surface_targets = SurfaceDataTargets(
            self.graphics,
            self._render_width,
            self._render_height,
        )
        self._transmission_targets = TransmissionTargets(
            self.graphics,
            self._render_width,
            self._render_height,
        )
        self._geaa_target = self.graphics.create_render_target(
            self._render_width,
            self._render_height,
            TextureFormat.RGBA8_UNORM,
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
        self._hiz_targets=[]
        for width,height in self.hiz.mip_dimensions():
            target=self.graphics.create_render_target(width,height,TextureFormat.RGBA32_FLOAT)
            self._hiz_targets.append(target)
        self.ssrt_gpu = SSRTGpuPasses(self.graphics, self.settings, self.hiz, self._fullscreen_mesh)
        self.ssrt_gpu.initialize()
        self.volumetric_passes.initialize()
        self.presentation = PresentationPipeline(self.graphics, self._fullscreen_mesh)
        self.presentation.initialize()
        self.debug_views = DebugVisualization(self.graphics, self._fullscreen_mesh)
        self.debug_views.initialize()
        self.triangle_viz = TriangleVisualization(self.graphics)
        self.triangle_viz.initialize()
        self.ui_renderer = UIRenderer(self.graphics)
        self.ui_renderer.initialize()
        self.overlay_renderer = OverlayRenderer(self.graphics)

    def shutdown(self) -> None:
        if not self._initialized:
            return
        self.clear_instance_batches()
        if self._environment_texture is not None:
            try:
                self.graphics.device.destroy_texture(self._environment_texture)
            except Exception:
                pass
            self._environment_texture = None
        for target in self._shadow_targets:
            self.graphics.destroy_render_target(target)
        self._shadow_targets = []
        for target in self._point_shadow_targets:
            self.graphics.destroy_render_target(target)
        self._point_shadow_targets = []
        self._point_shadow_matrices = []
        self._point_shadow_light_index = -1
        self._point_shadow_cache.clear()
        for target in self._spot_shadow_targets:
            self.graphics.destroy_render_target(target)
        self._spot_shadow_targets = []
        self._spot_shadow_matrices = []
        self._spot_shadow_light_indices = []
        self._spot_shadow_cache.clear()
        for chunk in self._static_shadow_chunks:
            try:
                self.graphics.device.destroy_mesh(chunk["mesh"])
            except Exception:
                pass
        self._static_shadow_chunks = []
        if self._static_shadow_mesh is not None:
            try:
                self.graphics.device.destroy_mesh(self._static_shadow_mesh)
            except Exception:
                pass
            self._static_shadow_mesh = None
            self._static_shadow_index_count = 0
        self._shadow_target = None
        self._shadow_memory_bytes = 0
        self._cascade_matrices = []
        self._cascade_depth_ranges = []
        self._cascade_world_texels = []
        if self._hdr_target is not None:
            self.graphics.destroy_render_target(self._hdr_target)
        if self._hdr_scratch_target is not None:
            self.graphics.destroy_render_target(self._hdr_scratch_target)
        if self._direct_radiance_snapshot_target is not None:
            self.graphics.destroy_render_target(self._direct_radiance_snapshot_target)
        if self._surface_targets is not None:
            self._surface_targets.destroy()
            self._surface_targets = None
        if self._transmission_targets is not None:
            self._transmission_targets.destroy()
            self._transmission_targets = None
        if self._height_texture is not None:
            self.graphics.device.destroy_texture(self._height_texture)
        if self._geaa_target is not None:
            self.graphics.destroy_render_target(self._geaa_target)
        if self._fullscreen_mesh is not None:
            self.graphics.destroy_mesh(self._fullscreen_mesh)
        if self.ssrt_gpu is not None:
            self.ssrt_gpu.destroy()
        if self.volumetric_passes is not None:
            self.volumetric_passes.shutdown()
        if self.presentation is not None:
            self.presentation.shutdown()
        if self.debug_views is not None:
            self.debug_views.shutdown()
        if self.triangle_viz is not None:
            self.triangle_viz.shutdown()
        if self.ui_renderer is not None:
            self.ui_renderer.shutdown()
        if self.overlay_renderer is not None:
            self.overlay_renderer.shutdown()
            self.overlay_renderer = None
        self.last_overlay_submission = None
        self._overlay_last_time = None
        self._overlay_fps = 0.0
        self._overlay_frame_ms = 0.0
        if self._static_batch_mesh is not None:
            try:
                self.graphics.device.destroy_mesh(self._static_batch_mesh)
            except Exception:
                pass
        self._static_batch_mesh = None
        self._static_batch_index_count = 0
        self._batched_entities.clear()
        self._batched_instances = []
        self._static_batch_snapshots = None
        self._static_instance_bounds.clear()
        self._dynamic_entities.clear()
        self._static_batch_dirty = True
        for target in self._hiz_targets:
            self.graphics.destroy_render_target(target)
        self._hiz_targets=[]
        self._geaa_target=None
        self.variant_cache.clear()
        self._initialized=False

    def resize_targets(
        self,
        width: int,
        height: int,
        *,
        render_scale: float | None = None,
        generation: int | None = None,
    ) -> tuple[int, int]:
        """Recreate size-dependent offscreen targets at the given drawable size.

        Returns the (render_w, render_h) actually applied. Skips rebuild when
        (render_w, render_h, drawable_w, drawable_h, generation) matches the
        last applied state. Shadow-cascade targets are preserved.
        """
        drawable_w = max(1, int(width))
        drawable_h = max(1, int(height))

        # Resolve render scale: explicit arg > DisplayConfig scaling >
        # derived from display_metrics > default 1.0. No fixed scale constants.
        scale = render_scale
        if scale is None:
            config = self.graphics.display_config
            if config is not None and config.scaling is not None:
                scale = resolve_effective_scale(config.scaling)
        if scale is None:
            metrics = self.graphics.display_metrics
            dw, dh = metrics.drawable_size
            rw, rh = metrics.render_size
            if dw > 0 and dh > 0:
                scale = min(float(rw) / float(dw), float(rh) / float(dh))
        if scale is None or scale <= 0.0:
            scale = 1.0

        render_w, render_h = compute_render_size(drawable_w, drawable_h, scale)

        # No-op deduplication: skip when state matches last applied.
        if (
            generation is not None
            and generation == self._resize_generation
            and render_w == self._render_width
            and render_h == self._render_height
            and drawable_w == self._drawable_width
            and drawable_h == self._drawable_height
        ):
            return (self._render_width, self._render_height)

        # Release old size-dependent targets (shadows preserved).
        if self._hdr_target is not None:
            self.graphics.destroy_render_target(self._hdr_target)
            self._hdr_target = None
        if self._hdr_scratch_target is not None:
            self.graphics.destroy_render_target(self._hdr_scratch_target)
            self._hdr_scratch_target = None
        if self._direct_radiance_snapshot_target is not None:
            self.graphics.destroy_render_target(self._direct_radiance_snapshot_target)
            self._direct_radiance_snapshot_target = None
        if self._geaa_target is not None:
            self.graphics.destroy_render_target(self._geaa_target)
            self._geaa_target = None
        if self._surface_targets is not None:
            self._surface_targets.destroy()
            self._surface_targets = None
        if self._transmission_targets is not None:
            self._transmission_targets.destroy()
            self._transmission_targets = None
        for target in self._hiz_targets:
            self.graphics.destroy_render_target(target)
        self._hiz_targets = []

        # Recreate at render dimensions, reusing existing creation helpers.
        self._hdr_target = self.graphics.create_render_target(
            render_w, render_h, TextureFormat.RGBA8_UNORM, TextureFormat.DEPTH32_FLOAT
        )
        self._hdr_scratch_target = self.graphics.create_render_target(
            render_w, render_h, TextureFormat.RGBA8_UNORM,
        )
        self._direct_radiance_snapshot_target = self.graphics.create_render_target(
            render_w, render_h, TextureFormat.RGBA8_UNORM,
        )
        self._geaa_target = self.graphics.create_render_target(
            render_w, render_h, TextureFormat.RGBA8_UNORM,
        )
        self._surface_targets = SurfaceDataTargets(self.graphics, render_w, render_h)
        self._transmission_targets = TransmissionTargets(self.graphics, render_w, render_h)
        # Sync the Hi-Z pyramid dimensions/mip counts to the active render
        # dimensions before recreating its mip targets.
        self.hiz.resize(render_w, render_h)
        self._hiz_targets=[]
        for width,height in self.hiz.mip_dimensions():
            target=self.graphics.create_render_target(width,height,TextureFormat.RGBA32_FLOAT)
            self._hiz_targets.append(target)
        # Recreate SSRT transient targets at render size * resolution_scale
        # (full active render dimensions by default; opaque_hdr stays full).
        if self.ssrt_gpu is not None:
            self.ssrt_gpu.resize(render_w, render_h)

        # Cache dimension fields and inverse screen size for downstream passes.
        self._drawable_width = drawable_w
        self._drawable_height = drawable_h
        self._render_width = render_w
        self._render_height = render_h
        self._inv_screen_size = (
            1.0 / max(render_w, 1),
            1.0 / max(render_h, 1),
        )
        if generation is not None:
            self._resize_generation = generation

        return (render_w, render_h)

    def render_geaa(self) -> None:
        if not self.geaa.enabled or not getattr(self, '_geaa_target', None):
            return
        if self._hiz_targets:
            self.graphics.begin_frame()
            self.graphics.device.begin_pass(self._geaa_target,clear=True)
            geaa_depth_tex = (
                self._surface_targets.depth.depth_texture
                if getattr(self, "_surface_targets", None) is not None
                else self._hdr_target.depth_texture
            )
            if geaa_depth_tex is not None:
                self.graphics.device.bind_texture(geaa_depth_tex,unit=0)
            if self._hiz_targets and self._hiz_targets[0].color_texture is not None:
                self.graphics.device.bind_texture(self._hiz_targets[0].color_texture,unit=1)
            self.graphics.device.set_uniform(self._geaa_edge_program,"u_Depth",0)
            self.graphics.device.set_uniform(self._geaa_edge_program,"u_HiZ",1)
            self.graphics.device.set_uniform(self._geaa_edge_program,"u_InvScreenSize",self._inv_screen_size)
            self.graphics.device.draw_indexed(self._fullscreen_mesh,self._geaa_edge_program,index_count=3,instance_count=1)
            self.graphics.device.end_pass()

            self.graphics.device.begin_pass(None,clear=True)
            if self._hdr_target.color_texture is not None:
                self.graphics.device.bind_texture(self._hdr_target.color_texture,unit=0)
            if self._geaa_target.color_texture is not None:
                self.graphics.device.bind_texture(self._geaa_target.color_texture,unit=1)
            self.graphics.device.set_uniform(self._geaa_resolve_program,"u_Color",0)
            self.graphics.device.set_uniform(self._geaa_resolve_program,"u_Mask",1)
            self.graphics.device.set_uniform(self._geaa_resolve_program,"u_InvScreenSize",self._inv_screen_size)
            self.graphics.device.draw_indexed(self._fullscreen_mesh,self._geaa_resolve_program,index_count=3,instance_count=1)
            self.graphics.device.end_pass()

    def render_ssrt(self, view: RenderView, vp, camera_position) -> None:
        """GPU SSRT pipeline: diffuse GI/AO, specular SSR, refraction, composition.

        Replaces the W3-3A CPU/reference production proxy. All screen-space
        ray evaluation happens on the GPU through shared SSRT shader utilities
        consuming W3-2 SurfaceDepth, Hi-Z, and OpaqueDirectRadiance.

        No Python per-pixel/per-ray/per-instance evaluation occurs here.
        RendererMaterial is never mutated to store dynamic lighting results.
        """
        if not self.settings.ssrt.enabled or self.ssrt_gpu is None:
            return

        gpu = self.ssrt_gpu
        # Per-frame noise seed: 0 in "static" mode (fixed per-pixel pattern),
        # frame index in "random" mode (noise changes every frame).
        gpu.frame_offset = (
            float(self._frame_index) if self.settings.ssrt.noise_is_random() else 0.0
        )
        screen_size = (self.graphics.width, self.graphics.height)
        inv_proj = np.linalg.inv(view.camera.projection_matrix())
        inv_view = np.linalg.inv(view.camera.view_matrix())

        # Classify instances into render queues.
        gpu.assign_queues(view, camera_position)

        # Semantic GPU resources.
        depth_tex = (
            self._surface_targets.depth.depth_texture
            if getattr(self, "_surface_targets", None) is not None
            else self._hdr_target.depth_texture
        )
        normal_tex = (
            self._surface_targets.normal.color_texture
            if getattr(self, "_surface_targets", None) is not None
            else None
        )
        surface_id_tex = (
            self._surface_targets.identity.color_texture
            if getattr(self, "_surface_targets", None) is not None
            else None
        )
        albedo_tex = (
            self._surface_targets.base_color.color_texture
            if getattr(self, "_surface_targets", None) is not None
            else None
        )
        hiz_mips = [t.color_texture for t in self._hiz_targets] if self._hiz_targets else []
        radiance_tex = self._hdr_target.color_texture if self._hdr_target is not None else None

        if (
            depth_tex is None
            or normal_tex is None
            or surface_id_tex is None
            or not hiz_mips
            or radiance_tex is None
        ):
            return

        # Phase 1: Shared diffuse transport -> GI + AO in one pass.
        # One set of hemisphere rays feeds both GI (indirect radiance) and AO
        # (visibility) via MRT, avoiding tracing the same rays twice.
        gpu.render_diffuse_combined_pass(
            depth_tex, normal_tex, hiz_mips, radiance_tex,
            inv_proj, inv_view, vp, surface_id_tex,
        )

        # Phase 2: Specular SSR.
        gpu.render_specular_pass(
            depth_tex, normal_tex, hiz_mips, radiance_tex,
            inv_proj, inv_view, vp, surface_id_tex, camera_position,
        )

        # Phase 3: Opaque composition -> OpaqueHDR.
        # Direct radiance is the HDR color buffer; indirect/visibility from SSRT.
        gpu.render_opaque_composition(
            radiance_tex,
            gpu.resources().indirect_diffuse.color_texture
            if gpu.resources().indirect_diffuse is not None else None,
            gpu.resources().ambient_visibility.color_texture
            if gpu.resources().ambient_visibility is not None else None,
            self._environment_texture,  # simple ambient environment color (IBL later)
            depth_tex=depth_tex,
            albedo_tex=albedo_tex,
            material_tex=(
                self._surface_targets.material.color_texture
                if getattr(self, "_surface_targets", None) is not None
                else None
            ),
        )
        opaque_hdr_color = (
            gpu.resources().opaque_hdr.color_texture
            if gpu.resources().opaque_hdr is not None
            else radiance_tex
        )

        # Phase 4: Refraction (only trace when transmissive geometry is visible).
        # Traces against the opaque G-buffer but samples the fully composed
        # opaque scene (direct + GI + environment) so refracted pixels match
        # the brightness of the unoccluded scene behind the glass.
        has_transmissive = bool(gpu.queue_transmissive.instances)
        if has_transmissive:
            trans = getattr(self, "_transmission_targets", None)
            gpu.render_refraction_pass(
                depth_tex, normal_tex, hiz_mips, opaque_hdr_color,
                inv_proj, inv_view, vp, surface_id_tex, camera_position,
                trans_depth_tex=trans.depth.depth_texture if trans is not None else None,
                trans_normal_tex=trans.normal.color_texture if trans is not None else None,
                trans_material_tex=trans.material.color_texture if trans is not None else None,
                trans_tint_tex=trans.tint.color_texture if trans is not None else None,
            )
        elif gpu.resources().refraction_radiance is not None:
            gpu._clear_target(gpu.resources().refraction_radiance, (0.0, 0.0, 0.0, 0.0))

        # Phase 5: Transparent/transmission composition over OpaqueHDR.
        material_tex = (
            self._surface_targets.material.color_texture
            if getattr(self, "_surface_targets", None) is not None
            else None
        )
        trans_targets = getattr(self, "_transmission_targets", None)
        gpu.render_transparent_composition(
            gpu.resources().opaque_hdr.color_texture
            if gpu.resources().opaque_hdr is not None else None,
            gpu.resources().reflection_radiance.color_texture
            if gpu.resources().reflection_radiance is not None else None,
            gpu.resources().refraction_radiance.color_texture
            if gpu.resources().refraction_radiance is not None else None,
            gpu.resources().reflection_confidence.color_texture
            if gpu.resources().reflection_confidence is not None else None,
            gpu.resources().refraction_confidence.color_texture
            if gpu.resources().refraction_confidence is not None else None,
            self._hdr_target,
            material_tex=material_tex,
            trans_material_tex=(
                trans_targets.material.color_texture if trans_targets is not None else None
            ),
            apply_refraction=has_transmissive,
        )

        # Diagnostics reflect real GPU pass execution.
        self.diagnostics.ssrt_coarse_tests = 0
        self.diagnostics.ssrt_fine_tests = 0
        self.diagnostics.ssrt_candidate_hits = 0
        self.diagnostics.ssrt_confirmed_hits = 0
        self.diagnostics.ssrt_misses = 0
        self.diagnostics.ssrt_hierarchy_skips = 0
        self.diagnostics.ssrt_pass_count = gpu.diagnostics["ssrt_pass_count"]

    def render_volumetric(self, view: RenderView, vp, camera_position) -> None:
        """GPU volumetric pipeline: density injection, particle simulation,
        density injection, composition.

        Inserted after SSRT/OpaqueHDR and before late transparency, per the
        W3-4 frame ordering:

            OpaqueHDR -> Volumetric Density -> Volumetric Lighting ->
            Volumetric Integration -> Volumetric Composition -> Transparency

        No Python per-froxel or per-particle work occurs here.
        """
        vsys = self.volumetric_system
        vp_sys = self.volumetric_passes
        if vsys is None or vp_sys is None:
            return
        if not self.settings.volumetric.enabled:
            return

        # Update sources (coarse Python parameters only).
        vsys.update_sources(0.0, 0.016)

        # Semantic GPU resources.
        depth_tex = (
            self._surface_targets.depth.depth_texture
            if getattr(self, "_surface_targets", None) is not None
            else self._hdr_target.depth_texture
        )
        if depth_tex is None:
            return

        inv_proj = np.linalg.inv(view.camera.projection_matrix())
        inv_view = np.linalg.inv(view.camera.view_matrix())
        inv_view_proj = inv_view @ inv_proj

        near_plane = self.settings.volumetric.near_distance
        far_plane = self.settings.volumetric.far_distance
        time = 0.0
        for source in vsys.active_sources():
            time = max(time, float(getattr(source, "animated_offset", 0.0)))

        cloud_sources = sorted(
            (
                s for s in vsys.active_sources()
                if getattr(s, "source_type", None) == VolumeSourceType.CLOUD
            ),
            key=lambda s: float(getattr(s, "altitude_min", 0.0)),
        )
        if not cloud_sources:
            # Phase 1: GPU density injection into froxel grid.
            vp_sys.render_density_injection(
                depth_tex, inv_view_proj, near_plane, far_plane, time,
            )

        directional = next((l for l in view.lights if l.kind == "directional"), None)
        if directional is not None:
            light_dir = np.asarray(directional.direction, dtype=np.float32)
            length = float(np.linalg.norm(light_dir))
            sun_dir = (0.0, 1.0, 0.0) if length < 1e-6 else tuple(float(v) for v in (-light_dir / length))
            sun_color = tuple(float(v) for v in directional.color)
            sun_intensity = float(directional.intensity)
        else:
            sun_dir = (0.0, 1.0, 0.0)
            sun_color = (1.0, 1.0, 1.0)
            sun_intensity = 0.0

        quality_steps = {"low": 24, "medium": 40, "high": 56, "ultra": 72}

        # Depth-aware raymarched volumetric fog, before clouds so cloud layers
        # composite over the fogged scene.
        fog_sources = [
            s for s in vsys.active_sources()
            if getattr(s, "source_type", None) == VolumeSourceType.FOG
        ]
        if fog_sources and self._hdr_target is not None:
            fog_source = fog_sources[0]
            camera_forward = self._camera_basis(view.camera)[1]
            fog_params = {
                "density": float(getattr(fog_source, "density", 0.02)),
                "height": float(getattr(fog_source, "base_height", 0.0)),
                "falloff": float(getattr(fog_source, "falloff", 0.15)),
                "max_distance": float(getattr(fog_source, "max_distance", 250.0)),
                "scattering_color": tuple(
                    float(v)
                    for v in getattr(fog_source, "scattering_color", (0.78, 0.85, 0.95))
                ),
                "anisotropy": float(getattr(fog_source, "anisotropy", 0.4)),
                "sun_scatter": float(getattr(fog_source, "sun_scatter", 1.0)),
                "ambient_multiplier": float(
                    getattr(fog_source, "ambient_multiplier", 1.0)
                ),
                "noise_strength": float(getattr(fog_source, "noise_strength", 0.0)),
                "noise_scale": float(getattr(fog_source, "noise_scale", 0.05)),
                "wind_direction": tuple(
                    float(v)
                    for v in getattr(fog_source, "wind_direction", (1.0, 0.0, 0.0))
                ),
                "wind_speed": float(getattr(fog_source, "wind_speed", 0.5)),
                "time": float(getattr(fog_source, "animated_offset", 0.0)),
                "start_distance": float(getattr(fog_source, "start_distance", 0.0)),
                "shadow_strength": float(getattr(fog_source, "shadow_strength", 1.0)),
                "steps": int(getattr(fog_source, "steps", 0))
                or quality_steps.get(
                    str(getattr(fog_source, "quality", "medium")).lower(), 32
                ),
            }
            fog_shadow = None
            if (
                bool(getattr(self.settings.shadow, "enabled", True))
                and self._cascade_matrices
            ):
                fog_shadow = {
                    "enabled": True,
                    "textures": [
                        t.depth_texture if t is not None else None
                        for t in self._shadow_targets[:4]
                    ],
                    "matrices": tuple(self._cascade_matrices[:4]),
                    "splits": tuple(self._cascade_splits[:4]),
                    "count": len(self._cascade_matrices),
                    "camera_forward": camera_forward,
                }
            fog_hdr_input = self._hdr_target.color_texture
            if self._hdr_scratch_target is not None and self._copy_program is not None:
                self.graphics.device.begin_pass(self._hdr_scratch_target, clear=True)
                self.graphics.device.bind_texture(self._hdr_target.color_texture, unit=0)
                self.graphics.device.set_uniform(self._copy_program, "u_Source", 0)
                self.graphics.device.draw_indexed(
                    self._fullscreen_mesh, self._copy_program, index_count=3, instance_count=1
                )
                self.graphics.device.end_pass()
                fog_hdr_input = self._hdr_scratch_target.color_texture
            vp_sys.render_fog_composition(
                opaque_hdr_tex=fog_hdr_input,
                scene_depth_tex=depth_tex,
                inv_projection=inv_proj,
                inv_view=inv_view,
                camera_position=tuple(float(v) for v in camera_position),
                sun_direction=sun_dir,
                sun_color=sun_color,
                sun_intensity=sun_intensity,
                ambient_color=tuple(float(v) for v in self.settings.ambient_color),
                far_plane=far_plane,
                fog=fog_params,
                shadow=fog_shadow,
                output_target=self._hdr_target,
            )

        # Phase 2: GPU particle simulation.
        vp_sys.render_particle_simulation(
            gravity=(0.0, -9.81, 0.0),
            wind=(1.0, 0.0, 0.0),
            wind_strength=0.5,
            turbulence=0.1,
            buoyancy=0.5,
            dt=0.016,
            time=time,
        )

        # Phase 3: GPU particle density injection into shared froxel medium.
        grid = vsys.grid
        vp_sys.render_particle_density_injection(
            froxel_origin=(0.0, 0.0, 0.0),
            froxel_size=(1.0, 1.0, 1.0),
            grid_width=grid.width,
            grid_height=grid.height,
            grid_depth=grid.depth_slices,
        )

        for cloud_source in cloud_sources:
            # Copy the current HDR result so each layer can composite over the
            # previous layers without a texture feedback loop.
            opaque_hdr_input = self._hdr_target.color_texture
            if self._hdr_scratch_target is not None and self._copy_program is not None:
                self.graphics.device.begin_pass(self._hdr_scratch_target, clear=True)
                self.graphics.device.bind_texture(self._hdr_target.color_texture, unit=0)
                self.graphics.device.set_uniform(self._copy_program, "u_Source", 0)
                self.graphics.device.draw_indexed(self._fullscreen_mesh, self._copy_program, index_count=3, instance_count=1)
                self.graphics.device.end_pass()
                opaque_hdr_input = self._hdr_scratch_target.color_texture
            cloud_scatter = tuple(
                float(v) for v in getattr(cloud_source.material, "scattering_color", (0.8, 0.9, 1.0))
            )
            cloud_params = {
                "altitude_min": float(getattr(cloud_source, "altitude_min", 60.0)),
                "altitude_max": float(getattr(cloud_source, "altitude_max", 140.0)),
                "coverage": float(getattr(cloud_source, "coverage", 0.45)),
                "threshold": float(getattr(cloud_source, "density_threshold", 0.5)),
                "coverage_percent": float(getattr(cloud_source, "coverage_percent", 35.0)),
                "thickness_percent": float(getattr(cloud_source, "thickness_percent", 50.0)),
                "density": float(getattr(cloud_source, "density", 0.12)),
                "noise_scale": float(getattr(cloud_source, "noise_scale", 0.01)),
                "contrast": float(getattr(cloud_source, "contrast", 3.0)),
                "octaves": int(getattr(cloud_source, "noise_octaves", 3)),
                "warp_strength": float(getattr(cloud_source, "warp_strength", 0.55)),
                "detail_strength": float(getattr(cloud_source, "detail_strength", 0.1)),
                "erosion_strength": float(getattr(cloud_source, "erosion_strength", 0.06)),
                "vertical_bias": float(getattr(cloud_source, "vertical_bias", 0.0)),
                "vertical_softness": float(getattr(cloud_source, "vertical_softness", 0.3)),
                "noise_style": int(getattr(cloud_source, "noise_style", 0)),
                "ambient_multiplier": float(getattr(cloud_source, "ambient_multiplier", 1.0)),
                "lighting_scale": float(getattr(cloud_source, "lighting_scale", 1.0)),
                "shadow_strength": float(getattr(cloud_source, "shadow_strength", 0.0)),
                "wind_direction": tuple(float(v) for v in getattr(cloud_source, "wind_direction", (1.0, 0.0, 0.35))),
                "wind_speed": float(getattr(cloud_source, "wind_speed", 2.0)),
                "anisotropy": float(getattr(cloud_source.material, "anisotropy", 0.35)),
                "view_distance": float(getattr(cloud_source, "view_distance", 420.0)),
                "time": time,
                "steps": int(getattr(cloud_source, "steps", 0))
                or quality_steps.get(
                    str(getattr(cloud_source, "quality", "medium")).lower(), 40
                ),
            }
            vp_sys.render_cloud_composition(
                opaque_hdr_tex=opaque_hdr_input,
                scene_depth_tex=depth_tex,
                inv_projection=inv_proj,
                inv_view=inv_view,
                camera_position=tuple(float(v) for v in camera_position),
                sun_direction=sun_dir,
                sun_color=sun_color,
                sun_intensity=sun_intensity,
                scattering_color=cloud_scatter,
                ambient_color=tuple(float(v) for v in self.settings.ambient_color),
                far_plane=far_plane,
                cloud=cloud_params,
                output_target=self._hdr_target,
            )

        # Phase 5: GPU particle billboards (render into HDR after volume).
        vp_sys.render_particle_billboards(
            view_projection=vp,
            camera_right=(1.0, 0.0, 0.0),
            camera_up=(0.0, 1.0, 0.0),
            output_target=self._hdr_target,
        )

        # Diagnostics reflect real GPU pass execution.
        d = vp_sys.diagnostics
        self.diagnostics.volumetric_active_sources = vsys.diagnostics.active_sources
        self.diagnostics.volumetric_froxel_count = vsys.diagnostics.froxel_count
        self.diagnostics.volumetric_density_injection_passes = d["density_injection_passes"]
        self.diagnostics.volumetric_light_injection_passes = d["light_injection_passes"]
        self.diagnostics.volumetric_integration_passes = d["integration_passes"]
        self.diagnostics.volumetric_composition_passes = d["composition_passes"]
        self.diagnostics.particle_active_emitters = (
            self.particle_system.diagnostics.active_emitters
            if self.particle_system is not None else 0
        )
        self.diagnostics.particle_simulation_dispatches = d["particle_simulation_dispatches"]
        self.diagnostics.particle_billboard_draws = d["particle_billboard_draws"]
        self.diagnostics.particle_density_injection_dispatches = d["particle_density_injection_dispatches"]

    def build_hiz(self) -> None:
        if not self._initialized:
            return
        source=self._surface_targets.depth.depth_texture if getattr(self,"_surface_targets",None) is not None else self._hdr_target.depth_texture
        source_size=(self._render_width,self._render_height)
        for i,target in enumerate(self._hiz_targets):
            width,height=target.width if hasattr(target,"width") else (1,1)
            entry=self.graphics.device._render_targets.get(target.index,target.generation)
            if entry is not None:
                width=entry[1].size[0]
                height=entry[1].size[1]
            self.graphics.device.begin_pass(target,clear=True)
            if source is not None:
                self.graphics.device.bind_texture(source,unit=0)
            # Mip 0 is full resolution: copy the source depth verbatim (no 2x2
            # min reduction, which would be incorrect one-texel-per-target-texel).
            # Mips 1..N use the centered 2x2 conservative min downsample.
            if i == 0:
                prog=self._hiz_copy_program
            else:
                prog=self._hiz_downsample_program
                self.graphics.device.set_uniform(prog,"u_InvSourceSize",(1.0/max(source_size[0],1),1.0/max(source_size[1],1)))
            self.graphics.device.set_uniform(prog,"u_SourceDepth",0)
            self.graphics.device.draw_indexed(self._fullscreen_mesh,prog,index_count=3,instance_count=1)
            self.graphics.device.end_pass()
            source=target.color_texture
            source_size=(width,height)
        self.hiz.diagnostics.build_count+=1

    # ------------------------------------------------------------------ debug Hi-Z mip
    @property
    def debug_hiz_mip(self) -> int:
        """Active Hi-Z mip level for the HI_Z_MIP_ACTIVE debug view."""
        return self._debug_hiz_mip

    @debug_hiz_mip.setter
    def debug_hiz_mip(self, value: int) -> None:
        if self._hiz_targets:
            self._debug_hiz_mip = max(0, min(int(value), len(self._hiz_targets) - 1))
        else:
            self._debug_hiz_mip = 0

    def debug_hiz_mip_count(self) -> int:
        """Number of Hi-Z mip levels available."""
        return len(self._hiz_targets)

    def debug_hiz_mip_cycle(self, delta: int) -> int:
        """Cycle the active Hi-Z mip by ``delta`` (+1 or -1), wrapping."""
        count = len(self._hiz_targets)
        if count <= 0:
            return 0
        self._debug_hiz_mip = (self._debug_hiz_mip + delta) % count
        return self._debug_hiz_mip

    def render_surface_data(self, view: RenderView, vp) -> None:
        if not getattr(self, '_surface_targets', None):
            return
        # Separate opaque/cutout (the SSRT occluder depth/G-buffer) from
        # transparent/transmissive/additive so transparent surfaces do not
        # pollute the canonical SSRT occluder depth buffer.
        occluder_instances: list = []
        transmissive_instances: list = []
        if self.ssrt_gpu is not None:
            for instance in view.visible_instances:
                cls = SSRTGpuPasses.classify_instance(instance)
                if cls in ("opaque", "cutout"):
                    occluder_instances.append(instance)
                elif cls == "transmissive":
                    transmissive_instances.append(instance)
        else:
            occluder_instances = list(view.visible_instances)

        dynamic_occluders = [
            inst for inst in occluder_instances
            if inst.entity not in self._batched_entities
        ]
        batched_available = (
            self._static_batch_mesh is not None
            and self._static_batch_index_count > 0
            and self._batched_surface_program is not None
        )
        if batched_available:
            if dynamic_occluders:
                self._render_opaque_instances(dynamic_occluders, vp)
                self._render_static_batch(vp, clear=False)
            else:
                self._render_static_batch(vp, clear=True)
        else:
            self._render_opaque_instances(occluder_instances, vp)
        self._render_instanced_batches(vp)

        # Transmissive surfaces get their own G-buffer so refraction can read
        # the glass front surface (depth/normal) without polluting the opaque
        # SSRT occluder depth used for GI/AO/SSR tracing.
        if (
            transmissive_instances
            and getattr(self, "_transmission_targets", None) is not None
        ):
            tt = self._transmission_targets
            self.graphics.device.begin_pass(tt.depth, clear=True)
            for instance in transmissive_instances:
                self.graphics.device.set_uniform(self._unlit_program, "u_Model", instance.transform)
                self.graphics.device.set_uniform(self._unlit_program, "u_ViewProjection", vp)
                self.graphics.device.set_uniform(self._unlit_program, "u_BaseColor", (1.0, 1.0, 1.0, 1.0))
                self.graphics.device.set_uniform(self._unlit_program, "u_Emissive", (0.0, 0.0, 0.0))
                count = self.graphics.device.mesh_index_count(instance.mesh)
                if count > 0:
                    self.graphics.device.draw_indexed(instance.mesh, self._unlit_program, count, 1)
            self.graphics.device.end_pass()
            self.graphics.device.begin_pass(tt.normal, clear=True)
            for instance in transmissive_instances:
                self.graphics.device.set_uniform(self._surface_normal_program, "u_Model", instance.transform)
                self.graphics.device.set_uniform(self._surface_normal_program, "u_ViewProjection", vp)
                count = self.graphics.device.mesh_index_count(instance.mesh)
                if count > 0:
                    self.graphics.device.draw_indexed(instance.mesh, self._surface_normal_program, count, 1)
            self.graphics.device.end_pass()
            # Per-material transmission attributes (ior, thickness, roughness,
            # transmission) for the refraction tracer. Clear alpha to 0 so the
            # transmission G-buffer is a strict glass coverage mask.
            self.graphics.device.begin_pass(tt.material, clear=False)
            self.graphics.clear((0.0, 0.0, 0.0, 0.0), depth=1.0)
            for instance in transmissive_instances:
                mat = instance.material
                self.graphics.device.set_uniform(self._transmission_material_program, "u_Model", instance.transform)
                self.graphics.device.set_uniform(self._transmission_material_program, "u_ViewProjection", vp)
                self.graphics.device.set_uniform(self._transmission_material_program, "u_Ior", mat.ior)
                self.graphics.device.set_uniform(self._transmission_material_program, "u_Thickness", mat.thickness)
                self.graphics.device.set_uniform(self._transmission_material_program, "u_Roughness", mat.roughness)
                self.graphics.device.set_uniform(self._transmission_material_program, "u_Transmission", mat.transmission)
                count = self.graphics.device.mesh_index_count(instance.mesh)
                if count > 0:
                    self.graphics.device.draw_indexed(instance.mesh, self._transmission_material_program, count, 1)
            self.graphics.device.end_pass()
            # Per-material optical tint (absorption color/distance).
            self.graphics.device.begin_pass(tt.tint, clear=False)
            self.graphics.clear((0.0, 0.0, 0.0, 0.0), depth=1.0)
            for instance in transmissive_instances:
                mat = instance.material
                self.graphics.device.set_uniform(self._transmission_tint_program, "u_Model", instance.transform)
                self.graphics.device.set_uniform(self._transmission_tint_program, "u_ViewProjection", vp)
                self.graphics.device.set_uniform(
                    self._transmission_tint_program,
                    "u_AbsorptionColor",
                    tuple(float(v) for v in mat.absorption_color),
                )
                self.graphics.device.set_uniform(
                    self._transmission_tint_program,
                    "u_AbsorptionDistance",
                    float(mat.absorption_distance),
                )
                count = self.graphics.device.mesh_index_count(instance.mesh)
                if count > 0:
                    self.graphics.device.draw_indexed(instance.mesh, self._transmission_tint_program, count, 1)
            self.graphics.device.end_pass()

    @staticmethod
    def _skin_palette_data(palette) -> np.ndarray:
        identity = np.eye(4, dtype=np.float32)
        if palette is None:
            mats = np.repeat(identity[None, :, :], 64, axis=0)
        else:
            mats = np.asarray(palette, dtype=np.float32).reshape(-1, 4, 4).copy()
            if len(mats) < 64:
                mats = np.concatenate(
                    [mats, np.repeat(identity[None, :, :], 64 - len(mats), axis=0)],
                    axis=0,
                )
            else:
                mats = mats[:64]
        # moderngl expects a sequence of rows, each a column-major mat4 (16).
        return [
            tuple(float(v) for v in mat.T.reshape(16)) for mat in mats
        ]

    def _render_opaque_instances(self, occluder_instances, vp) -> None:
        """Per-instance G-buffer path for dynamic and skinned instances."""
        self.graphics.device.begin_pass(self._surface_targets.depth, clear=True)
        for instance in occluder_instances:
            skinned = bool(getattr(instance, "skinned", False))
            program = self._skinned_program if skinned else self._unlit_program
            self.graphics.device.set_uniform(program, "u_Model", instance.transform)
            self.graphics.device.set_uniform(program, "u_ViewProjection", vp)
            if skinned:
                self.graphics.device.set_uniform(
                    program, "u_SkinPalette", self._skin_palette_data(getattr(instance, "skin_palette", None))
                )
            self.graphics.device.set_uniform(program, "u_BaseColor", (1.0, 1.0, 1.0, 1.0))
            self.graphics.device.set_uniform(program, "u_Emissive", (0.0, 0.0, 0.0))
            count = self.graphics.device.mesh_index_count(instance.mesh)
            if count > 0:
                self.graphics.device.draw_indexed(instance.mesh, program, count, 1)
        self.graphics.device.end_pass()
        targets = (
            (self._surface_targets.normal, self._surface_normal_program, self._skinned_surface_normal_program, "normal"),
            (self._surface_targets.base_color, self._surface_base_program, self._skinned_surface_base_program, "base"),
            (self._surface_targets.material, self._surface_material_program, self._skinned_surface_material_program, "material"),
            (self._surface_targets.emission, self._surface_emission_program, self._skinned_surface_emission_program, "emission"),
            (self._surface_targets.identity, self._surface_identity_program, self._skinned_surface_identity_program, "identity"),
        )
        for target, program, skinned_program, kind in targets:
            self.graphics.device.begin_pass(target, clear=True)
            for index, instance in enumerate(occluder_instances, 1):
                skinned = bool(getattr(instance, "skinned", False))
                active_program = skinned_program if skinned else program
                self.graphics.device.set_uniform(active_program, "u_Model", instance.transform)
                self.graphics.device.set_uniform(active_program, "u_ViewProjection", vp)
                if skinned:
                    self.graphics.device.set_uniform(
                        active_program,
                        "u_SkinPalette",
                        self._skin_palette_data(getattr(instance, "skin_palette", None)),
                    )
                if kind == "base":
                    self.graphics.device.set_uniform(active_program, "u_BaseColor", instance.material.base_color)
                elif kind == "material":
                    self.graphics.device.set_uniform(active_program, "u_Metallic", instance.material.metallic)
                    self.graphics.device.set_uniform(active_program, "u_Roughness", instance.material.roughness)
                    self.graphics.device.set_uniform(
                        active_program, "u_Unlit",
                        1.0 if instance.material.shading_model is ShadingModel.UNLIT else 0.0,
                    )
                    self.graphics.device.set_uniform(
                        active_program, "u_ReceiveShadow",
                        1.0 if getattr(instance, "receive_shadow", True) else 0.0,
                    )
                elif kind == "emission":
                    self.graphics.device.set_uniform(active_program, "u_Emissive", instance.material.emissive)
                elif kind == "identity":
                    self.graphics.device.set_uniform(active_program, "u_Identity", float(index))
                count = self.graphics.device.mesh_index_count(instance.mesh)
                if count > 0:
                    self.graphics.device.draw_indexed(instance.mesh, active_program, count, 1)
            self.graphics.device.end_pass()

    def _render_static_batch(self, vp, *, clear: bool) -> None:
        st = self._surface_targets
        device = self.graphics.device
        device.begin_pass(
            st.depth,
            clear=clear,
            extra_targets=(st.normal, st.base_color, st.material, st.emission, st.identity),
        )
        device.set_uniform(self._batched_surface_program, "u_ViewProjection", vp)
        device.draw_indexed(
            self._static_batch_mesh,
            self._batched_surface_program,
            index_count=self._static_batch_index_count,
            instance_count=1,
        )
        device.end_pass()
        self.diagnostics.draw_submissions += 1

    def extract_scene(self) -> RenderScene:
        scene = self.scene.extract_from_ecs(self.ecs, self.registrations)
        self._refresh_static_batch(scene)
        self._update_instance_bounds(scene)
        return scene

    def _batch_eligible(self, instance) -> bool:
        mat = getattr(instance, "material", None)
        if mat is None:
            return False
        alpha = getattr(mat, "alpha_mode", None)
        alpha_value = getattr(alpha, "value", alpha)
        if alpha_value not in (None, "opaque"):
            return False
        if float(getattr(mat, "transmission", 0.0) or 0.0) > 0.0:
            return False
        if getattr(instance, "skinned", False):
            return False
        return True

    def _refresh_static_batch(self, scene: RenderScene) -> None:
        if self._static_batch_dirty:
            self._rebuild_static_batch(scene)
            return
        instances = self._batched_instances
        snapshots = self._static_batch_snapshots
        if not instances or snapshots is None:
            return
        current = np.stack(
            [np.asarray(inst.transform, dtype=np.float32) for inst in instances]
        )
        changed = np.any(np.abs(current - snapshots) > 1e-6, axis=(1, 2))
        if not bool(changed.any()):
            return
        for index in np.flatnonzero(changed):
            self._dynamic_entities.add(instances[int(index)].entity)
        self._rebuild_static_batch(scene)

    def _compute_instance_bounds(self, instance):
        local = self._mesh_local_bounds.get(instance.mesh)
        if local is None:
            existing = instance.bounds
            if isinstance(existing, (tuple, list)) and len(existing) == 6:
                return tuple(float(v) for v in existing)
            return None
        (lx0, ly0, lz0), (lx1, ly1, lz1) = local
        local_center = np.array(
            ((lx0 + lx1) * 0.5, (ly0 + ly1) * 0.5, (lz0 + lz1) * 0.5),
            dtype=np.float32,
        )
        local_half = np.array(
            ((lx1 - lx0) * 0.5, (ly1 - ly0) * 0.5, (lz1 - lz0) * 0.5),
            dtype=np.float32,
        )
        transform = np.asarray(instance.transform, dtype=np.float32)
        rotation = transform[:3, :3]
        center = rotation @ local_center + transform[:3, 3]
        half = np.abs(rotation) @ local_half
        return (
            float(center[0]), float(center[1]), float(center[2]),
            float(half[0]), float(half[1]), float(half[2]),
        )

    def _rebuild_static_batch(self, scene: RenderScene) -> None:
        self._static_batch_dirty = False
        self._static_instance_bounds.clear()
        vertex_blocks = []
        index_blocks = []
        chunk_size = max(float(self.settings.shadow.static_shadow_chunk_size), 1e-3)
        shadow_chunks: dict[tuple[int, int], dict] = {}
        batched: set[object] = set()
        batched_instances: list = []
        snapshot_list: list[np.ndarray] = []
        vertex_offset = 0
        identity = 0
        getter = getattr(self.graphics, "cpu_mesh", None)
        for instance in scene.instances:
            entity = instance.entity
            if entity in self._dynamic_entities:
                continue
            if not self._batch_eligible(instance):
                continue
            cpu = getter(instance.mesh) if callable(getter) else None
            if cpu is None:
                continue
            verts = getattr(cpu, "vertices", None)
            names = getattr(getattr(verts, "dtype", None), "names", None)
            if not names or any(k not in names for k in ("position", "normal", "uv")):
                continue
            positions = np.asarray(verts["position"], dtype=np.float32)
            normals = np.asarray(verts["normal"], dtype=np.float32)
            uvs = np.asarray(verts["uv"], dtype=np.float32)
            if len(positions) == 0:
                continue
            transform = np.asarray(instance.transform, dtype=np.float32)
            rotation = transform[:3, :3]
            translation = transform[:3, 3]
            world_positions = positions @ rotation.T + translation
            try:
                normal_matrix = np.linalg.inv(rotation).T
            except Exception:
                normal_matrix = rotation
            world_normals = normals @ normal_matrix.T
            lengths = np.linalg.norm(world_normals, axis=1, keepdims=True)
            lengths[lengths < 1e-8] = 1.0
            world_normals = world_normals / lengths
            identity += 1
            material = instance.material
            shading = getattr(material, "shading_model", None)
            unlit = 1.0 if getattr(shading, "value", shading) == "unlit" else 0.0
            receive = 1.0 if getattr(instance, "receive_shadow", True) else 0.0
            flags = unlit + (2.0 if receive > 0.5 else 0.0)
            block = np.zeros((len(world_positions), 20), dtype=np.float32)
            block[:, 0:3] = world_positions
            block[:, 3:6] = world_normals
            block[:, 6:8] = uvs
            block[:, 8:12] = material.base_color
            block[:, 12:15] = material.emissive
            block[:, 15] = float(material.metallic)
            block[:, 16] = float(material.roughness)
            block[:, 17] = flags
            block[:, 18] = float(identity)
            vertex_blocks.append(block)
            indices = getattr(cpu, "indices", None)
            if indices is None:
                idx = np.arange(len(positions), dtype=np.uint32)
            else:
                idx = np.asarray(indices, dtype=np.uint32)
            index_blocks.append(idx + np.uint32(vertex_offset))
            vertex_offset += len(positions)
            static_bounds = self._compute_instance_bounds(instance)
            if static_bounds is not None:
                instance.bounds = static_bounds
                self._static_instance_bounds[entity.index] = static_bounds
            if getattr(instance, "cast_shadow", False):
                if static_bounds is not None:
                    chunk_center = static_bounds[:3]
                else:
                    chunk_center = world_positions.mean(axis=0)
                cell = (
                    int(math.floor(float(chunk_center[0]) / chunk_size)),
                    int(math.floor(float(chunk_center[2]) / chunk_size)),
                )
                chunk = shadow_chunks.get(cell)
                if chunk is None:
                    chunk = {"vertices": [], "indices": [], "offset": 0}
                    shadow_chunks[cell] = chunk
                chunk["vertices"].append(world_positions)
                chunk["indices"].append(idx + np.uint32(chunk["offset"]))
                chunk["offset"] += len(world_positions)
            batched.add(entity)
            batched_instances.append(instance)
            snapshot_list.append(transform.copy())
        device = self.graphics.device
        if self._static_batch_mesh is not None:
            try:
                device.destroy_mesh(self._static_batch_mesh)
            except Exception:
                pass
            self._static_batch_mesh = None
        self._static_batch_index_count = 0
        for chunk in self._static_shadow_chunks:
            try:
                device.destroy_mesh(chunk["mesh"])
            except Exception:
                pass
        self._static_shadow_chunks = []
        self._static_shadow_mesh = None
        self._static_shadow_index_count = 0
        self._static_shadow_serial += 1
        if shadow_chunks and self._static_shadow_layout is not None:
            total_indices = 0
            for chunk in shadow_chunks.values():
                vertices = np.concatenate(chunk["vertices"], axis=0).astype(np.float32)
                indices = np.concatenate(chunk["indices"], axis=0).astype(np.uint32)
                mesh = device.create_mesh(
                    vertex_layout=self._static_shadow_layout,
                    vertex_count=len(vertices),
                    index_count=len(indices),
                    topology=PrimitiveTopology.TRIANGLES,
                )
                device.update_mesh_vertices(mesh, vertices.tobytes())
                device.update_mesh_indices(mesh, indices.tobytes())
                minimum = vertices.min(axis=0)
                maximum = vertices.max(axis=0)
                center = (minimum + maximum) * 0.5
                half = (maximum - minimum) * 0.5
                self._static_shadow_chunks.append(
                    {
                        "mesh": mesh,
                        "index_count": len(indices),
                        "center": tuple(float(v) for v in center),
                        "half": tuple(float(v) for v in half),
                    }
                )
                total_indices += len(indices)
            self._static_shadow_index_count = total_indices
        self._batched_entities = batched
        self._batched_instances = batched_instances
        self._static_batch_snapshots = (
            np.stack(snapshot_list) if snapshot_list else None
        )
        if not vertex_blocks or self._static_batch_layout is None:
            return
        vertices = np.concatenate(vertex_blocks, axis=0).astype(np.float32)
        indices = np.concatenate(index_blocks, axis=0).astype(np.uint32)
        mesh = device.create_mesh(
            vertex_layout=self._static_batch_layout,
            vertex_count=len(vertices),
            index_count=len(indices),
            topology=PrimitiveTopology.TRIANGLES,
        )
        device.update_mesh_vertices(mesh, vertices.tobytes())
        device.update_mesh_indices(mesh, indices.tobytes())
        self._static_batch_mesh = mesh
        self._static_batch_index_count = len(indices)

    def _update_instance_bounds(self, scene: RenderScene) -> None:
        """Vectorized world-space AABB computation into a flat bounds array."""
        instances = scene.instances
        count = len(instances)
        if count == 0:
            self._bounds_array = np.zeros((0, 6), dtype=np.float32)
            return
        bounds_array = np.full((count, 6), np.nan, dtype=np.float32)
        batched = self._batched_entities
        static_bounds = self._static_instance_bounds
        compute_indices: list[int] = []
        for index, instance in enumerate(instances):
            if instance.entity in batched:
                cached = static_bounds.get(instance.entity.index)
                if cached is not None:
                    bounds_array[index] = cached
                    if instance.bounds != cached:
                        instance.bounds = cached
                    continue
            compute_indices.append(index)
        if not compute_indices:
            self._bounds_array = bounds_array
            return
        # Preserve explicitly provided bounding boxes when no mesh bounds exist.
        for index in compute_indices:
            existing = instances[index].bounds
            if isinstance(existing, (tuple, list)) and len(existing) == 6:
                try:
                    bounds_array[index] = [float(v) for v in existing]
                except Exception:
                    pass
        # Gather per-instance local AABBs and transform them in one batch.
        num_compute = len(compute_indices)
        local_centers = np.zeros((num_compute, 3), dtype=np.float32)
        local_halves = np.zeros((num_compute, 3), dtype=np.float32)
        has_local = np.zeros(num_compute, dtype=bool)
        local_cache: dict[object, tuple[np.ndarray, np.ndarray]] = {}
        mesh_bounds = self._mesh_local_bounds
        for pos, index in enumerate(compute_indices):
            instance = instances[index]
            cached = local_cache.get(instance.mesh)
            if cached is None:
                local = mesh_bounds.get(instance.mesh)
                if local is None:
                    continue
                (lx0, ly0, lz0), (lx1, ly1, lz1) = local
                cached = (
                    np.array(
                        ((lx0 + lx1) * 0.5, (ly0 + ly1) * 0.5, (lz0 + lz1) * 0.5),
                        dtype=np.float32,
                    ),
                    np.array(
                        ((lx1 - lx0) * 0.5, (ly1 - ly0) * 0.5, (lz1 - lz0) * 0.5),
                        dtype=np.float32,
                    ),
                )
                local_cache[instance.mesh] = cached
            local_centers[pos] = cached[0]
            local_halves[pos] = cached[1]
            has_local[pos] = True
        if has_local.any():
            transforms = np.empty((num_compute, 4, 4), dtype=np.float32)
            for pos, index in enumerate(compute_indices):
                transforms[pos] = instances[index].transform
            local_rows = np.flatnonzero(has_local)
            selected = transforms[local_rows]
            rotation = selected[:, :3, :3]
            translation = selected[:, :3, 3]
            # World AABB of a transformed AABB (no 8-corner expansion).
            centers = (
                np.einsum("nij,nj->ni", rotation, local_centers[local_rows])
                + translation
            )
            halves = np.einsum(
                "nij,nj->ni", np.abs(rotation), local_halves[local_rows]
            )
            rows = np.asarray(compute_indices, dtype=np.intp)[local_rows]
            bounds_array[rows, :3] = centers
            bounds_array[rows, 3:6] = halves
        for index in compute_indices:
            row = bounds_array[index]
            if np.isfinite(row).all():
                instances[index].bounds = (
                    float(row[0]),
                    float(row[1]),
                    float(row[2]),
                    float(row[3]),
                    float(row[4]),
                    float(row[5]),
                )
        self._bounds_array = bounds_array

    @staticmethod
    def _frustum_planes(view_projection) -> np.ndarray:
        vp = np.asarray(view_projection, dtype=np.float32).reshape(4, 4)
        planes = np.stack(
            (
                vp[3] + vp[0],
                vp[3] - vp[0],
                vp[3] + vp[1],
                vp[3] - vp[1],
                vp[3] + vp[2],
                vp[3] - vp[2],
            )
        )
        lengths = np.sqrt(np.sum(planes[:, :3] ** 2, axis=1))
        lengths[lengths < 1e-9] = 1.0
        return planes / lengths[:, None]

    @staticmethod
    def _bounds_visible_mask(centers: np.ndarray, halves: np.ndarray, planes: np.ndarray):
        if len(centers) == 0:
            return np.zeros((0,), dtype=bool)
        d = centers @ planes[:, :3].T + planes[:, 3]
        r = halves @ np.abs(planes[:, :3]).T
        return np.all(d >= -r, axis=1)

    @classmethod
    def _bounds_in_frustum(cls, bounds, view_projection) -> bool:
        """Conservative AABB (center, half-extents) vs. frustum test."""
        if bounds is None:
            return True
        try:
            center = np.array(
                [[float(bounds[0]), float(bounds[1]), float(bounds[2])]],
                dtype=np.float32,
            )
            half = np.array(
                [[float(bounds[3]), float(bounds[4]), float(bounds[5])]],
                dtype=np.float32,
            )
        except Exception:
            return True
        planes = cls._frustum_planes(view_projection)
        return bool(cls._bounds_visible_mask(center, half, planes)[0])

    def create_view(self, camera) -> RenderView:
        return self.scene.create_view(camera,(self.graphics.width,self.graphics.height))

    def render_camera(self, camera) -> RendererDiagnostics:
        """Run the standard frame path for a camera.

        Synchronizes ``camera.aspect`` with the current framebuffer, extracts
        the ECS scene, creates the view and renders/presents the frame.
        """
        width = max(1, int(getattr(self.graphics, "framebuffer_width", 1)))
        height = max(1, int(getattr(self.graphics, "framebuffer_height", 1)))
        if hasattr(camera, "aspect"):
            try:
                camera.aspect = float(width) / float(height)
            except Exception:
                pass
        self.extract_scene()
        view = self.create_view(camera)
        return self.render_frame(view)

    def _batch_instances(self, view: RenderView) -> dict[tuple, list]:
        batches = self._batch_cache
        batches.clear()
        for instance in view.visible_instances:
            key = (
                instance.mesh,
                instance.material.name,
                instance.material.shading_model.value,
                instance.material.alpha_mode.value,
                instance.skinned,
            )
            bucket = batches.get(key)
            if bucket is None:
                batches[key] = [instance]
            else:
                bucket.append(instance)
        return batches

    def _world_bounds_points(self, inst) -> list[np.ndarray]:
        """World-space AABB corner points describing an instance.

        Explicit world-space bounds (centre + half extents) are used when
        supplied. Otherwise the world AABB is derived from the mesh's local
        bounds and the instance transform, falling back to the instance world
        position when neither is known.
        """
        bounds = getattr(inst, "bounds", None)
        if bounds is not None:
            cx, cy, cz, ex, ey, ez = (float(v) for v in bounds)
            ex, ey, ez = abs(ex), abs(ey), abs(ez)
            return [
                np.array(
                    [cx + sx * ex, cy + sy * ey, cz + sz * ez], dtype=np.float32
                )
                for sx in (-1.0, 1.0)
                for sy in (-1.0, 1.0)
                for sz in (-1.0, 1.0)
            ]
        local = self._mesh_local_bounds.get(getattr(inst, "mesh", None))
        transform = np.asarray(
            getattr(inst, "transform", np.eye(4)), dtype=np.float32
        )
        if local is not None:
            lo, hi = local
            points = []
            for x in (lo[0], hi[0]):
                for y in (lo[1], hi[1]):
                    for z in (lo[2], hi[2]):
                        world = transform @ np.array([x, y, z, 1.0], dtype=np.float32)
                        points.append(world[:3].astype(np.float32))
            return points
        return [transform[:3, 3].astype(np.float32).copy()]

    @staticmethod
    def _instance_bounds_arrays(instances: list) -> tuple[np.ndarray, np.ndarray]:
        """Return aligned world-space AABB centers/half-extents for instances."""
        count = len(instances)
        if count == 0:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
            )
        centers = np.empty((count, 3), dtype=np.float32)
        halves = np.empty((count, 3), dtype=np.float32)
        for index, inst in enumerate(instances):
            bounds = getattr(inst, "bounds", None)
            if isinstance(bounds, (tuple, list)) and len(bounds) == 6:
                centers[index] = (
                    float(bounds[0]), float(bounds[1]), float(bounds[2])
                )
                halves[index] = (
                    abs(float(bounds[3])), abs(float(bounds[4])), abs(float(bounds[5]))
                )
            else:
                transform = np.asarray(
                    getattr(inst, "transform", np.eye(4)), dtype=np.float32
                )
                centers[index] = transform[:3, 3]
                halves[index] = 0.0
        return centers, halves

    def _light_space_bounds(
        self, view_m: np.ndarray, instances: list
    ) -> tuple[np.ndarray | None, np.ndarray | None]:
        centers, halves = self._instance_bounds_arrays(instances)
        if centers.size == 0:
            return None, None
        rotation = view_m[:3, :3]
        translation = view_m[:3, 3]
        centers_l = centers @ rotation.T + translation
        halves_l = halves @ np.abs(rotation).T
        return (centers_l - halves_l).min(axis=0), (centers_l + halves_l).max(axis=0)

    def _fit_light_bounds(
        self, view_m: np.ndarray, casters: list, receivers: list | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
        """Light-space bounds for the shadow projection.

        XY is fitted to eligible casters (for a directional light the shadow
        footprint has the same light-space XY as the caster). Z additionally
        covers receivers so their depth coordinates stay inside the shadow
        frustum instead of early-outing as lit. Returns
        (caster_mins, caster_maxs, depth_mins, depth_maxs), or None when there
        are no casters.
        """
        caster_mins, caster_maxs = self._light_space_bounds(view_m, casters)
        if caster_mins is None:
            return None
        depth_instances = list(casters)
        if receivers:
            depth_instances.extend(
                i for i in receivers if getattr(i, "receive_shadow", False)
            )
        depth_mins, depth_maxs = self._light_space_bounds(view_m, depth_instances)
        return caster_mins, caster_maxs, depth_mins, depth_maxs

    @staticmethod
    def _camera_basis(camera) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        position = np.asarray(
            getattr(camera, "position", (0.0, 0.0, 5.0)), dtype=np.float32
        )
        target = np.asarray(
            getattr(camera, "target", (0.0, 0.0, 0.0)), dtype=np.float32
        )
        forward = target - position
        norm = float(np.linalg.norm(forward))
        if norm < 1e-6:
            forward = np.array([0.0, 0.0, -1.0], dtype=np.float32)
        else:
            forward = forward / norm
        world_up = np.asarray(
            getattr(camera, "up", (0.0, 1.0, 0.0)), dtype=np.float32
        )
        right = np.cross(forward, world_up)
        rnorm = float(np.linalg.norm(right))
        if rnorm < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            right = right / rnorm
        up = np.cross(right, forward)
        unorm = float(np.linalg.norm(up))
        if unorm < 1e-6:
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        else:
            up = up / unorm
        return position, forward, right, up

    def _camera_slice_corners(
        self, camera, near: float, far: float
    ) -> list[np.ndarray]:
        position, forward, right, up = self._camera_basis(camera)
        tan_half = math.tan(
            math.radians(float(getattr(camera, "fov_y", 60.0))) * 0.5
        )
        aspect = float(getattr(camera, "aspect", 1.0))
        corners: list[np.ndarray] = []
        for depth in (max(float(near), 1e-3), max(float(far), 1e-3)):
            half_h = tan_half * depth
            half_w = half_h * aspect
            center = position + forward * depth
            for sx in (-1.0, 1.0):
                for sy in (-1.0, 1.0):
                    corner = center + right * (sx * half_w) + up * (sy * half_h)
                    corners.append(corner.astype(np.float32))
        return corners

    @staticmethod
    def _light_view_matrix(light_direction: np.ndarray) -> np.ndarray:
        look = np.asarray(light_direction, dtype=np.float32)
        norm = float(np.linalg.norm(look))
        if norm < 1e-6:
            look = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        else:
            look = look / norm
        eye = -look * 20.0
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(look, world_up)
        rnorm = float(np.linalg.norm(right))
        if rnorm < 1e-4:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            right = right / rnorm
        up = np.cross(right, look)
        up = up / np.linalg.norm(up)
        view_m = np.eye(4, dtype=np.float32)
        view_m[0, :3] = right
        view_m[1, :3] = up
        view_m[2, :3] = -look
        view_m[:3, 3] = -np.array(
            [np.dot(right, eye), np.dot(up, eye), -np.dot(look, eye)],
            dtype=np.float32,
        )
        return view_m

    @staticmethod
    def _ortho_matrix(
        mn_xy: np.ndarray,
        mx_xy: np.ndarray,
        near_dist: float,
        far_dist: float,
    ) -> np.ndarray:
        rx = max(float(mx_xy[0] - mn_xy[0]), 1e-4)
        ry = max(float(mx_xy[1] - mn_xy[1]), 1e-4)
        if far_dist <= near_dist:
            far_dist = near_dist + 1.0
        rz = far_dist - near_dist
        return np.array(
            [
                [2.0 / rx, 0, 0, -(mx_xy[0] + mn_xy[0]) / rx],
                [0, 2.0 / ry, 0, -(mx_xy[1] + mn_xy[1]) / ry],
                [0, 0, -2.0 / rz, -(far_dist + near_dist) / rz],
                [0, 0, 0, 1],
            ],
            dtype=np.float32,
        )

    def _cascade_index_for_depth(self, depth: float) -> int | None:
        """Cascade selected for a receiver view-space depth (None = past max)."""
        splits = self._cascade_splits or self.settings.shadow.effective_splits()
        for index, bound in enumerate(splits):
            if float(depth) <= float(bound):
                return index
        return None

    @staticmethod
    def _perspective_matrix(fov_y_deg: float, aspect: float, near: float, far: float) -> np.ndarray:
        f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
        nf = 1.0 / (near - far)
        return np.array(
            [
                [f / aspect, 0.0, 0.0, 0.0],
                [0.0, f, 0.0, 0.0],
                [0.0, 0.0, (far + near) * nf, 2.0 * far * near * nf],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _look_at_matrix(eye: np.ndarray, direction, up) -> np.ndarray:
        forward = np.asarray(direction, dtype=np.float32)
        forward = forward / max(float(np.linalg.norm(forward)), 1e-6)
        up_vec = np.asarray(up, dtype=np.float32)
        right = np.cross(forward, up_vec)
        right_len = float(np.linalg.norm(right))
        if right_len < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        else:
            right = right / right_len
        up_ortho = np.cross(right, forward)
        m = np.eye(4, dtype=np.float32)
        m[0, 0:3] = right
        m[1, 0:3] = up_ortho
        m[2, 0:3] = -forward
        m[0:3, 3] = -np.array(
            [
                np.dot(right, eye),
                np.dot(up_ortho, eye),
                -np.dot(forward, eye),
            ],
            dtype=np.float32,
        )
        return m

    def _select_shadowed_light_indices(
        self, lights: list, budget: int, camera_position
    ) -> list[int]:
        limit = int(budget)
        if limit <= 0:
            return []
        cam = np.asarray(camera_position, dtype=np.float32)
        scored: list[tuple[float, int]] = []
        for index, light in enumerate(lights):
            if not getattr(light, "cast_shadow", False):
                continue
            pos = np.asarray(getattr(light, "position", (0.0, 0.0, 0.0)), dtype=np.float32)
            intensity = max(float(getattr(light, "intensity", 1.0)), 0.0)
            radius = max(float(getattr(light, "radius", 10.0)), 0.1)
            distance = float(np.linalg.norm(pos - cam))
            score = intensity * radius / (1.0 + distance * distance)
            scored.append((score, index))
        scored.sort(reverse=True)
        return [index for _score, index in scored[:limit]]

    def _dynamic_shadow_casters(self):
        shadow_instances = self.scene.instances or []
        casters = [
            instance
            for instance in shadow_instances
            if getattr(instance, "cast_shadow", False)
            and instance.entity not in self._batched_entities
        ]
        centers = []
        halves = []
        has_bounds = []
        for instance in casters:
            bounds = getattr(instance, "bounds", None)
            if isinstance(bounds, (tuple, list)) and len(bounds) == 6:
                centers.append((float(bounds[0]), float(bounds[1]), float(bounds[2])))
                halves.append((float(bounds[3]), float(bounds[4]), float(bounds[5])))
                has_bounds.append(True)
            else:
                centers.append((0.0, 0.0, 0.0))
                halves.append((0.0, 0.0, 0.0))
                has_bounds.append(False)
        return (
            casters,
            np.asarray(centers, dtype=np.float32),
            np.asarray(halves, dtype=np.float32),
            has_bounds,
        )

    @staticmethod
    def _shadow_caster_signature(casters: list) -> tuple:
        parts: list[float] = []
        for caster in casters:
            transform = np.asarray(caster.transform, dtype=np.float32)
            parts.extend(float(v) for v in transform.reshape(-1))
        return tuple(parts)

    @staticmethod
    def _shadow_caster_signature_near(
        casters: list,
        centers: np.ndarray,
        halves: np.ndarray,
        light_position,
        radius: float,
    ) -> tuple:
        if not casters or centers.size == 0:
            return ()
        light = np.asarray(light_position, dtype=np.float32)
        distances = np.linalg.norm(centers - light, axis=1)
        extents = np.linalg.norm(halves, axis=1)
        near_mask = (distances - extents) <= max(float(radius), 0.0)
        parts: list[float] = []
        for index in np.flatnonzero(near_mask):
            transform = np.asarray(casters[int(index)].transform, dtype=np.float32)
            parts.extend(float(v) for v in transform.reshape(-1))
        return tuple(parts)

    def _render_shadow_geometry(
        self,
        target,
        light_vp: np.ndarray,
        casters: list,
        centers: np.ndarray,
        halves: np.ndarray,
        has_bounds: list,
    ) -> int:
        device = self.graphics.device
        device.begin_pass(target, clear=True)
        draw_count = 0
        chunks = self._static_shadow_chunks
        if chunks and self._shadow_static_program is not None:
            static_planes = self._frustum_planes(light_vp)
            chunk_centers = np.asarray([c["center"] for c in chunks], dtype=np.float32)
            chunk_halves = np.asarray([c["half"] for c in chunks], dtype=np.float32)
            chunk_mask = self._bounds_visible_mask(
                chunk_centers, chunk_halves, static_planes
            )
            device.set_uniform(
                self._shadow_static_program, "u_LightViewProjection", light_vp
            )
            for chunk_index, chunk in enumerate(chunks):
                if not bool(chunk_mask[chunk_index]):
                    continue
                index_count = int(chunk["index_count"])
                if index_count <= 0:
                    continue
                device.draw_indexed(
                    mesh=chunk["mesh"],
                    program=self._shadow_static_program,
                    index_count=index_count,
                    instance_count=1,
                )
                draw_count += 1
        if casters:
            mask = self._bounds_visible_mask(
                centers, halves, self._frustum_planes(light_vp)
            )
        else:
            mask = []
        for caster_index, caster in enumerate(casters):
            if has_bounds[caster_index] and not bool(mask[caster_index]):
                continue
            index_count = device.mesh_index_count(caster.mesh)
            if index_count <= 0:
                continue
            skinned = bool(getattr(caster, "skinned", False))
            shadow_program = (
                self._skinned_shadow_program if skinned else self._shadow_program
            )
            device.set_uniform(shadow_program, "u_Model", caster.transform)
            device.set_uniform(
                shadow_program, "u_LightViewProjection", light_vp
            )
            if skinned:
                device.set_uniform(
                    shadow_program,
                    "u_SkinPalette",
                    self._skin_palette_data(getattr(caster, "skin_palette", None)),
                )
            device.draw_indexed(
                mesh=caster.mesh,
                program=shadow_program,
                index_count=index_count,
            )
            draw_count += 1
        if self.instance_batches and self._instanced_shadow_program is not None:
            device.set_uniform(
                self._instanced_shadow_program, "u_LightViewProjection", light_vp
            )
            for batch in self.instance_batches.values():
                if not batch.get("cast_shadow", False) or batch["count"] <= 0:
                    continue
                index_count = device.mesh_index_count(batch["mesh"])
                if index_count <= 0:
                    continue
                device.draw_instanced(
                    batch["mesh"],
                    self._instanced_shadow_program,
                    batch["buffer"],
                    int(batch["count"]),
                    vertex_count=0,
                    index_count=index_count,
                )
                draw_count += 1
        device.end_pass()
        return draw_count

    def _setup_point_shadows(self, view: RenderView) -> None:
        """Render a cube shadow map for the most important shadowed point light."""
        self._point_shadow_light_index = -1
        self._point_shadow_matrices = []
        settings = self.settings.shadow
        if not settings.enabled:
            return
        if not self._point_shadow_targets or self._shadow_program is None:
            return
        budget = min(1, int(settings.max_shadowed_point_lights))
        if budget <= 0:
            return
        points = [light for light in view.lights if light.kind == "point"]
        camera_position = getattr(view.camera, "position", (0.0, 0.0, 0.0))
        selected = self._select_shadowed_light_indices(
            points, budget, camera_position
        )
        if not selected:
            return
        shadow_index = selected[0]
        light = points[shadow_index]
        position = np.asarray(light.position, dtype=np.float32)
        far = max(1.0, float(getattr(light, "radius", 10.0)))
        near = 0.05
        projection = self._perspective_matrix(90.0, 1.0, near, far)
        faces = (
            ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ((-1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
            ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
            ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
            ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
            ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
        )
        matrices = [
            (projection @ self._look_at_matrix(position, direction, up)).astype(np.float32)
            for direction, up in faces
        ]
        self._point_shadow_matrices = matrices
        self._point_shadow_light_index = shadow_index
        casters, centers, halves, has_bounds = self._dynamic_shadow_casters()
        caster_signature = self._shadow_caster_signature_near(
            casters, centers, halves, position, far
        )
        signature = (
            float(position[0]), float(position[1]), float(position[2]),
            far, int(self._static_shadow_serial), caster_signature,
        )
        if self._point_shadow_cache.get(0) == signature:
            return
        device = self.graphics.device
        # Render both faces: an enclosing opaque mesh must occlude a light
        # placed inside it, and from the light's view those are back faces.
        set_cull = getattr(device, "set_cull_state", None)
        if callable(set_cull):
            set_cull(False)
        try:
            for target, matrix in zip(self._point_shadow_targets, matrices):
                self._render_shadow_geometry(
                    target, matrix, casters, centers, halves, has_bounds
                )
            self._point_shadow_cache[0] = signature
        finally:
            if callable(set_cull):
                set_cull(True)

    def _setup_spot_shadows(self, view: RenderView) -> None:
        """Render cached spot shadow maps for the most important spot lights."""
        self._spot_shadow_matrices = []
        self._spot_shadow_light_indices = []
        settings = self.settings.shadow
        if not settings.enabled:
            return
        if not self._spot_shadow_targets or self._shadow_program is None:
            return
        budget = min(len(self._spot_shadow_targets), int(settings.max_shadowed_spot_lights))
        if budget <= 0:
            return
        spots = [light for light in view.lights if light.kind == "spot"]
        camera_position = getattr(view.camera, "position", (0.0, 0.0, 0.0))
        selected = self._select_shadowed_light_indices(spots, budget, camera_position)
        if not selected:
            self._spot_shadow_cache.clear()
            return
        casters, centers, halves, has_bounds = self._dynamic_shadow_casters()
        updates_per_frame = int(settings.local_shadow_updates_per_frame)
        updates_used = 0
        for slot, light_index in enumerate(selected):
            light = spots[light_index]
            position = np.asarray(light.position, dtype=np.float32)
            direction = np.asarray(light.direction, dtype=np.float32)
            if float(np.linalg.norm(direction)) < 1e-6:
                direction = np.array([0.0, 0.0, -1.0], dtype=np.float32)
            else:
                direction = direction / float(np.linalg.norm(direction))
            outer_angle = float(getattr(light, "outer_angle", 45.0))
            fov = float(np.clip(outer_angle * 2.0, 1.0, 179.0))
            far = max(1.0, float(getattr(light, "radius", 10.0)))
            near = 0.05
            up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            if abs(float(np.dot(direction, up))) > 0.99:
                up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            projection = self._perspective_matrix(fov, 1.0, near, far)
            matrix = (
                projection @ self._look_at_matrix(position, direction, up)
            ).astype(np.float32)
            caster_signature = self._shadow_caster_signature_near(
                casters, centers, halves, position, far
            )
            signature = (
                float(position[0]), float(position[1]), float(position[2]),
                float(direction[0]), float(direction[1]), float(direction[2]),
                fov, far, int(self._static_shadow_serial), caster_signature,
            )
            entry = self._spot_shadow_cache.get(slot)
            if entry is not None and entry[0] == signature:
                self._spot_shadow_matrices.append(matrix)
                self._spot_shadow_light_indices.append(light_index)
                continue
            if (
                entry is not None
                and updates_per_frame > 0
                and updates_used >= updates_per_frame
            ):
                # Time-sliced: reuse the previous shadow map/matrix until the
                # next refresh slot becomes available.
                self._spot_shadow_matrices.append(entry[1])
                self._spot_shadow_light_indices.append(light_index)
                continue
            self._render_shadow_geometry(
                self._spot_shadow_targets[slot],
                matrix,
                casters,
                centers,
                halves,
                has_bounds,
            )
            self._spot_shadow_cache[slot] = (signature, matrix)
            self._spot_shadow_matrices.append(matrix)
            self._spot_shadow_light_indices.append(light_index)
            updates_used += 1

    def _compute_cascade_matrices(
        self,
        view: RenderView,
        light_direction: np.ndarray,
        casters: list,
        receivers: list,
    ) -> tuple[list[np.ndarray], np.ndarray]:
        view_m = self._light_view_matrix(light_direction)
        settings = self.settings.shadow
        count = len(self._shadow_targets)
        if count <= 0:
            self._cascade_depth_ranges = []
            self._cascade_world_texels = []
            return [], view_m
        if count == 1 or settings.cascade_count == 1:
            bounds = self._fit_light_bounds(view_m, casters, receivers)
            if bounds is None:
                proj = np.array(
                    [
                        [0.05, 0, 0, 0],
                        [0, 0.05, 0, 0],
                        [0, 0, -0.01, 0],
                        [0, 0, 0, 1],
                    ],
                    dtype=np.float32,
                )
                self._cascade_depth_ranges = [(-100.0, 100.0)]
                self._cascade_world_texels = [1.0]
            else:
                caster_mn, caster_mx, depth_mn, depth_mx = bounds
                pad = 1.0
                mn_xy = caster_mn[:2] - pad
                mx_xy = caster_mx[:2] + pad
                near_dist = -float(depth_mx[2]) - pad
                far_dist = -float(depth_mn[2]) + pad
                proj = self._ortho_matrix(mn_xy, mx_xy, near_dist, far_dist)
                resolution = int(
                    self._cascade_resolutions[0]
                    if self._cascade_resolutions
                    else settings.effective_resolutions()[0]
                )
                extent = float(np.max(mx_xy - mn_xy))
                self._cascade_depth_ranges = [(near_dist, far_dist)]
                self._cascade_world_texels = [
                    max(extent / max(resolution - 1, 1), 1e-5)
                ]
            return [(proj @ view_m).astype(np.float32)], view_m

        splits = settings.effective_splits()
        resolutions = self._cascade_resolutions
        caster_centers, caster_halves = self._instance_bounds_arrays(casters)
        if caster_centers.size:
            rotation = view_m[:3, :3]
            translation = view_m[:3, 3]
            centers_l = caster_centers @ rotation.T + translation
            halves_l = caster_halves @ np.abs(rotation).T
            caster_mins = centers_l - halves_l
            caster_maxs = centers_l + halves_l
            caster_d_low = -caster_maxs[:, 2]
            caster_d_high = -caster_mins[:, 2]
        else:
            caster_mins = np.zeros((0, 3), dtype=np.float32)
            caster_maxs = np.zeros((0, 3), dtype=np.float32)
            caster_d_low = np.zeros((0,), dtype=np.float32)
            caster_d_high = np.zeros((0,), dtype=np.float32)

        matrices: list[np.ndarray] = []
        depth_ranges: list[tuple[float, float]] = []
        world_texels: list[float] = []
        pad = 1.0
        near_bound = max(float(getattr(view.camera, "near", 0.1)), 1e-3)
        for index in range(count):
            far_bound = float(splits[min(index, len(splits) - 1)])
            corners = self._camera_slice_corners(view.camera, near_bound, far_bound)
            slice_pts = np.array(
                [(view_m @ np.append(c, 1.0))[:3] for c in corners],
                dtype=np.float32,
            )
            xy_min = slice_pts[:, :2].min(axis=0)
            xy_max = slice_pts[:, :2].max(axis=0)
            # Light-space depth d = -z_view is positive along the light.
            d_low = -float(slice_pts[:, 2].max())
            d_high = -float(slice_pts[:, 2].min())
            if caster_mins.shape[0]:
                overlap = (
                    (caster_d_low <= d_high + pad)
                    & ~(
                        (caster_maxs[:, 0] < xy_min[0] - pad)
                        | (caster_mins[:, 0] > xy_max[0] + pad)
                        | (caster_maxs[:, 1] < xy_min[1] - pad)
                        | (caster_mins[:, 1] > xy_max[1] + pad)
                    )
                )
                if bool(overlap.any()):
                    selected_min = caster_mins[overlap]
                    selected_max = caster_maxs[overlap]
                    xy_min = np.minimum(xy_min, selected_min[:, :2].min(axis=0))
                    xy_max = np.maximum(xy_max, selected_max[:, :2].max(axis=0))
                    d_low = min(d_low, float(caster_d_low[overlap].min()))
                    d_high = max(d_high, float(caster_d_high[overlap].max()))
            xy_min = xy_min - pad
            xy_max = xy_max + pad
            near_dist = d_low - pad
            far_dist = d_high + pad

            # Stable fitting: square light-space footprint with grid-aligned
            # origin so texel centers do not swim as the camera moves.
            resolution = int(resolutions[index])
            center = 0.5 * (xy_min + xy_max)
            half = float(max((xy_max - xy_min).max() * 0.5, 1e-3))
            texel = (2.0 * half) / max(resolution - 1, 1)
            snap_min_x = math.floor((center[0] - half) / texel) * texel
            snap_min_y = math.floor((center[1] - half) / texel) * texel
            span = resolution * texel
            mn_xy = np.array([snap_min_x, snap_min_y], dtype=np.float32)
            mx_xy = np.array(
                [snap_min_x + span, snap_min_y + span], dtype=np.float32
            )
            proj = self._ortho_matrix(mn_xy, mx_xy, near_dist, far_dist)
            matrices.append((proj @ view_m).astype(np.float32))
            depth_ranges.append((near_dist, far_dist))
            world_texels.append(max(float(texel), 1e-5))
            near_bound = far_bound
        self._cascade_depth_ranges = depth_ranges
        self._cascade_world_texels = world_texels
        return matrices, view_m

    def _debug_shadow_mode(self) -> int:
        view = self.settings.presentation.debug_view
        if view == DebugView.SHADOW_CASCADE_INDEX:
            return 1
        if view == DebugView.SHADOW_COVERAGE:
            return 2
        if view == DebugView.SHADOW_TRANSITION:
            return 3
        return 0

    def _apply_background_uniforms(self, program) -> None:
        """Ask the installed background pass to upload its own uniforms."""
        if self.background_pass is None:
            return
        apply = getattr(self.background_pass, "apply_uniforms", None)
        if callable(apply):
            try:
                apply(self.graphics.device, program)
            except Exception:
                pass

    def _apply_shadow_uniforms(
        self,
        program,
        shadow_enabled: bool,
        camera_forward: np.ndarray,
    ) -> None:
        device = self.graphics.device
        settings = self.settings.shadow
        count = len(self._cascade_matrices)
        identity = np.eye(4, dtype=np.float32)
        matrices = self._cascade_matrices
        resolutions = self._cascade_resolutions
        splits = list(self._cascade_splits)
        if count == 0:
            splits = [1e9, 1e9, 1e9, 1e9]
        while len(splits) < 4:
            splits.append(1e9)
        texels = [
            1.0 / float(resolutions[i]) if i < len(resolutions) else 1.0 / 16.0
            for i in range(4)
        ]
        for i in range(4):
            matrix = (
                matrices[i]
                if i < len(matrices)
                else (matrices[0] if matrices else identity)
            )
            device.set_uniform(program, f"u_ShadowMatrix{i}", matrix)
            target = (
                self._shadow_targets[i]
                if i < len(self._shadow_targets)
                else (self._shadow_targets[0] if self._shadow_targets else None)
            )
            if target is not None and target.depth_texture is not None:
                device.bind_texture(target.depth_texture, unit=4 + i)
            device.set_uniform(program, f"u_ShadowMap{i}", 4 + i)
        device.set_uniform(program, "u_ShadowEnabled", 1 if shadow_enabled else 0)
        device.set_uniform(
            program, "u_CascadeSplits", tuple(float(s) for s in splits[:4])
        )
        device.set_uniform(
            program, "u_CascadeTexel", tuple(float(t) for t in texels)
        )
        depth_ranges = list(self._cascade_depth_ranges[:4])
        while len(depth_ranges) < 4:
            depth_ranges.append((0.0, 1.0))
        world_texels = [
            max(float(w), 1e-5) for w in self._cascade_world_texels[:4]
        ]
        while len(world_texels) < 4:
            world_texels.append(1.0)
        device.set_uniform(
            program,
            "u_CascadeDepthNear",
            tuple(float(near) for near, _ in depth_ranges),
        )
        device.set_uniform(
            program,
            "u_CascadeDepthSpan",
            tuple(max(float(far - near), 1e-4) for near, far in depth_ranges),
        )
        device.set_uniform(
            program, "u_CascadeWorldTexel", tuple(world_texels)
        )
        device.set_uniform(program, "u_CascadeBiasScale", settings.bias_scales())
        device.set_uniform(
            program, "u_CascadeNormalOffsetScale", settings.normal_offset_scales()
        )
        device.set_uniform(program, "u_CascadeCount", int(max(count, 1)))
        device.set_uniform(program, "u_CascadeBlend", float(settings.cascade_blend))
        device.set_uniform(
            program, "u_FilterMode", int(settings.filter_mode_index())
        )
        device.set_uniform(
            program,
            "u_CascadeFilterModes",
            tuple(float(v) for v in settings.filter_mode_indices()),
        )
        device.set_uniform(program, "u_PCFKernel", int(settings.pcf_kernel))
        device.set_uniform(program, "u_PCSSSamples", int(settings.pcss_samples))
        device.set_uniform(program, "u_ShadowBias", float(settings.bias))
        device.set_uniform(
            program, "u_ShadowNormalOffset", float(settings.normal_offset)
        )
        device.set_uniform(
            program, "u_PCSSLightSize", float(settings.pcss_light_size)
        )
        device.set_uniform(
            program,
            "u_CameraForward",
            tuple(float(v) for v in camera_forward),
        )
        device.set_uniform(program, "u_ShadowDebug", int(self._debug_shadow_mode()))

    def apply_shadow_settings(self, settings: ShadowSettings) -> None:
        """Validate and apply a runtime shadow configuration safely.

        Shader-only settings are picked up by the existing per-frame uniform
        upload. GPU shadow targets are recreated only when the effective
        per-cascade resolution tuple changes. Any validation or allocation
        failure leaves the previous settings and resources untouched.
        """
        if not isinstance(settings, ShadowSettings):
            raise TypeError("settings must be a ShadowSettings instance")
        settings.validate()
        new_resolutions = tuple(int(r) for r in settings.effective_resolutions())
        new_splits = tuple(float(s) for s in settings.effective_splits())
        new_spot_resolution = int(settings.spot_shadow_resolution)
        new_point_resolution = int(settings.point_shadow_resolution)
        new_spot_budget = max(0, min(4, int(settings.max_shadowed_spot_lights)))
        new_point_budget = max(0, min(1, int(settings.max_shadowed_point_lights)))
        rebuild = self._initialized and (
            new_resolutions != tuple(self._cascade_resolutions)
            or new_spot_resolution != self._spot_shadow_resolution
            or new_point_resolution != self._point_shadow_resolution
            or new_spot_budget != len(self._spot_shadow_targets)
            or new_point_budget * 6 != len(self._point_shadow_targets)
        )
        new_targets: list = []
        new_spot_targets: list = []
        new_point_targets: list = []
        if rebuild:
            try:
                for resolution in new_resolutions:
                    new_targets.append(
                        self.graphics.create_depth_target(
                            resolution,
                            resolution,
                            TextureFormat.DEPTH32_FLOAT,
                        )
                    )
                for _ in range(new_spot_budget):
                    new_spot_targets.append(
                        self.graphics.create_depth_target(
                            new_spot_resolution,
                            new_spot_resolution,
                            TextureFormat.DEPTH32_FLOAT,
                        )
                    )
                for _ in range(new_point_budget * 6):
                    new_point_targets.append(
                        self.graphics.create_depth_target(
                            new_point_resolution,
                            new_point_resolution,
                            TextureFormat.DEPTH32_FLOAT,
                        )
                    )
            except Exception:
                for target in (*new_targets, *new_spot_targets, *new_point_targets):
                    self.graphics.destroy_render_target(target)
                raise

        old_targets = list(self._shadow_targets)
        old_spot_targets = list(self._spot_shadow_targets)
        old_point_targets = list(self._point_shadow_targets)
        if rebuild:
            self._shadow_targets = new_targets
            self._shadow_target = new_targets[0] if new_targets else None
            self._spot_shadow_targets = new_spot_targets
            self._point_shadow_targets = new_point_targets
            self._spot_shadow_resolution = new_spot_resolution
            self._point_shadow_resolution = new_point_resolution
            self._spot_shadow_cache.clear()
            self._point_shadow_cache.clear()
            self._shadow_memory_bytes = sum(
                resolution * resolution * 4 for resolution in new_resolutions
            )
            self._shadow_memory_bytes += (
                len(new_spot_targets) * new_spot_resolution * new_spot_resolution * 4
            )
            self._shadow_memory_bytes += (
                len(new_point_targets)
                * new_point_resolution
                * new_point_resolution
                * 4
            )
            for target in (*old_targets, *old_spot_targets, *old_point_targets):
                self.graphics.destroy_render_target(target)

        self.settings.shadow = settings
        self.settings.shadow_resolution = new_resolutions[0]
        self._cascade_resolutions = new_resolutions
        self._cascade_splits = new_splits
        self._cascade_matrices = []
        self._cascade_depth_ranges = []
        self._cascade_world_texels = []
        identity = np.eye(4, dtype=np.float32)
        self._shadow_matrix = identity
        self.shadow_manager.settings = settings
        self.shadow_manager.diagnostics.enabled = settings.enabled
        self.shadow_manager.set_cascade_matrices(
            [],
            splits=self._cascade_splits,
            resolutions=self._cascade_resolutions,
        )
        self.shadow_manager.set_shadow_matrix(identity)
        self.shadow_system.resolution = new_resolutions[0]
        self.diagnostics.shadow_cascades = len(new_resolutions)
        self.diagnostics.shadow_cascade_splits = self._cascade_splits
        self.diagnostics.shadow_cascade_resolutions = self._cascade_resolutions
        self.diagnostics.shadow_filter_mode = settings.effective_filter_mode()
        self.diagnostics.shadow_memory_bytes = int(self._shadow_memory_bytes)
        self.diagnostics.shadow_draw_calls = 0

    def shadow_debug_snapshot(self) -> dict[str, object]:
        """Compact S2 diagnostics: cascades, coverage, resolution, cost."""
        settings = self.settings.shadow
        return {
            "cascade_count": len(self._cascade_matrices),
            "splits": tuple(self._cascade_splits),
            "resolutions": tuple(self._cascade_resolutions),
            "filter_mode": settings.effective_filter_mode(),
            "cascade_filter_modes": settings.effective_filter_modes(),
            "pcf_kernel": int(settings.pcf_kernel),
            "pcss_samples": int(settings.pcss_samples),
            "cascade_blend": float(settings.cascade_blend),
            "update_intervals": tuple(settings.update_intervals),
            "matrices": [m.tolist() for m in self._cascade_matrices],
            "memory_bytes": int(self._shadow_memory_bytes),
            "draw_calls": int(self.diagnostics.shadow_draw_calls),
            "debug_view": str(self.settings.presentation.debug_view.value),
        }

    def render_deferred_lighting(
        self,
        view: RenderView,
        camera_position,
        shadow_enabled: bool,
        camera_forward: np.ndarray,
    ) -> None:
        """Deferred direct-lighting resolve from the SurfaceData G-buffer.

        Evaluates the directional light (with shadow cascades) plus arrays of
        point and spot lights (physical inverse-square attenuation with a
        smooth radius/cone window) and writes the direct radiance into the HDR
        target. Replaces the old forward lighting pass.
        """
        prog = self._deferred_light_program
        st = self._surface_targets
        if prog is None or st is None or self._hdr_target is None:
            return
        device = self.graphics.device
        self.graphics.begin_frame()
        device.begin_pass(self._hdr_target, clear=False)
        self.graphics.clear((0.04, 0.06, 0.10, 1.0), depth=1.0)

        device.bind_texture(st.depth.depth_texture, unit=0)
        device.bind_texture(st.normal.color_texture, unit=1)
        device.bind_texture(st.base_color.color_texture, unit=2)
        device.bind_texture(st.material.color_texture, unit=3)
        device.bind_texture(st.emission.color_texture, unit=8)
        device.set_uniform(prog, "u_GBufferDepth", 0)
        device.set_uniform(prog, "u_GBufferNormal", 1)
        device.set_uniform(prog, "u_GBufferBaseColor", 2)
        device.set_uniform(prog, "u_GBufferMaterial", 3)
        device.set_uniform(prog, "u_GBufferEmission", 8)
        device.set_uniform(prog, "u_InvProjection", np.linalg.inv(view.camera.projection_matrix()))
        device.set_uniform(prog, "u_InvView", np.linalg.inv(view.camera.view_matrix()))
        device.set_uniform(prog, "u_CameraPosition", tuple(float(v) for v in camera_position))
        device.set_uniform(prog, "u_ReceiveShadow", 1)
        device.set_uniform(
            prog, "u_AmbientColor", tuple(float(v) for v in self.settings.ambient_color)
        )
        self._apply_shadow_uniforms(prog, shadow_enabled, camera_forward)
        self._apply_background_uniforms(prog)

        directional = next((l for l in view.lights if l.kind == "directional"), None)
        if directional is not None:
            device.set_uniform(prog, "u_DirectionalDirection", directional.direction)
            device.set_uniform(prog, "u_DirectionalColor", directional.color)
            device.set_uniform(prog, "u_DirectionalIntensity", directional.intensity)
        else:
            device.set_uniform(prog, "u_DirectionalDirection", (0.0, -1.0, 0.0))
            device.set_uniform(prog, "u_DirectionalColor", (1.0, 1.0, 1.0))
            device.set_uniform(prog, "u_DirectionalIntensity", 0.0)

        points = [l for l in view.lights if l.kind == "point"]
        spots = [l for l in view.lights if l.kind == "spot"]
        n_point = min(len(points), DEFERRED_MAX_POINT_LIGHTS)
        n_spot = min(len(spots), DEFERRED_MAX_SPOT_LIGHTS)
        zero = (0.0, 0.0, 0.0, 0.0)
        point_pos_radius = [zero] * DEFERRED_MAX_POINT_LIGHTS
        point_color_intensity = [zero] * DEFERRED_MAX_POINT_LIGHTS
        for i in range(n_point):
            light = points[i]
            pos = getattr(light, "position", (0.0, 0.0, 0.0))
            col = getattr(light, "color", (1.0, 1.0, 1.0))
            point_pos_radius[i] = (
                float(pos[0]), float(pos[1]), float(pos[2]), float(light.radius),
            )
            point_color_intensity[i] = (
                float(col[0]), float(col[1]), float(col[2]), float(light.intensity),
            )
        device.set_uniform(prog, "u_PointPosRadius", point_pos_radius)
        device.set_uniform(prog, "u_PointColorIntensity", point_color_intensity)
        device.set_uniform(prog, "u_PointLightCount", n_point)

        spot_pos_radius = [zero] * DEFERRED_MAX_SPOT_LIGHTS
        spot_dir_inner_cos = [zero] * DEFERRED_MAX_SPOT_LIGHTS
        spot_color_intensity = [zero] * DEFERRED_MAX_SPOT_LIGHTS
        spot_outer_cos = [zero] * DEFERRED_MAX_SPOT_LIGHTS
        for i in range(n_spot):
            light = spots[i]
            pos = getattr(light, "position", (0.0, 0.0, 0.0))
            direction = getattr(light, "direction", (0.0, -1.0, 0.0))
            col = getattr(light, "color", (1.0, 1.0, 1.0))
            inner = math.cos(math.radians(float(getattr(light, "inner_angle", 30.0))))
            outer = math.cos(math.radians(float(getattr(light, "outer_angle", 45.0))))
            spot_pos_radius[i] = (
                float(pos[0]), float(pos[1]), float(pos[2]), float(light.radius),
            )
            spot_dir_inner_cos[i] = (
                float(direction[0]), float(direction[1]), float(direction[2]), inner,
            )
            spot_color_intensity[i] = (
                float(col[0]), float(col[1]), float(col[2]), float(light.intensity),
            )
            spot_outer_cos[i] = (outer, 0.0, 0.0, 0.0)
        device.set_uniform(prog, "u_SpotPosRadius", spot_pos_radius)
        device.set_uniform(prog, "u_SpotDirInnerCos", spot_dir_inner_cos)
        device.set_uniform(prog, "u_SpotColorIntensity", spot_color_intensity)
        device.set_uniform(prog, "u_SpotOuterCosArr", spot_outer_cos)
        device.set_uniform(prog, "u_SpotLightCount", n_spot)

        # Point-light cube shadow map (first shadowed point light).
        device.set_uniform(prog, "u_PointShadowLightIndex", int(self._point_shadow_light_index))
        device.set_uniform(prog, "u_PointShadowBias", float(self.settings.shadow.bias))
        device.set_uniform(
            prog, "u_PointShadowNormalOffset", float(self.settings.shadow.normal_offset)
        )
        identity = np.eye(4, dtype=np.float32)
        for face_index in range(6):
            matrix = (
                self._point_shadow_matrices[face_index]
                if face_index < len(self._point_shadow_matrices)
                else identity
            )
            device.set_uniform(prog, f"u_PointShadowMatrix{face_index}", matrix)
            target = (
                self._point_shadow_targets[face_index]
                if face_index < len(self._point_shadow_targets)
                else None
            )
            unit = 12 + face_index
            if target is not None and target.depth_texture is not None:
                device.bind_texture(target.depth_texture, unit=unit)
            device.set_uniform(prog, f"u_PointShadow{face_index}", unit)

        # Spot shadow maps (selected/local, cached per light).
        spot_indices = list(self._spot_shadow_light_indices[:4])
        spot_matrices = list(self._spot_shadow_matrices[:4])
        while len(spot_indices) < 4:
            spot_indices.append(-1)
            spot_matrices.append(identity)
        fallback_spot_tex = None
        if self._spot_shadow_targets:
            fallback_spot_tex = self._spot_shadow_targets[0].depth_texture
        elif self._shadow_targets:
            fallback_spot_tex = self._shadow_targets[0].depth_texture
        for slot in range(4):
            device.set_uniform(prog, f"u_SpotShadowLightIndex{slot}", int(spot_indices[slot]))
            device.set_uniform(prog, f"u_SpotShadowMatrix{slot}", spot_matrices[slot])
            unit = 20 + slot
            target = (
                self._spot_shadow_targets[slot]
                if slot < len(self._spot_shadow_targets)
                else None
            )
            spot_tex = (
                target.depth_texture
                if target is not None and target.depth_texture is not None
                else fallback_spot_tex
            )
            if spot_tex is not None:
                device.bind_texture(spot_tex, unit=unit)
            device.set_uniform(prog, f"u_SpotShadow{slot}", unit)
        device.set_uniform(prog, "u_SpotShadowBias", float(self.settings.shadow.bias))
        device.set_uniform(
            prog,
            "u_SpotShadowNormalOffset",
            float(self.settings.shadow.normal_offset),
        )
        spot_res = max(int(self.settings.shadow.spot_shadow_resolution), 1)
        device.set_uniform(prog, "u_SpotShadowTexel", 1.0 / max(spot_res - 1, 1))

        device.set_depth_state(False, False)
        device.draw_indexed(self._fullscreen_mesh, prog, index_count=3, instance_count=1)
        device.set_depth_state(True, True)
        device.end_pass()
        self.diagnostics.draw_submissions += 1

    def render_frame(self, view: RenderView) -> RendererDiagnostics:
        self.initialize()
        self._frame_index += 1
        self.diagnostics.reset()
        # Detect display/generation drift against self.graphics and resize
        # targets before any passes run.
        metrics = self.graphics.display_metrics
        dw, dh = metrics.drawable_size
        rw, rh = metrics.render_size
        if (
            dw != self._drawable_width
            or dh != self._drawable_height
            or rw != self._render_width
            or rh != self._render_height
            or metrics.generation != self._resize_generation
        ):
            self.resize_targets(dw, dh, generation=metrics.generation)
        view_projection = view.camera.view_projection_matrix()
        submitted = len(view.visible_instances)
        visible_instances = self.visibility.visible_instances_fast(
            view.visible_instances, self._bounds_array, view_projection
        )
        view.visible_instances = visible_instances
        self.diagnostics.submitted_instances = submitted
        self.diagnostics.visible_instances = len(visible_instances)
        self.diagnostics.hiz_mip_count = self.hiz.mip_count
        self.diagnostics.frustum_culled = self.visibility.diagnostics.frustum_culled
        batches=self._batch_instances(view)
        self.diagnostics.batches=len(batches)
        self.diagnostics.active_lights=len(view.lights)
        vp=view.camera.view_projection_matrix()
        camera_position = getattr(view.camera, "position", None)
        if camera_position is None:
            camera_position = np.array([0.0, 0.0, 5.0], dtype=np.float32)
        camera_forward=self._camera_basis(view.camera)[1]

        # Directional shadow pass.
        directional = next((l for l in view.lights if l.kind == "directional"), None)
        shadow_enabled = (
            directional is not None
            and bool(getattr(self.settings.shadow, "enabled", True))
            and bool(getattr(directional, "cast_shadow", False))
            and self._shadow_target is not None
            and self._shadow_target.depth_texture is not None
        )
        if shadow_enabled:
            self.shadow_manager.register_light(
                "directional",
                ShadowLight(
                    kind="directional",
                    position=tuple(float(v) for v in directional.position),
                    direction=tuple(float(v) for v in directional.direction),
                    color=tuple(float(v) for v in directional.color),
                    intensity=float(directional.intensity),
                    cast_shadow=True,
                ),
            )
            # Shadow casters come from the full extracted scene, not the
            # camera-visible instance list, so off-screen geometry still casts.
            shadow_instances = self.scene.instances or view.visible_instances
            casters = self._casters
            receivers = self._receivers
            casters.clear()
            receivers.clear()
            for instance in shadow_instances:
                if getattr(instance, "cast_shadow", False):
                    casters.append(instance)
                if getattr(instance, "receive_shadow", False):
                    receivers.append(instance)
            for instance in casters:
                self.shadow_manager.register_caster_update(
                    instance.entity,
                    instance.mesh,
                    instance.material,
                    instance.transform,
                    bounds=instance.bounds,
                    cast_shadow=instance.cast_shadow,
                    receive_shadow=instance.receive_shadow,
                    skinned=instance.skinned,
                    skin_palette=instance.skin_palette,
                )
            light_direction = np.asarray(directional.direction, dtype=np.float32)
            if float(np.linalg.norm(light_direction)) < 1e-6:
                light_direction = np.array([0.0, -1.0, 0.0], dtype=np.float32)
            else:
                light_direction = light_direction / float(np.linalg.norm(light_direction))
            matrices, _ = self._compute_cascade_matrices(
                view, light_direction, casters, receivers
            )
            self._cascade_matrices = matrices
            self._cascade_splits = self.settings.shadow.effective_splits()[
                : len(matrices)
            ]
            self._cascade_resolutions = tuple(
                self.settings.shadow.effective_resolutions()[: len(matrices)]
            )
            self.shadow_manager.set_cascade_matrices(
                matrices,
                splits=self._cascade_splits,
                resolutions=self._cascade_resolutions,
            )
            self._shadow_matrix = (
                matrices[0] if matrices else np.eye(4, dtype=np.float32)
            )
            draw_count = 0
            dynamic_casters, dyn_centers, dyn_halves, dyn_has_bounds = (
                self._dynamic_shadow_casters()
            )
            for target, light_vp in zip(self._shadow_targets, matrices):
                draw_count += self._render_shadow_geometry(
                    target,
                    light_vp,
                    dynamic_casters,
                    dyn_centers,
                    dyn_halves,
                    dyn_has_bounds,
                )
            self.shadow_system.mark_rendered(draw_count)
            self.shadow_manager.diagnostics.rendered = draw_count
            self.diagnostics.shadow_cascades = len(matrices)
            self.diagnostics.shadow_cascade_splits = self._cascade_splits
            self.diagnostics.shadow_cascade_resolutions = self._cascade_resolutions
            self.diagnostics.shadow_filter_mode = (
                self.settings.shadow.effective_filter_mode()
            )
            self.diagnostics.shadow_memory_bytes = self._shadow_memory_bytes
            self.diagnostics.shadow_draw_calls = draw_count

        self._setup_spot_shadows(view)
        self._setup_point_shadows(view)

        self.render_surface_data(view,vp)

        # Deferred direct-lighting resolve from the SurfaceData G-buffer
        # (replaces the old forward PBR lighting pass).
        self.render_deferred_lighting(
            view, camera_position, shadow_enabled, camera_forward
        )

        self.build_hiz()
        self.render_geaa()
        # Snapshot direct radiance (pre-SSRT) into _direct_radiance_snapshot_target
        # before render_ssrt overwrites _hdr_target with the final composed scene.
        if self._direct_radiance_snapshot_target is not None and self._copy_program is not None:
            self.graphics.device.begin_pass(self._direct_radiance_snapshot_target, clear=True)
            self.graphics.device.bind_texture(self._hdr_target.color_texture, unit=0)
            self.graphics.device.set_uniform(self._copy_program, "u_Source", 0)
            self.graphics.device.draw_indexed(self._fullscreen_mesh, self._copy_program, index_count=3, instance_count=1)
            self.graphics.device.end_pass()
        self.render_ssrt(view, vp, camera_position)
        self.render_volumetric(view, vp, camera_position)

        # Final HDR composition + presentation (W3-5).
        self.render_final_composition(view, vp, camera_position)

        self.graphics.end_frame()
        self.diagnostics.active_shader_variants=len(self.variant_cache)
        self.diagnostics.shadow_allocations=self.shadow_system.diagnostics.directional_allocations+self.shadow_system.diagnostics.spot_allocations+self.shadow_system.diagnostics.point_allocations
        self.diagnostics.frame_passes=4
        return self.diagnostics

    def render_final_composition(self, view: RenderView, vp, camera_position) -> None:
        """Final HDR composition and presentation (W3-5).

        Pipeline:
          OpaqueHDR -> Exposure/Tone Mapping -> Debug View / Triangle Viz ->
          UI -> Debug Overlay -> Presentation

        Optional stages are safely bypassed when disabled.
        """
        settings = self.settings.presentation
        hdr_tex = self._hdr_target.color_texture if self._hdr_target is not None else None
        if hdr_tex is None:
            return

        # Start timing for debug overlay.
        self.debug_overlay.begin_frame()

        # Apply exposure + tone mapping during presentation (HDR_INPUT mode).
        # The HDR target is the source only; presentation writes to the final
        # framebuffer. Writing tone mapping back into _hdr_target here would
        # bind the same texture as both input and output (feedback loop, GPA2-001).
        # Do not render into _hdr_target; keep it valid as the tone-mapping source.
        debug_view = self.settings.presentation.debug_view
        # S2 shadow debug modes are rendered directly by the PBR fragment
        # shader into the HDR target; the fullscreen debug pass only needs to
        # handle the resource-based views.
        if debug_view in (
            DebugView.SHADOW_CASCADE_INDEX,
            DebugView.SHADOW_COVERAGE,
            DebugView.SHADOW_TRANSITION,
        ):
            debug_view = DebugView.NONE
        if debug_view != DebugView.NONE and self.debug_views is not None:
            resources = {}
            if self._surface_targets is not None:
                resources["normals"] = self._surface_targets.normal.color_texture
                resources["depth"] = self._surface_targets.depth.depth_texture
                resources["material"] = self._surface_targets.material.color_texture
            resources["hdr"] = self._hdr_target.color_texture
            # Direct radiance snapshot (pre-SSRT copy) for net SSRT contribution
            # and direct-radiance snapshot views.
            if self._direct_radiance_snapshot_target is not None:
                resources["direct_radiance"] = self._direct_radiance_snapshot_target.color_texture
            # SSRT effect targets.
            if self.ssrt_gpu is not None:
                res = self.ssrt_gpu.resources()
                if res.indirect_diffuse is not None:
                    resources["indirect_diffuse"] = res.indirect_diffuse.color_texture
                if res.ambient_visibility is not None:
                    resources["ambient_visibility"] = res.ambient_visibility.color_texture
                if res.reflection_radiance is not None:
                    resources["reflection_radiance"] = res.reflection_radiance.color_texture
                if res.refraction_radiance is not None:
                    resources["refraction_radiance"] = res.refraction_radiance.color_texture
                if res.opaque_hdr is not None:
                    resources["opaque_hdr"] = res.opaque_hdr.color_texture
            # Hi-Z pyramid targets for mip views.
            if self._hiz_targets:
                resources["hiz_targets"] = self._hiz_targets
                resources["hiz_mip_0"] = self._hiz_targets[0].color_texture
            if self.volumetric_system is not None:
                grid = self.volumetric_system.grid
                resources["volumetric_density"] = grid.density_texture
            if self._shadow_target is not None:
                resources["shadow_visibility"] = self._shadow_target.depth_texture
            dvs = DebugViewSettings(
                view=debug_view,
                exposure=settings.exposure,
                near_plane=settings.near_distance if hasattr(settings, 'near_distance') else 0.1,
                far_plane=settings.far_distance if hasattr(settings, 'far_distance') else 500.0,
                hiz_mip=self._debug_hiz_mip,
            )
            self.debug_views.render(debug_view, resources, dvs, output_target=self._hdr_target)
            self.diagnostics.draw_submissions += 1

        # Triangle debug visualization: drawn into the HDR target before
        # presentation (depth/cull disabled so every triangle and backface is
        # visible). Previously this ran before presentation without binding a
        # target and was overwritten by the presented frame.
        if settings.triangle_debug != TriangleDebugMode.NONE:
            self.render_triangle_debug(view, vp)

        # Presentation mode.
        config = self.graphics.display_config
        scaling_cfg = config.scaling if config is not None else None
        scaling_mode = scaling_cfg.kind if scaling_cfg is not None else "none"
        render_scale = None
        if scaling_cfg is not None and scaling_cfg.kind != "none":
            render_scale = resolve_effective_scale(scaling_cfg)
        upscale_filter = scaling_cfg.upscale_filter if scaling_cfg is not None else "linear"
        preserve_aspect = bool(scaling_cfg.preserve_aspect) if scaling_cfg is not None else False
        self.presentation.present(
            mode=settings.mode,
            hdr_texture=self._hdr_target.color_texture,
            exposure=settings.exposure,
            tone_mapping_enabled=settings.tone_mapping_enabled,
            gamma_correction=settings.gamma_correction,
            constant_color=settings.constant_color,
            output_target=None,  # present to screen
            scaling_mode=scaling_mode,
            color_space=self.graphics.display_metrics.active_color_space.name,
            render_scale=render_scale,
            upscale_filter=upscale_filter,
            preserve_aspect=preserve_aspect,
            render_size=(self._render_width, self._render_height),
        )
        self.diagnostics.draw_submissions += 1

        # UI rendering (after tone mapping, before debug overlay).
        if settings.ui_enabled and self.ui_renderer is not None:
            self._render_ui(view)

        # Debug overlay (renderer diagnostics overlay, independent of dev tools).
        if settings.debug_overlay_enabled:
            self._render_debug_overlay(view)

        # Dev-only F1/F2/F3 overlay (explicit submission snapshot; None in
        # release mode). Drawn after presentation into the presented frame,
        # before graphics.end_frame() swaps buffers.
        self._render_dev_overlay()

        # Update diagnostics.
        self.diagnostics.presentation_mode = settings.mode.value
        self.diagnostics.debug_view = debug_view.value
        self.diagnostics.triangle_debug_mode = self.settings.presentation.triangle_debug.value
        self.diagnostics.debug_overlay_enabled = settings.debug_overlay_enabled
        self.diagnostics.ui_enabled = settings.ui_enabled
        self.diagnostics.frame_time_ms = self.debug_overlay._data.frame_time_ms
        self.diagnostics.fps = self.debug_overlay._data.fps
        self.diagnostics.draw_calls = self.diagnostics.draw_submissions

    def _overlay_dimensions(self) -> tuple[int, int]:
        """Framebuffer (drawable) size used for overlay projection/scissor."""
        gfx = self.graphics
        width = int(getattr(gfx, "framebuffer_width", getattr(gfx, "width", 0)) or 0)
        height = int(getattr(gfx, "framebuffer_height", getattr(gfx, "height", 0)) or 0)
        if width <= 0:
            width = int(getattr(gfx, "width", 0) or 1)
        if height <= 0:
            height = int(getattr(gfx, "height", 0) or 1)
        return max(1, width), max(1, height)

    def _ensure_overlay_renderer(self) -> OverlayRenderer:
        if self.overlay_renderer is None:
            self.overlay_renderer = OverlayRenderer(self.graphics)
        return self.overlay_renderer

    def _render_ui(self, view: RenderView) -> None:
        """Render queued screen-space UI over the existing final image.

        UI is drawn without clearing the default framebuffer so the presented
        image is preserved. Both rects and real glyph-atlas text are batched
        through the overlay renderer.
        """
        ui = self.ui_renderer
        if ui is None:
            return
        rects = ui.get_rects()
        texts = ui.get_texts()
        if not rects and not texts:
            return
        width, height = self._overlay_dimensions()
        renderer = self._ensure_overlay_renderer()
        drew = renderer.render_ui_items(
            rects,
            texts,
            width,
            height,
            scissor=(0, 0, width, height),
        )
        ui.clear()
        if drew:
            self.diagnostics.draw_submissions += 1

    def _render_debug_overlay(self, view: RenderView) -> None:
        """Render the renderer's diagnostics overlay text lines."""
        overlay = self.debug_overlay
        if overlay is None or not overlay.settings.enabled:
            return
        # Update overlay data from diagnostics before reading text lines.
        overlay.update_data(
            width=self.graphics.width,
            height=self.graphics.height,
            backend=getattr(self.graphics.capabilities, "backend", "unknown"),
            debug_view=self.settings.presentation.debug_view.value,
            features=[
                f"ssrt:{int(self.settings.ssrt.enabled)}",
                f"gi:{int(self.settings.gi.enabled)}",
                f"ao:{int(self.settings.ao.enabled)}",
                f"ssr:{int(self.settings.ssr.enabled)}",
                f"volumetrics:{int(self.settings.volumetric.enabled)}",
                f"particles:{int(self.particle_system is not None)}",
            ],
            draw_calls=self.diagnostics.draw_submissions,
            triangle_count=self.diagnostics.visible_instances * 12,  # approx
            render_graph_passes=self.diagnostics.frame_passes,
        )
        lines = overlay.get_lines()
        if not lines:
            return
        submission = OverlaySubmission(
            mode="debug",
            panels=(
                OverlayPanel(
                    title="DEBUG OVERLAY",
                    lines=tuple(lines),
                    color=(0.0, 1.0, 0.0, 1.0),
                ),
            ),
        )
        width, height = self._overlay_dimensions()
        renderer = self._ensure_overlay_renderer()
        if renderer.render_submission(
            submission,
            width,
            height,
            scissor=(0, 0, width, height),
        ):
            self.diagnostics.draw_submissions += 1

    def _render_dev_overlay(self) -> None:
        """Render the dev-only F1/F2/F3 overlay snapshot, if any."""
        provider = self.overlay_provider
        self.last_overlay_submission = None
        if provider is None:
            return
        context = self._build_overlay_context()
        imgui_render = getattr(provider, "render_imgui", None)
        if callable(imgui_render):
            try:
                if imgui_render(self, context):
                    self.diagnostics.draw_submissions += 1
                    return
            except Exception:
                pass
        builder = getattr(provider, "overlay_submission", None)
        if not callable(builder):
            builder = getattr(provider, "build_overlay_snapshot", None)
        if not callable(builder):
            return
        snapshot = builder(context)
        if snapshot is None:
            if self.overlay_renderer is not None:
                self.overlay_renderer.reset_stats()
            return
        panels: list[OverlayPanel] = []
        for panel in getattr(snapshot, "panels", ()) or ():
            title = str(getattr(panel, "title", "") or "")
            raw_lines = getattr(panel, "lines", ()) or ()
            lines = tuple(str(line) for line in raw_lines)
            if not title and not lines:
                continue
            color = getattr(panel, "color", None)
            if color is None:
                color = (0.35, 0.85, 1.0, 1.0)
            try:
                highlight = int(getattr(panel, "highlight", -1))
            except Exception:
                highlight = -1
            panels.append(
                OverlayPanel(
                    title=title,
                    lines=lines,
                    color=tuple(color),
                    highlight=highlight,
                )
            )
        if not panels:
            if self.overlay_renderer is not None:
                self.overlay_renderer.reset_stats()
            return
        submission = OverlaySubmission(
            mode=str(getattr(snapshot, "mode", "off") or "off"),
            panels=tuple(panels),
        )
        self.last_overlay_submission = submission
        width, height = self._overlay_dimensions()
        renderer = self._ensure_overlay_renderer()
        if renderer.render_submission(
            submission,
            width,
            height,
            scissor=(0, 0, width, height),
        ):
            self.diagnostics.draw_submissions += 1

    def _build_overlay_context(self) -> dict[str, object]:
        gfx = self.graphics
        config = getattr(gfx, "display_config", None)
        metrics = getattr(gfx, "display_metrics", None)
        scaling = getattr(config, "scaling", None)
        render_scale = 1.0
        if scaling is not None:
            try:
                render_scale = float(getattr(scaling, "scale", 1.0) or 1.0)
            except Exception:
                render_scale = 1.0
        window_mode = getattr(config, "window_mode", None)
        if window_mode is None:
            window_mode_value = "windowed"
        elif getattr(window_mode, "fullscreen", False):
            window_mode_value = "fullscreen"
        elif getattr(window_mode, "borderless", False):
            window_mode_value = "borderless"
        else:
            window_mode_value = getattr(window_mode, "value", "windowed") or "windowed"
        color_space = getattr(metrics, "active_color_space", None)
        color_space_value = getattr(color_space, "name", color_space)
        if color_space_value is None:
            color_space_value = "srgb"
        display_width, display_height = self._overlay_dimensions()
        try:
            display_width = int(getattr(gfx, "display_width", display_width))
            display_height = int(getattr(gfx, "display_height", display_height))
        except Exception:
            pass
        framebuffer_width, framebuffer_height = self._overlay_dimensions()
        render_width = int(
            getattr(gfx, "render_width", getattr(gfx, "width", framebuffer_width))
        )
        render_height = int(
            getattr(gfx, "render_height", getattr(gfx, "height", framebuffer_height))
        )
        refresh_hz = 0.0
        try:
            refresh_hz = float(getattr(metrics, "active_refresh_hz", 0.0) or 0.0)
        except Exception:
            refresh_hz = 0.0
        features = [
            f"ssrt:{int(self.settings.ssrt.enabled)}",
            f"gi:{int(self.settings.gi.enabled)}",
            f"ao:{int(self.settings.ao.enabled)}",
            f"ssr:{int(self.settings.ssr.enabled)}",
            f"volumetrics:{int(self.settings.volumetric.enabled)}",
            f"particles:{int(self.particle_system is not None)}",
        ]
        # Lightweight dev overlay frame timing (only runs in dev mode; the
        # release path returns before building this context).
        now = time.perf_counter()
        if self._overlay_last_time is not None:
            dt = now - self._overlay_last_time
            if dt > 0.0:
                self._overlay_frame_ms = dt * 1000.0
                instant_fps = 1.0 / dt
                self._overlay_fps = (
                    instant_fps
                    if self._overlay_fps <= 0.0
                    else self._overlay_fps * 0.9 + instant_fps * 0.1
                )
        self._overlay_last_time = now
        context: dict[str, object] = {
            "fps": float(
                self._overlay_fps
                or getattr(self.debug_overlay._data, "fps", 0.0)
                or 0.0
            ),
            "frame_time_ms": float(
                self._overlay_frame_ms
                or getattr(self.debug_overlay._data, "frame_time_ms", 0.0)
                or 0.0
            ),
            "width": framebuffer_width,
            "height": framebuffer_height,
            "display_width": display_width,
            "display_height": display_height,
            "framebuffer_width": framebuffer_width,
            "framebuffer_height": framebuffer_height,
            "render_width": render_width,
            "render_height": render_height,
            "render_scale": render_scale,
            "vsync": bool(getattr(config, "vsync", False)),
            "vsync_mode": str(getattr(metrics, "active_vsync", "on" if getattr(config, "vsync", False) else "off")),
            "fps_limit": float(getattr(config, "fps_limit", 0.0) or 0.0),
            "dpi_scale": float(getattr(metrics, "dpi_scale", 1.0) or 1.0),
            "display_index": int(getattr(metrics, "display_index", 0) or 0),
            "color_space": str(color_space_value).lower(),
            "window_mode": str(window_mode_value).lower() if window_mode_value else "windowed",
            "refresh_hz": refresh_hz,
            "backend": getattr(getattr(gfx, "capabilities", None), "backend", "unknown"),
            "debug_view": self.settings.presentation.debug_view.value,
            "presentation_mode": self.settings.presentation.mode.value,
            "features": features,
            "features_text": ", ".join(features),
            "draw_calls": int(self.diagnostics.draw_submissions),
            "triangle_count": int(self.diagnostics.visible_instances * 12),
            "render_graph_passes": int(self.diagnostics.frame_passes),
            "shader_errors": int(getattr(self.diagnostics, "shader_errors", 0)),
            "framebuffer_errors": int(getattr(self.diagnostics, "framebuffer_errors", 0)),
        }
        provider = self.overlay_context_provider
        if callable(provider):
            try:
                extra = provider()
            except Exception:
                extra = None
            if isinstance(extra, dict):
                context.update(extra)
        return context

    def render_triangle_debug(self, view: RenderView, vp) -> None:
        """Render triangle debug visualization through the real geometry path."""
        mode = self.settings.presentation.triangle_debug
        if mode == TriangleDebugMode.NONE:
            return
        if self.triangle_viz is None:
            return
        if self._hdr_target is None:
            return
        device = self.graphics.device

        cam_pos = getattr(view.camera, "position", np.array([0, 0, 5], dtype=np.float32))
        depth_enabled = mode != TriangleDebugMode.XRAY
        wireframe = mode == TriangleDebugMode.WIREFRAME
        draw_id = 0
        device.begin_pass(self._hdr_target, clear=False)
        try:
            # Fresh depth buffer so front/back ordering is deterministic each
            # frame. The HDR target's depth attachment is not used by the
            # deferred scene passes, so clearing it keeps the scene colour.
            if depth_enabled and hasattr(device, "clear_depth"):
                device.clear_depth(1.0)
            if hasattr(device, "set_depth_state"):
                device.set_depth_state(depth_enabled, depth_enabled)
            if hasattr(device, "set_cull_state"):
                # Only backface-highlight needs back faces visible; the other
                # triangle debug modes render front faces like normal geometry.
                device.set_cull_state(
                    mode is not TriangleDebugMode.BACKFACE_HIGHLIGHT
                )
            if hasattr(device, "set_wireframe"):
                device.set_wireframe(wireframe)
            for instance in view.visible_instances:
                index_count = device.mesh_index_count(instance.mesh)
                if index_count <= 0:
                    continue
                self.triangle_viz.render_triangles(
                    mesh=instance.mesh,
                    program_name=mode.value,
                    model_matrix=instance.transform,
                    view_projection_matrix=vp,
                    camera_position=cam_pos,
                    index_count=index_count,
                    instance_count=1,
                    edge_thickness=self.settings.presentation.triangle_edge_thickness,
                    draw_id=draw_id,
                )
                draw_id += 1
                self.diagnostics.draw_submissions += 1
                self.diagnostics.triangle_count += index_count // 3

            if mode == TriangleDebugMode.ID_COLORS_WITH_EDGES:
                # Second pass: real triangle-boundary lines in wireframe mode
                # drawn over the filled ID-colour pass.
                if hasattr(device, "set_depth_state"):
                    device.set_depth_state(False, False)
                if hasattr(device, "set_wireframe"):
                    device.set_wireframe(True)
                for instance in view.visible_instances:
                    index_count = device.mesh_index_count(instance.mesh)
                    if index_count <= 0:
                        continue
                    self.triangle_viz.render_triangles(
                        mesh=instance.mesh,
                        program_name="edges",
                        model_matrix=instance.transform,
                        view_projection_matrix=vp,
                        camera_position=cam_pos,
                        index_count=index_count,
                        instance_count=1,
                        edge_thickness=self.settings.presentation.triangle_edge_thickness,
                        draw_id=draw_id,
                    )
                    draw_id += 1
                    self.diagnostics.draw_submissions += 1
        finally:
            if hasattr(device, "set_wireframe"):
                device.set_wireframe(False)
            if hasattr(device, "set_cull_state"):
                device.set_cull_state(True)
            if hasattr(device, "set_depth_state"):
                device.set_depth_state(True, True)
            device.end_pass()
