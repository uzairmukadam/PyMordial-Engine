"""PyMordial Engine Core public API.

Top-level public surface is intentionally small: only stable concepts actually
implemented. Internal executor/queue implementation classes are not exported.

Dependency direction: Project -> Modules -> Core. Core never imports Modules or
Projects.
"""

from engine.runtime.app import AppConfig, Application
from engine.runtime.loading import LoadingPhase, LoadingState
from engine.runtime.loop import EngineLoop
from engine.runtime.manifest import MODULE_API_VERSION, ModuleManifest, build_manifest, validate_manifest
from engine.runtime.module import Module
from engine.runtime.native import (
    NATIVE_MODULE_ABI_VERSION,
    NativeModuleBridge,
    load_module_entry,
)
from engine.runtime.modules import ModuleHost, ModuleRegistry
from engine.shared.config import CVar, ConfigRegistry
from engine.shared.diagnostics import Diagnostics
from engine.shared.events import Event, EventBus
from engine.shared.logging import Logger, LogLevel
from engine.shared.time import Stopwatch, Time
from engine.tasks.handles import CancelledError, TaskHandle, TaskState
from engine.tasks.system import CancellationToken, TaskSystem
from engine.resources.manager import ResourceManager
from engine.resources.identity import ResourceKey
from engine.resources.handles import ResourceHandle
from engine.resources.states import ResourceState
from engine.resources.vfs import VFS
from engine.resources.mesh import CpuMesh, MeshBounds
from engine.resources.texture import CpuTexture
from engine.ecs.world import World
from engine.ecs.entity import Entity
from engine.ecs.transforms import TransformStorage, TransformView
from engine.ecs.transforms import trs_to_mat4
from engine.graphics.graphics import Graphics
from engine.graphics.device import GraphicsDevice, GraphicsDeviceError
from engine.graphics.handles import (
    BufferHandle,
    MeshHandle,
    NULL_HANDLE,
    RenderTargetHandle,
    SamplerHandle,
    ShaderHandle,
    TextureHandle,
)
from engine.graphics.types import (
    BlendMode,
    BlendFactor,
    BufferType,
    BufferUsage,
    CullMode,
    DepthCompare,
    GraphicsCapabilities,
    PrimitiveTopology,
    ShaderStage,
    TextureFormat,
    TextureUsage,
    VertexAttribute,
    VertexFormat,
    VertexLayout,
)
from engine.graphics.materials import Material, default_unlit_material, default_lit_material
from engine.graphics.cameras import PerspectiveCamera, OrthographicCamera
from engine.graphics.lights import DirectionalLight, PointLight, SpotLight
from engine.graphics.renderer3d import ForwardRenderer3D, RenderItem, RenderQueue
from engine.graphics.renderer2d import ForwardRenderer2D, SpriteItem
from engine.graphics.render_graph import RenderPass, RenderGraph, RenderGraphError, RenderGraphReport
from engine.graphics.features import RenderFeature, RenderFeatureRegistry
from engine.graphics.render_targets import RenderTarget, RenderTargetManager
from engine.graphics.culling import FrustumCuller
from engine.graphics.shaders import ShaderSource, ShaderCompiler, ShaderIncludeError
from engine.physics.device import PhysicsDevice, PhysicsDeviceError
from engine.physics.ecs_sync import PhysicsBody, PhysicsSync
from engine.physics.handles import BodyHandle, ColliderHandle, JointHandle, NULL_HANDLE
from engine.physics.physics import Physics
from engine.physics.types import (
    BodyDescription,
    BodyType,
    ColliderDescription,
    ColliderShape,
    CollisionFilter,
    CollisionLayer,
    CollisionEvent,
    JointDescription,
    JointType,
    OverlapResult,
    QueryFilter,
    RayHit,
    SensorEvent,
    ShapeCastHit,
    PhysicsCapabilities,
)
from engine.input.input import Input
from engine.input.device import InputDevice, InputDeviceError
from engine.input.types import (
    GamepadAxis,
    GamepadButton,
    GamepadDeviceInfo,
    GamepadState,
    InputState,
    Key,
    KeyEvent,
    KeyState,
    MouseButton,
    MouseButtonEvent,
    MouseButtonState,
    MouseMotionEvent,
    MouseState,
    MouseWheelEvent,
    KeyboardState,
)
from engine.world.world import World as GameWorld
from engine.world.scene import (
    Prefab,
    Scene,
    SceneNode,
    SpawnPoint,
    deserialize_prefab,
    deserialize_scene,
    instantiate_scene,
    serialize_prefab,
    serialize_scene,
)
from engine.animation import (
    AnimationClip,
    Bone,
    BoneChannel,
    GltfAnimationData,
    GltfCharacter,
    Pose,
    Skeleton,
    blend_local_poses,
    compute_global_transforms,
    load_animation_library,
    load_animation_packs,
    load_gltf_animations,
    load_gltf_character,
    parse_gltf_animation,
    retarget_clips_to_skeleton,
    sample_pose,
)
from engine.world.spatial_index import SpatialIndex
from engine.world.streaming import (
    ChunkSource,
    ChunkStatus,
    SingleWorldStreamer,
    StaticChunkSource,
    WorldStreamer,
)
from engine.debug import (
    ENV_DEBUG,
    ENV_DEBUG_MENU,
    ActionOption,
    ChoiceOption,
    DebugMenuSystem,
    DebugOption,
    DebugOptions,
    InfoOption,
    NumberOption,
    ToggleOption,
    debug_menu_enabled_from_env,
)
from engine.audio.audio import Audio
from engine.audio.device import AudioDevice, AudioDeviceError
from engine.audio.spatial import compute_left_right_gains, compute_spatial_gain_pan
from engine.audio.types import (
    AudioCapabilities,
    ListenerState,
    NULL_PLAYBACK,
    NULL_SOUND,
    PlaybackHandle,
    Sound,
    SpatialSettings,
)

# Engine / Core API version for this reset. Not preserved from the legacy engine.
ENGINE_API_VERSION = "1.0.0"

__all__ = [
    "Bone",
    "Skeleton",
    "BoneChannel",
    "AnimationClip",
    "sample_pose",
    "Pose",
    "blend_local_poses",
    "compute_global_transforms",
    "GltfAnimationData",
    "GltfCharacter",
    "load_gltf_animations",
    "load_gltf_character",
    "load_animation_library",
    "load_animation_packs",
    "retarget_clips_to_skeleton",
    "parse_gltf_animation",
    # version
    "ENGINE_API_VERSION",
    # application
    "AppConfig",
    "Application",
    "EngineLoop",
    "LoadingPhase",
    "LoadingState",
    # module
    "Module",
    "ModuleHost",
    "ModuleRegistry",
    "NATIVE_MODULE_ABI_VERSION",
    "NativeModuleBridge",
    "load_module_entry",
    # manifest
    "MODULE_API_VERSION",
    "ModuleManifest",
    "build_manifest",
    "validate_manifest",
    # shared
    "CVar",
    "ConfigRegistry",
    "Diagnostics",
    "Event",
    "EventBus",
    "Logger",
    "LogLevel",
    "Stopwatch",
    "Time",
    # tasks
    "CancellationToken",
    "CancelledError",
    "TaskHandle",
    "TaskState",
    "TaskSystem",
    # resources
    "ResourceManager",
    "ResourceKey",
    "ResourceHandle",
    "ResourceState",
    "VFS",
    "CpuMesh",
    "MeshBounds",
    "CpuTexture",
    # ecs
    "World",
    "Entity",
    "TransformStorage",
    "TransformView",
    "trs_to_mat4",
    # graphics
    "Graphics",
    "GraphicsDevice",
    "GraphicsDeviceError",
    "BufferHandle",
    "MeshHandle",
    "NULL_HANDLE",
    "RenderTargetHandle",
    "SamplerHandle",
    "ShaderHandle",
    "TextureHandle",
    "BlendMode",
    "BlendFactor",
    "BufferType",
    "BufferUsage",
    "CullMode",
    "DepthCompare",
    "GraphicsCapabilities",
    "PrimitiveTopology",
    "ShaderStage",
    "TextureFormat",
    "TextureUsage",
    "VertexAttribute",
    "VertexFormat",
    "VertexLayout",
    "Material",
    "default_unlit_material",
    "default_lit_material",
    "PerspectiveCamera",
    "OrthographicCamera",
    "DirectionalLight",
    "PointLight",
    "SpotLight",
    "ForwardRenderer3D",
    "RenderItem",
    "RenderQueue",
    "ForwardRenderer2D",
    "SpriteItem",
    "RenderPass",
    "RenderGraph",
    "RenderGraphError",
    "RenderGraphReport",
    "RenderFeature",
    "RenderFeatureRegistry",
    "RenderTarget",
    "RenderTargetManager",
    "FrustumCuller",
    "ShaderSource",
    "ShaderCompiler",
    "ShaderIncludeError",
    # physics
    "Physics",
    "PhysicsDevice",
    "PhysicsDeviceError",
    "BodyHandle",
    "ColliderHandle",
    "JointHandle",
    "NULL_HANDLE",
    "BodyDescription",
    "BodyType",
    "ColliderDescription",
    "ColliderShape",
    "CollisionFilter",
    "CollisionLayer",
    "CollisionEvent",
    "JointDescription",
    "JointType",
    "OverlapResult",
    "QueryFilter",
    "RayHit",
    "SensorEvent",
    "ShapeCastHit",
    "PhysicsCapabilities",
    "PhysicsBody",
    "PhysicsSync",
    # input
    "Input",
    "InputDevice",
    "InputDeviceError",
    "InputState",
    "Key",
    "KeyEvent",
    "KeyState",
    "MouseButton",
    "MouseButtonEvent",
    "MouseButtonState",
    "MouseMotionEvent",
    "MouseState",
    "MouseWheelEvent",
    "KeyboardState",
    "GamepadAxis",
    "GamepadButton",
    "GamepadDeviceInfo",
    "GamepadState",
    # world
    "GameWorld",
    "SpawnPoint",
    "SceneNode",
    "Prefab",
    "Scene",
    "serialize_scene",
    "deserialize_scene",
    "serialize_prefab",
    "deserialize_prefab",
    "instantiate_scene",
    "SpatialIndex",
    "ChunkSource",
    "ChunkStatus",
    "StaticChunkSource",
    "WorldStreamer",
    "SingleWorldStreamer",
    # debug
    "ENV_DEBUG",
    "ENV_DEBUG_MENU",
    "debug_menu_enabled_from_env",
    "DebugMenuSystem",
    "DebugOptions",
    "DebugOption",
    "ToggleOption",
    "ChoiceOption",
    "NumberOption",
    "ActionOption",
    "InfoOption",
    # audio
    "Audio",
    "AudioDevice",
    "AudioDeviceError",
    "AudioCapabilities",
    "ListenerState",
    "NULL_PLAYBACK",
    "NULL_SOUND",
    "PlaybackHandle",
    "Sound",
    "SpatialSettings",
    "compute_spatial_gain_pan",
    "compute_left_right_gains",
]
