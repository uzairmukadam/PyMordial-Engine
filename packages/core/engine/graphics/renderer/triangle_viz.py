"""W3-5 Triangle visualization system.

Provides permanent geometry debug modes:

- ID_COLORS: each triangle gets a deterministic diagnostic color
- WIREFRAME: wireframe-only mode showing actual triangle boundaries
- ID_COLORS_WITH_EDGES: diagnostic colors with visible edges
- BACKFACE_HIGHLIGHT: front faces keep diagnostic colors, back faces use contrasting color
- XRAY: visibility of occluded triangles (depth testing disabled)

Uses real mesh submission (mesh handles, VAOs, index buffers, instance data,
camera transforms) - not reconstructed from the color buffer.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from engine import ShaderStage


class TriangleDebugMode(str, Enum):
    NONE = "none"
    ID_COLORS = "id_colors"
    WIREFRAME = "wireframe"
    ID_COLORS_WITH_EDGES = "id_colors_with_edges"
    BACKFACE_HIGHLIGHT = "backface_highlight"
    XRAY = "xray"


@dataclass(slots=True)
class TriangleDebugSettings:
    mode: TriangleDebugMode = TriangleDebugMode.NONE
    edge_thickness: float = 1.0
    backface_highlight: bool = False
    xray_enabled: bool = False


class TriangleVisualization:
    """Manages GPU triangle debug visualization.

    Executes through the real geometry submission path using existing mesh
    handles, VAOs, index buffers, instance data, and camera transforms.
    """

    def __init__(self, graphics) -> None:
        self.graphics = graphics
        self._programs: dict[str, object] = {}
        self._initialized = False

    def initialize(self) -> None:
        if self._initialized:
            return
        self._initialized = True
        gfx = self.graphics.device

        # Shared vertex shader: passes through model/view/projection, outputs
        # a deterministic primitive ID derived from gl_InstanceID and
        # gl_VertexID (gl_PrimitiveID is not available in all profiles).
        debug_vert = (
            "#version 450 core\n"
            "in vec3 position;\n"
            "in vec3 normal;\n"
            "in vec2 uv0;\n"
            "uniform mat4 u_Model;\n"
            "uniform mat4 u_ViewProjection;\n"
            "uniform int u_DrawID;\n"
            "flat out int v_PrimitiveID;\n"
            "out vec3 v_Normal;\n"
            "out vec3 v_WorldPosition;\n"
            "void main() {\n"
            "    vec4 world = u_Model * vec4(position, 1.0);\n"
            "    v_WorldPosition = world.xyz;\n"
            "    v_Normal = normalize(mat3(u_Model) * normal);\n"
            "    v_PrimitiveID = u_DrawID + int(gl_VertexID / 3);\n"
            "    gl_Position = u_ViewProjection * world;\n"
            "}\n"
        )

        # ID colors fragment shader: deterministic color from primitive ID.
        id_frag = (
            "#version 450 core\n"
            "flat in int v_PrimitiveID;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "void main() {\n"
            "    uint id = uint(v_PrimitiveID);\n"
            "    uint r = (id * 2654435761u) & 255u;\n"
            "    uint g = (id * 40503u) & 255u;\n"
            "    uint b = (id * 22463u) & 255u;\n"
            "    out_Color = vec4(vec3(r, g, b) / 255.0, 1.0);\n"
            "}\n"
        )
        self._programs["id_colors"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, debug_vert, "tri_id.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, id_frag, "tri_id.frag"),
        }, name="tri_id_colors")

        # Wireframe fragment shader: solid diagnostic color.
        wire_frag = (
            "#version 450 core\n"
            "layout(location=0) out vec4 out_Color;\n"
            "void main() { out_Color = vec4(0.0, 1.0, 0.0, 1.0); }\n"
        )
        self._programs["wireframe"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, debug_vert, "tri_wire.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, wire_frag, "tri_wire.frag"),
        }, name="tri_wireframe")

        # ID colors with edges fragment shader.
        edge_frag = (
            "#version 450 core\n"
            "flat in int v_PrimitiveID;\n"
            "in vec3 v_Normal;\n"
            "in vec3 v_WorldPosition;\n"
            "uniform mat4 u_ViewProjection;\n"
            "uniform vec3 u_CameraPosition;\n"
            "uniform float u_EdgeThickness;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "void main() {\n"
            "    uint id = uint(v_PrimitiveID);\n"
            "    uint r = (id * 2654435761u) & 255u;\n"
            "    uint g = (id * 40503u) & 255u;\n"
            "    uint b = (id * 22463u) & 255u;\n"
            "    vec3 base = vec3(r, g, b) / 255.0;\n"
            "    // Approximate screen-space edge detection via normal variation.\n"
            "    vec3 view_dir = normalize(u_CameraPosition - v_WorldPosition);\n"
            "    float edge = dot(abs(v_Normal), view_dir) * 0.5 + 0.5;\n"
            "    edge = smoothstep(0.5, 0.5 + u_EdgeThickness * 0.01, edge);\n"
            "    out_Color = vec4(mix(base * 0.3, base, edge), 1.0);\n"
            "}\n"
        )
        self._programs["id_colors_with_edges"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, debug_vert, "tri_edge.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, edge_frag, "tri_edge.frag"),
        }, name="tri_id_colors_with_edges")

        # Backface highlight fragment shader.
        backface_frag = (
            "#version 450 core\n"
            "flat in int v_PrimitiveID;\n"
            "in vec3 v_Normal;\n"
            "in vec3 v_WorldPosition;\n"
            "uniform vec3 u_CameraPosition;\n"
            "layout(location=0) out vec4 out_Color;\n"
            "void main() {\n"
            "    uint id = uint(v_PrimitiveID);\n"
            "    uint r = (id * 2654435761u) & 255u;\n"
            "    uint g = (id * 40503u) & 255u;\n"
            "    uint b = (id * 22463u) & 255u;\n"
            "    vec3 base = vec3(r, g, b) / 255.0;\n"
            "    vec3 view_dir = normalize(u_CameraPosition - v_WorldPosition);\n"
            "    float facing = dot(v_Normal, view_dir);\n"
            "    vec3 color = facing < 0.0 ? vec3(1.0, 0.0, 0.0) : base;\n"
            "    out_Color = vec4(color, 1.0);\n"
            "}\n"
        )
        self._programs["backface_highlight"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, debug_vert, "tri_bf.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, backface_frag, "tri_bf.frag"),
        }, name="tri_backface_highlight")

        # Edge overlay shader used by ID_COLORS_WITH_EDGES when drawn in
        # wireframe polygon mode.
        edge_only_frag = (
            "#version 450 core\n"
            "layout(location=0) out vec4 out_Color;\n"
            "void main() { out_Color = vec4(0.03, 0.03, 0.03, 1.0); }\n"
        )
        self._programs["edges"] = gfx.create_program({
            ShaderStage.VERTEX: gfx.create_shader(ShaderStage.VERTEX, debug_vert, "tri_edges.vert"),
            ShaderStage.FRAGMENT: gfx.create_shader(ShaderStage.FRAGMENT, edge_only_frag, "tri_edges.frag"),
        }, name="tri_edges")

    def render_triangles(
        self,
        mesh,
        program_name: str,
        model_matrix,
        view_projection_matrix,
        camera_position,
        index_count: int,
        instance_count: int = 1,
        edge_thickness: float = 1.0,
        draw_id: int = 0,
    ) -> None:
        """Render geometry with the selected triangle debug mode.

        Uses the real mesh submission path - no fake geometry, no source mesh
        mutation.
        """
        # XRAY shares the ID-color shader; the renderer disables depth testing
        # for the whole triangle-debug pass, so all triangles are visible.
        lookup_name = "id_colors" if program_name == "xray" else program_name
        prog = self._programs.get(lookup_name)
        if prog is None:
            return
        device = self.graphics.device
        device.set_uniform(prog, "u_Model", model_matrix)
        device.set_uniform(prog, "u_ViewProjection", view_projection_matrix)
        device.set_uniform(prog, "u_CameraPosition", tuple(float(v) for v in camera_position))
        device.set_uniform(prog, "u_DrawID", draw_id)
        if program_name == "id_colors_with_edges":
            device.set_uniform(prog, "u_EdgeThickness", edge_thickness)
        device.draw_indexed(mesh, prog, index_count=index_count, instance_count=instance_count)

    def shutdown(self) -> None:
        self._initialized = False
        self._programs = {}


__all__ = [
    "TriangleDebugMode",
    "TriangleDebugSettings",
    "TriangleVisualization",
]
