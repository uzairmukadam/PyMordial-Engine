"""Earth atmosphere LUT pass (Sébastien Hillaire 2020 model).

Owns the GPU lookup tables and their baking:
- Transmittance LUT (256x64): optical depth / multi-component extinction.
- Multiple-Scattering LUT (32x32): 2nd-order + infinite geometric-series energy.
- Sky-View LUT (192x108): real-time sky radiance parameterized by view zenith
  and sun azimuth.

Static LUTs (transmittance, multiple-scattering) are baked only when the
atmosphere constants change their signature; the sky-view LUT is baked every
frame because it depends on the dynamic sun direction and observer altitude.
"""

from __future__ import annotations

import moderngl

from engine.gfx.shader_utils import load_shader

# Module-local shader directory (resolved relative to this file, never CWD).
_MODULE_SHADER_DIR = __import__("pathlib").Path(__file__).resolve().parent / "shaders"


def _load_module_shader(name: str) -> str:
    """Loads a module-local shader, expanding #include against the engine dir."""
    path = _MODULE_SHADER_DIR / name
    return load_shader(path)


class EarthAtmospherePass:
    """Manages the Earth atmosphere GPU LUTs and their baking."""

    __slots__ = (
        "ctx",
        "transmittance_w",
        "transmittance_h",
        "multiscat_size",
        "sky_view_w",
        "sky_view_h",
        "transmittance_lut",
        "transmittance_fbo",
        "multiscattering_lut",
        "multiscattering_fbo",
        "sky_view_lut",
        "sky_view_fbo",
        "transmittance_prog",
        "multiscat_prog",
        "sky_view_prog",
        "transmittance_vao",
        "multiscat_vao",
        "sky_view_vao",
        "_luts_dirty",
        "_prev_sig",
    )

    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx

        self.transmittance_w = 256
        self.transmittance_h = 64
        self.multiscat_size = 32
        self.sky_view_w = 192
        self.sky_view_h = 108

        self.transmittance_lut = self._make_lut(self.transmittance_w, self.transmittance_h)
        self.transmittance_fbo = self.ctx.framebuffer(color_attachments=[self.transmittance_lut])
        self.multiscattering_lut = self._make_lut(self.multiscat_size, self.multiscat_size)
        self.multiscattering_fbo = self.ctx.framebuffer(color_attachments=[self.multiscattering_lut])
        self.sky_view_lut = self._make_lut(self.sky_view_w, self.sky_view_h)
        self.sky_view_fbo = self.ctx.framebuffer(color_attachments=[self.sky_view_lut])

        quad_vert = load_shader("fullscreen_quad.vert")
        self.transmittance_prog = self.ctx.program(
            vertex_shader=quad_vert, fragment_shader=_load_module_shader("hillaire_transmittance.frag")
        )
        self.multiscat_prog = self.ctx.program(
            vertex_shader=quad_vert, fragment_shader=_load_module_shader("hillaire_multiscattering.frag")
        )
        self.sky_view_prog = self.ctx.program(
            vertex_shader=quad_vert, fragment_shader=_load_module_shader("hillaire_sky_view.frag")
        )

        self.transmittance_vao = self.ctx.vertex_array(self.transmittance_prog, [])
        self.multiscat_vao = self.ctx.vertex_array(self.multiscat_prog, [])
        self.sky_view_vao = self.ctx.vertex_array(self.sky_view_prog, [])

        self._luts_dirty = True
        self._prev_sig: tuple | None = None

    def _make_lut(self, w: int, h: int) -> moderngl.Texture:
        tex = self.ctx.texture((w, h), components=4, dtype="f2")
        tex.filter = (moderngl.LINEAR, moderngl.LINEAR)
        tex.repeat_x = False
        tex.repeat_y = False
        return tex

    def mark_dirty(self) -> None:
        """Flags the static LUTs for regeneration."""
        self._luts_dirty = True

    def _set_common_uniforms(self, prog: moderngl.Program, atmo: object) -> None:
        """Uploads Earth atmosphere constants to a shader program."""
        def _set(name: str, value: object) -> None:
            u = prog.get(name, None)
            if u is not None:
                u.value = value

        _set("u_RBottom", float(getattr(atmo, "planet_radius", 6360000.0)))
        _set("u_RTop", float(getattr(atmo, "atmosphere_radius", 6460000.0)))
        _set("u_H_R", float(getattr(atmo, "h_r", 8000.0)))
        _set("u_H_M", float(getattr(atmo, "h_m", 1200.0)))
        _set("u_HO_Center", float(getattr(atmo, "ozone_center", 25000.0)))
        _set("u_HO_Width", float(getattr(atmo, "ozone_width", 15000.0)))
        rb = getattr(atmo, "rayleigh_beta", (5.802e-6, 13.558e-6, 33.100e-6))
        _set("u_RayleighBeta", (float(rb[0]), float(rb[1]), float(rb[2])))
        mie = float(getattr(atmo, "mie_beta", 3.996e-6))
        _set("u_MieBetaScat", mie * 0.90)
        _set("u_MieBetaExt", mie)
        _set("u_MieG", float(getattr(atmo, "mie_asymmetry", 0.80)))
        ob = getattr(atmo, "ozone_beta", (0.650e-6, 1.881e-6, 0.085e-6))
        _set("u_OzoneBeta", (float(ob[0]), float(ob[1]), float(ob[2])))
        ga = float(getattr(atmo, "ground_albedo", 0.15))
        _set("u_GroundAlbedo", (ga, ga, ga))
        _set("u_Turbidity", float(getattr(atmo, "turbidity", 1.0)))

    def _restore_fbo(self, prev_fbo: object, prev_viewport: tuple) -> None:
        if prev_fbo is not None:
            try:
                prev_fbo.use()
                self.ctx.viewport = prev_viewport
                return
            except Exception:
                pass
        if getattr(self.ctx, "screen", None) is not None:
            try:
                self.ctx.screen.use()
            except Exception:
                pass
        self.ctx.viewport = prev_viewport

    def bake_static_luts(self, atmo: object) -> None:
        """Bakes the transmittance and multiple-scattering LUTs."""
        prev_fbo = self.ctx.fbo
        prev_viewport = self.ctx.viewport
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

        self.transmittance_fbo.use()
        self.ctx.viewport = (0, 0, self.transmittance_w, self.transmittance_h)
        self._set_common_uniforms(self.transmittance_prog, atmo)
        self.transmittance_vao.render(moderngl.TRIANGLES, vertices=3)

        self.multiscattering_fbo.use()
        self.ctx.viewport = (0, 0, self.multiscat_size, self.multiscat_size)
        self.transmittance_lut.use(location=0)
        u_trans = self.multiscat_prog.get("u_TransmittanceLUT", None)
        if u_trans is not None:
            u_trans.value = 0
        self._set_common_uniforms(self.multiscat_prog, atmo)
        self.multiscat_vao.render(moderngl.TRIANGLES, vertices=3)

        self._luts_dirty = False
        self._restore_fbo(prev_fbo, prev_viewport)

    def update(
        self,
        atmo: object,
        camera_pos: tuple[float, float, float],
        sun_dir: tuple[float, float, float],
        sun_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
        sun_intensity: float = 4.0,
    ) -> None:
        """Bakes static LUTs if dirty and evaluates the real-time sky-view LUT."""
        sig = (
            tuple(getattr(atmo, "rayleigh_beta", ())),
            getattr(atmo, "mie_beta", 0.0),
            getattr(atmo, "mie_asymmetry", 0.0),
            getattr(atmo, "turbidity", 0.0),
            getattr(atmo, "ground_albedo", 0.0),
            tuple(getattr(atmo, "ozone_beta", ())),
            getattr(atmo, "planet_radius", 0.0),
            getattr(atmo, "atmosphere_radius", 0.0),
            getattr(atmo, "h_r", 0.0),
            getattr(atmo, "h_m", 0.0),
            getattr(atmo, "ozone_center", 0.0),
            getattr(atmo, "ozone_width", 0.0),
        )
        if sig != self._prev_sig:
            self._prev_sig = sig
            self._luts_dirty = True

        if self._luts_dirty:
            self.bake_static_luts(atmo)

        prev_fbo = self.ctx.fbo
        prev_viewport = self.ctx.viewport
        self.ctx.disable(moderngl.DEPTH_TEST)
        self.ctx.disable(moderngl.BLEND)

        self.sky_view_fbo.use()
        self.ctx.viewport = (0, 0, self.sky_view_w, self.sky_view_h)
        self.transmittance_lut.use(location=0)
        self.multiscattering_lut.use(location=1)
        u_trans = self.sky_view_prog.get("u_TransmittanceLUT", None)
        if u_trans is not None:
            u_trans.value = 0
        u_ms = self.sky_view_prog.get("u_MultiScatteringLUT", None)
        if u_ms is not None:
            u_ms.value = 1

        self._set_common_uniforms(self.sky_view_prog, atmo)

        r_bottom = float(getattr(atmo, "planet_radius", 6360000.0))
        cam_p = (float(camera_pos[0]), r_bottom + max(1.0, float(camera_pos[1])), float(camera_pos[2]))
        u_cam = self.sky_view_prog.get("u_CameraWorldPos", None)
        if u_cam is not None:
            u_cam.value = cam_p
        u_sun = self.sky_view_prog.get("u_SunDirection", None)
        if u_sun is not None:
            u_sun.value = (-float(sun_dir[0]), -float(sun_dir[1]), -float(sun_dir[2]))
        u_col = self.sky_view_prog.get("u_SunColor", None)
        if u_col is not None:
            u_col.value = (float(sun_color[0]), float(sun_color[1]), float(sun_color[2]))
        u_lux = self.sky_view_prog.get("u_SunIntensity", None)
        if u_lux is not None:
            u_lux.value = float(sun_intensity)

        self.sky_view_vao.render(moderngl.TRIANGLES, vertices=3)
        self._restore_fbo(prev_fbo, prev_viewport)

    def destroy(self) -> None:
        for obj in (
            self.transmittance_fbo,
            self.transmittance_lut,
            self.multiscattering_fbo,
            self.multiscattering_lut,
            self.sky_view_fbo,
            self.sky_view_lut,
            self.transmittance_prog,
            self.multiscat_prog,
            self.sky_view_prog,
        ):
            try:
                obj.release()
            except Exception:
                pass


__all__ = ["EarthAtmospherePass"]
