"""Procedural UI art: crisp rounded glass panels and vector-style icons."""

from __future__ import annotations

import math

import numpy as np

from engine.resources.texture import CpuTexture, MipLevel


def _upload(gfx, alpha: np.ndarray) -> object:
    """Upload a white RGBA texture with the given coverage mask."""
    h, w = alpha.shape
    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = 255
    rgba[..., 1] = 255
    rgba[..., 2] = 255
    rgba[..., 3] = np.clip(alpha * 255.0, 0.0, 255.0).astype(np.uint8)
    cpu = CpuTexture(
        width=w,
        height=h,
        format="rgba8",
        mip_levels=[MipLevel(width=w, height=h, data=np.ascontiguousarray(rgba))],
    )
    return gfx.create_texture_from_cpu(cpu)


def _rounded_alpha(width: int, height: int, radius: float) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    px = xx + 0.5 - width * 0.5
    py = yy + 0.5 - height * 0.5
    hw = max(1.0, width * 0.5 - 1.0)
    hh = max(1.0, height * 0.5 - 1.0)
    r = max(0.0, min(float(radius), hw, hh))
    qx = np.abs(px) - (hw - r)
    qy = np.abs(py) - (hh - r)
    outside = np.sqrt(np.maximum(qx, 0.0) ** 2 + np.maximum(qy, 0.0) ** 2)
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    dist = outside + inside - r
    return np.clip(0.5 - dist, 0.0, 1.0)


def _icon_coords(size: int):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    half = size * 0.5
    x = (xx + 0.5 - half) / half
    y = (yy + 0.5 - half) / half
    return x, y, half


def _reel_alpha(size: int) -> np.ndarray:
    x, y, half = _icon_coords(size)
    radius = np.sqrt(x * x + y * y)
    disc = np.clip((0.86 - radius) * half + 0.5, 0.0, 1.0)
    cutouts = np.clip((0.12 - radius) * half + 0.5, 0.0, 1.0)
    for index in range(6):
        angle = math.radians(index * 60.0 + 30.0)
        hx = math.cos(angle) * 0.46
        hy = math.sin(angle) * 0.46
        hole_dist = np.sqrt((x - hx) ** 2 + (y - hy) ** 2)
        hole = np.clip((0.17 - hole_dist) * half + 0.5, 0.0, 1.0)
        cutouts = np.maximum(cutouts, hole)
    return disc * (1.0 - cutouts)


def _sparkle_alpha(size: int) -> np.ndarray:
    x, y, half = _icon_coords(size)
    # Four-point astroid sparkle.
    field = 1.0 - (np.abs(x) ** 0.6 + np.abs(y) ** 0.6)
    return np.clip(field * 14.0 + 0.5, 0.0, 1.0)


def _diamond_alpha(size: int) -> np.ndarray:
    x, y, half = _icon_coords(size)
    field = 1.0 - (np.abs(x) + np.abs(y))
    return np.clip(field * 22.0 + 0.5, 0.0, 1.0)


class UIAssets:
    """Cached GPU textures for HUD panels and icons."""

    def __init__(self, gfx) -> None:
        self.gfx = gfx
        self._cache: dict[tuple, object] = {}

    def solid(self) -> object:
        key = ("solid",)
        tex = self._cache.get(key)
        if tex is None:
            tex = _upload(self.gfx, np.ones((4, 4), dtype=np.float32))
            self._cache[key] = tex
        return tex

    def rounded(self, width: float, height: float, radius: float) -> object:
        w = max(2, int(round(width)))
        h = max(2, int(round(height)))
        r = max(0.0, float(radius))
        key = ("rounded", w, h, round(r, 2))
        tex = self._cache.get(key)
        if tex is None:
            tex = _upload(self.gfx, _rounded_alpha(w, h, r))
            self._cache[key] = tex
        return tex

    def icon(self, name: str) -> object:
        key = ("icon", str(name))
        tex = self._cache.get(key)
        if tex is not None:
            return tex
        size = 96
        if name == "reel":
            alpha = _reel_alpha(size)
        elif name == "sparkle":
            alpha = _sparkle_alpha(size)
        elif name == "diamond":
            alpha = _diamond_alpha(size)
        else:
            alpha = np.zeros((size, size), dtype=np.float32)
        tex = _upload(self.gfx, alpha)
        self._cache[key] = tex
        return tex


__all__ = ["UIAssets"]
