"""Compatibility shim: the pygame input backend now lives in Core."""

import importlib as _importlib

import pygame  # noqa: F401  (kept for back-compat patch targets)

_mod = _importlib.import_module('engine.input.pygame.device')
globals().update({k: v for k, v in vars(_mod).items() if not k.startswith('__')})
if hasattr(_mod, '__all__'):
    __all__ = list(_mod.__all__)
