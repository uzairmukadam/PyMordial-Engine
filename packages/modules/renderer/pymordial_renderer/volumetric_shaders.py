"""Compatibility shim: renderer now lives in Core."""

import importlib as _importlib

_mod = _importlib.import_module('engine.graphics.renderer.volumetric_shaders')
globals().update({k: v for k, v in vars(_mod).items() if not k.startswith('__')})
if hasattr(_mod, '__all__'):
    __all__ = list(_mod.__all__)
