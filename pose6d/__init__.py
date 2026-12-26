from . import bop, calib, camera, metrics, se3, symmetry
from .estimate import Estimate
from .fuse import FuseResult, Fuser, fuse

__version__ = "0.1.0"

_lazy = {
    "Estimator": "estimator",
    "solve": "solve",
    "Correspondences": "solve",
    "ObjectModel": "bop",
    "load_models": "bop",
}


def __getattr__(name):
    if name in _lazy:
        from importlib import import_module
        return getattr(import_module(f".{_lazy[name]}", __name__), name)
    raise AttributeError(name)
