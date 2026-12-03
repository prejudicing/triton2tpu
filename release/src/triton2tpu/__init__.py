"""Installed compiler API. Target and frontend dependencies live in pinned profiles."""
__version__ = "0.1.0rc1"
from .api import compile_kernel, compile_model, compile_resnet18
__all__ = ["compile_kernel", "compile_model", "compile_resnet18", "__version__"]
