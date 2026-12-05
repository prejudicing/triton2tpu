"""Installed compiler API. Target and frontend dependencies live in pinned profiles."""
__version__ = "0.2.0rc1"
from .api import compile_kernel, compile_model, compile_resnet18, compile_source
from .frontend import TensorSpec, kernel, empty, empty_like, parameter, flatten, export_model
__all__ = ["compile_kernel", "compile_model", "compile_resnet18", "compile_source", "__version__",
           "TensorSpec", "kernel", "empty", "empty_like", "parameter", "flatten", "export_model"]
