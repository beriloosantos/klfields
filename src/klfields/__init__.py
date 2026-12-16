"""klfields: Karhunen-Loeve expansion of random fields on finite element meshes."""

from . import covariance, io, mesh, sampling
from .backends import HAS_CPP, HAS_CUDA, available, covariance_matrix
from .resources import KLFieldsResourceWarning, estimate_memory
from .covariance import (
    Callable, Exponential, Isotropic, Matern32, Matern52, RationalQuadratic, SquaredExponential, from_legacy,
)
from .mesh import Mesh
from .sampling import draw_germs, load_samples, save_samples
from .solver import KLExpansion, solve
from .vector import VectorKLExpansion, vector_kl

__version__ = "0.2.0"

__all__ = [
    "solve", "KLExpansion", "vector_kl", "VectorKLExpansion", "Mesh",
    "SquaredExponential", "Exponential", "Matern32", "Matern52", "RationalQuadratic", "Isotropic",
    "Callable", "from_legacy",
    "draw_germs", "save_samples", "load_samples", "covariance_matrix", "estimate_memory",
    "KLFieldsResourceWarning",
    "available", "HAS_CPP", "HAS_CUDA", "covariance", "io", "mesh", "sampling",
]
