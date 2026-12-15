"""klfields: Karhunen-Loeve expansion of random fields on finite element meshes."""

from . import covariance, mesh, sampling
from .backends import HAS_CPP, HAS_CUDA, available
from .covariance import (
    Callable, Exponential, Isotropic, Matern32, Matern52, RationalQuadratic, SquaredExponential, from_legacy,
)
from .mesh import Mesh
from .sampling import draw_germs, load_samples, save_samples
from .solver import KLExpansion, solve
from .vector import VectorKLExpansion, vector_kl

__version__ = "0.1.0"

__all__ = [
    "solve", "KLExpansion", "vector_kl", "VectorKLExpansion", "Mesh",
    "SquaredExponential", "Exponential", "Matern32", "Matern52", "RationalQuadratic", "Isotropic",
    "Callable", "from_legacy",
    "draw_germs", "save_samples", "load_samples",
    "available", "HAS_CPP", "HAS_CUDA", "covariance", "mesh", "sampling",
]
