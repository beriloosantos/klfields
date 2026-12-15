"""Covariance models.

All built-in models are stationary and written as ``C(x, y) = sigma^2 rho(r)``
with ``r = |A^{-1}(x - y)|`` and ``A = diag(length_scale)``, so anisotropy is
handled by scaling coordinates once. The compiled backends evaluate the
unit-length correlations, and :class:`Callable` is a pure-Python fallback for
arbitrary user kernels.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable as _Fn

import numpy as np
from scipy.spatial.distance import cdist

_EMPTY = np.zeros(0)

__all__ = [
    "Covariance",
    "SquaredExponential",
    "Exponential",
    "Matern32",
    "Matern52",
    "RationalQuadratic",
    "Isotropic",
    "Callable",
    "from_legacy",
    "to_dict",
    "from_dict",
]


@dataclass(frozen=True)
class Covariance:
    """Base class for stationary covariance models."""

    sigma: float = 1.0
    length_scale: float | tuple[float, ...] = 1.0
    #: kernel id shared with the C++/CUDA backends (see _core/kernels.hpp)
    kind: int = field(default=-1, init=False, repr=False)

    @property
    def variance(self) -> float:
        return float(self.sigma) ** 2

    def scale_points(self, points: np.ndarray) -> np.ndarray:
        """Divide coordinates by the length scale(s): shape ``(n, dim)``."""
        pts = np.ascontiguousarray(points, dtype=float)
        ls = np.asarray(self.length_scale, dtype=float)
        if np.any(ls <= 0):
            raise ValueError("length_scale must be positive")
        if ls.ndim and ls.size != pts.shape[1]:
            raise ValueError(f"length_scale has {ls.size} entries but points have dim {pts.shape[1]}")
        return np.ascontiguousarray(pts / ls)

    def correlation(self, r: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def backend_args(self) -> tuple:
        """(kind, sigma^2, param, table, rmax) for the compiled kernels."""
        return (self.kind, self.variance, 0.0, _EMPTY, 0.0)

    def __call__(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Covariance matrix between point sets ``x (n, d)`` and ``y (m, d)`` (NumPy reference)."""
        xs = self.scale_points(np.atleast_2d(x))
        ys = self.scale_points(np.atleast_2d(y))
        r = cdist(xs, ys)  # exact differences; |x|^2+|y|^2-2xy loses accuracy at r ~ 0
        return self.variance * self.correlation(r)


@dataclass(frozen=True)
class SquaredExponential(Covariance):
    """``sigma^2 exp(-r^2 / 2)`` (Gaussian kernel). The package default."""

    kind: int = field(default=0, init=False, repr=False)

    def correlation(self, r):
        return np.exp(-0.5 * r**2)


@dataclass(frozen=True)
class Exponential(Covariance):
    """``sigma^2 exp(-r)`` (Matern nu=1/2); has analytic 1D KL eigenpairs."""

    kind: int = field(default=1, init=False, repr=False)

    def correlation(self, r):
        return np.exp(-r)


@dataclass(frozen=True)
class Matern32(Covariance):
    """Matern with nu = 3/2."""

    kind: int = field(default=2, init=False, repr=False)

    def correlation(self, r):
        a = np.sqrt(3.0) * r
        return (1.0 + a) * np.exp(-a)


@dataclass(frozen=True)
class Matern52(Covariance):
    """Matern with nu = 5/2."""

    kind: int = field(default=3, init=False, repr=False)

    def correlation(self, r):
        a = np.sqrt(5.0) * r
        return (1.0 + a + a**2 / 3.0) * np.exp(-a)


@dataclass(frozen=True)
class RationalQuadratic(Covariance):
    """``sigma^2 (1 + r^2 / (2 alpha))^-alpha``; scale mixture of squared exponentials
    (alpha -> inf gives SquaredExponential)."""

    alpha: float = 1.0
    kind: int = field(default=4, init=False, repr=False)

    def correlation(self, r):
        return (1.0 + r**2 / (2.0 * self.alpha)) ** (-self.alpha)

    def backend_args(self):
        return (self.kind, self.variance, float(self.alpha), _EMPTY, 0.0)


@dataclass(frozen=True)
class Isotropic(Covariance):
    """Any user isotropic correlation ``rho(r)`` (with ``rho(0) = 1``), at compiled speed.

    ``rho`` is tabulated once on ``[0, rmax]`` (``n_table`` points) and the
    C++/GPU backends interpolate linearly, so a Python function costs nothing
    per matrix entry. ``rmax`` defaults to where ``|rho|`` falls below 1e-10
    (searched up to r = 100). The NumPy backend calls ``rho`` exactly.

    Example: ``Isotropic(lambda r: np.exp(-r) * np.cos(2 * r), sigma=0.5, length_scale=0.2)``
    """

    rho: _Fn[[np.ndarray], np.ndarray] | None = None
    rmax: float | None = None
    n_table: int = 20001
    kind: int = field(default=5, init=False, repr=False)

    def __post_init__(self):
        if self.rho is None:
            raise ValueError("Isotropic needs rho(r)")
        r0 = float(np.asarray(self.rho(np.zeros(1)))[0])
        if not np.isclose(r0, 1.0):
            raise ValueError(f"rho(0) must be 1 (got {r0}); put the variance in sigma")
        rmax = self.rmax
        if rmax is None:
            rr = np.linspace(0.0, 100.0, 100001)
            big = np.nonzero(np.abs(self.rho(rr)) > 1e-10)[0]
            rmax = float(rr[min(big[-1] + 2, rr.size - 1)])
        grid = np.linspace(0.0, rmax, self.n_table)
        object.__setattr__(self, "rmax", rmax)
        object.__setattr__(self, "_table", np.ascontiguousarray(self.rho(grid), dtype=float))

    def correlation(self, r):
        return np.asarray(self.rho(r), dtype=float)

    def backend_args(self):
        return (self.kind, self.variance, 0.0, self._table, float(self.rmax))


@dataclass(frozen=True)
class Callable(Covariance):
    """Fully general user covariance ``func(x, y) -> (n, m)`` (e.g. non-stationary).

    Runs on the NumPy backend in blocks (matrix-free supported). For isotropic
    kernels prefer :class:`Isotropic`, which runs at compiled speed.
    """

    func: _Fn[[np.ndarray, np.ndarray], np.ndarray] | None = None

    def __call__(self, x, y):
        if self.func is None:
            raise ValueError("Callable covariance needs func")
        return np.asarray(self.func(np.atleast_2d(x), np.atleast_2d(y)), dtype=float)


def from_legacy(sigma_kl: float, l_kl: float) -> Exponential:
    """Model used in the pre-package scripts (legacy/).

    Those scripts computed ``sigma^2 exp(-|x - y| / (2 l^2))``. The CAD report
    describes it as the squared exponential, but the distance is not squared, so
    it is an exponential kernel with correlation length ``2 l^2``. This helper
    reproduces it exactly for regression comparisons.
    """
    return Exponential(sigma=sigma_kl, length_scale=2.0 * l_kl**2)


def to_dict(cov: Covariance) -> dict:
    """JSON-serializable description of a covariance model (for files).

    Models defined by Python functions (``Isotropic``, ``Callable``) are described by
    their type and numeric parameters only, with ``"restorable": False``.
    """
    from dataclasses import fields as _fields

    params, restorable = {}, True
    for f in _fields(cov):
        if not f.init:
            continue
        v = getattr(cov, f.name)
        if callable(v):
            restorable = False
            continue
        params[f.name] = np.asarray(v, dtype=float).tolist() if np.ndim(v) else (
            v.item() if isinstance(v, np.generic) else v)
    return {"type": type(cov).__name__, "params": params, "restorable": restorable}


def from_dict(d: dict) -> Covariance:
    """Inverse of :func:`to_dict` for the built-in models."""
    if not d.get("restorable", True):
        raise ValueError(f"a {d['type']} covariance is defined by a Python function and cannot be restored "
                         "from a file: pass covariance=... when loading")
    cls = {c.__name__: c for c in (SquaredExponential, Exponential, Matern32, Matern52, RationalQuadratic)}.get(
        d["type"])
    if cls is None:
        raise ValueError(f"unknown covariance type {d['type']!r}")
    params = dict(d["params"])
    if isinstance(params.get("length_scale"), list):
        params["length_scale"] = tuple(params["length_scale"])
    return cls(**params)
