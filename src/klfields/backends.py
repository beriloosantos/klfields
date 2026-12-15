"""Backend dispatch: NumPy reference, C++/OpenMP, GPU (CuPy/NVRTC)."""

from __future__ import annotations

import numpy as np

from .covariance import Callable, Covariance

try:  # compiled CPU backend
    from . import _cpu  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - source checkout without build
    _cpu = None

from .gpu import HAS_GPU

HAS_CPP = _cpu is not None
HAS_CUDA = HAS_GPU  # backwards-compatible name

__all__ = ["available", "default_backend", "CovarianceOperator", "covariance_matrix", "HAS_CPP", "HAS_CUDA"]


def available() -> list[str]:
    out = ["numpy"]
    if HAS_CPP:
        out.append("cpp")
    if HAS_GPU:
        out.append("cuda")
    return out


def default_backend() -> str:
    """C++ by default; the GPU is opt-in (``backend="cuda"``) because small
    problems and FP64 on consumer GPUs are often faster on the CPU."""
    return "cpp" if HAS_CPP else "numpy"


class CovarianceOperator:
    """Covariance matrix ``Q_ij = C(x_i, x_j)`` exposed as dense or matrix-free.

    ``matmat`` never materialises Q for the ``cpp``/``cuda`` backends.
    """

    def __init__(self, cov: Covariance, points: np.ndarray, backend: str | None = None, precision: str = "double"):
        self.cov = cov
        self.points = np.ascontiguousarray(points, dtype=float)
        self.n = self.points.shape[0]
        backend = backend or default_backend()
        if isinstance(cov, Callable) and backend != "numpy":
            backend = "numpy"  # general user kernels are Python-only
        if backend not in available():
            raise RuntimeError(f"backend {backend!r} not available (have {available()})")
        self.backend = backend
        self.precision = precision
        if backend != "numpy":
            self._scaled = cov.scale_points(self.points)
            self._args = cov.backend_args()
        if backend == "cuda":
            from .gpu import GpuCovariance

            self._dev = GpuCovariance(self._scaled, self._args, precision)

    # -- dense -------------------------------------------------------------
    def dense(self) -> np.ndarray:
        if self.backend == "numpy":
            return self.cov(self.points, self.points)
        if self.backend == "cuda":
            return self._dev.dense()
        return _cpu.dense(self._scaled, *self._args)

    def packed(self) -> np.ndarray:
        """Lower triangle incl. diagonal, row-major (half the memory of dense)."""
        if self.backend != "numpy" and HAS_CPP:
            return _cpu.packed(self._scaled, *self._args)
        return self.dense()[np.tril_indices(self.n)]

    # -- matrix-free ---------------------------------------------------------
    def matmat(self, X: np.ndarray) -> np.ndarray:
        X = np.ascontiguousarray(X, dtype=float)
        squeeze = X.ndim == 1
        if squeeze:
            X = X[:, None]
        if self.backend == "cuda":
            Y = self._dev.matmat(X)
        elif self.backend == "cpp":
            Y = _cpu.matmat(self._scaled, *self._args, X)
        else:
            Y = self._numpy_blocked(X)
        return Y[:, 0] if squeeze else Y

    def _numpy_blocked(self, X: np.ndarray, block: int = 2048) -> np.ndarray:
        Y = np.empty_like(X)
        for s in range(0, self.n, block):
            Y[s : s + block] = self.cov(self.points[s : s + block], self.points) @ X
        return Y

    def cross(self, other_points: np.ndarray) -> np.ndarray:
        """``C(other_points, self.points)`` of shape ``(m, n)``."""
        other = np.ascontiguousarray(other_points, dtype=float)
        if self.backend != "numpy" and HAS_CPP:
            return _cpu.cross(self.cov.scale_points(other), self._scaled, *self._args)
        return self.cov(other, self.points)


def covariance_matrix(points, covariance: Covariance, other=None, *, backend: str | None = None,
                      precision: str = "double", check_memory: bool = True) -> np.ndarray:
    """Dense covariance matrix ``C(x_i, y_j)`` with the compiled backends.

    ``points`` (and ``other``) are point arrays ``(n, dim)`` or meshes; without
    ``other`` the result is the ``(n, n)`` matrix ``Q`` of the KL problem, otherwise
    the ``(n, m)`` cross-covariance. The matrix is dense, ``8 n m`` bytes: for large
    meshes prefer the matrix-free solver, which never forms it (a warning is emitted,
    without stopping, when it is predicted not to fit in memory).
    """
    from .resources import check_memory as _check

    pts = getattr(points, "points", points)
    oth = None if other is None else getattr(other, "points", other)
    n = np.shape(pts)[0]
    m = n if oth is None else np.shape(oth)[0]
    if check_memory:
        _check(8 * n * m, f"a dense {n} x {m} covariance matrix")
    op = CovarianceOperator(covariance, pts, backend, precision)
    if oth is None:
        return op.dense()
    return np.ascontiguousarray(op.cross(oth).T)
