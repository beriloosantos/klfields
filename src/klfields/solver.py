r"""Galerkin (P1) Karhunen-Loeve solver.

Fredholm problem: find (lambda, phi) with  int_D C(x, y) phi(y) dy = lambda phi(x).

With P1 basis functions and C interpolated at the nodes (Q_ij = C(x_i, x_j)),
the Galerkin discretisation is the symmetric generalized eigenproblem

    M Q M c = lambda M c,        c^T M c = 1,

where M is the P1 mass matrix. This is the problem the legacy scripts solved
with ``T = M^T Q M`` (Rodriguez-Cantano et al. 2018). Differences here:

* M stays sparse; T is never formed as a dense product of two dense matrices.
* only the n_modes largest eigenpairs are computed (block Krylov, Lanczos, or
  LAPACK ``subset_by_index``) instead of the full spectrum;
* with ``matrix_free=True`` Q is never stored either: memory O(n * n_modes);
* with ``mass="lumped"`` (M -> diag(w)) the problem becomes the standard
  symmetric problem  W^1/2 Q W^1/2 y = lambda y,  c = W^-1/2 y.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
import scipy.sparse.linalg as spla
from scipy import sparse

from .backends import CovarianceOperator
from .covariance import Callable, Covariance, SquaredExponential
from .eigensolvers import block_krylov
from .mesh import Mesh, lumped_mass, mass_matrix

__all__ = ["KLExpansion", "solve"]

_DENSE_LIMIT = 1000  # nodes; up to this the default is dense LAPACK (faster than block Krylov there)
_DENSE_RATIO = 20  # above _DENSE_LIMIT, still dense when n_modes > n / _DENSE_RATIO and Q fits in memory


@dataclass
class KLExpansion:
    """Truncated KL expansion  f(x, xi) = mean(x) + sum_k sqrt(lambda_k) phi_k(x) xi_k."""

    eigenvalues: np.ndarray  # (k,) descending
    modes: np.ndarray  # (n, k), M-orthonormal nodal values
    points: np.ndarray  # (n, dim)
    mass: sparse.spmatrix | np.ndarray  # sparse M, or 1D lumped weights
    covariance: Covariance
    total_variance: float = np.nan  # trace of the discrete covariance operator
    info: dict = field(default_factory=dict)
    cells: np.ndarray | None = None  # (n_cells, dim + 1) connectivity, when solved on a Mesh
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def n_modes(self) -> int:
        return self.eigenvalues.size

    def variance_fraction(self) -> np.ndarray:
        """Cumulative fraction of the total variance captured by the first k modes.

        Uses the operator trace, so it needs no full eigen-decomposition.
        """
        return np.cumsum(self.eigenvalues) / self.total_variance

    def truncate(self, n_modes: int | None = None, energy: float | None = None) -> "KLExpansion":
        if energy is not None:
            n_modes = int(np.searchsorted(self.variance_fraction(), energy) + 1)
        n_modes = min(n_modes or self.n_modes, self.n_modes)
        return KLExpansion(
            self.eigenvalues[:n_modes].copy(), self.modes[:, :n_modes].copy(), self.points,
            self.mass, self.covariance, self.total_variance, dict(self.info), self.cells,
        )

    # -- where the field is evaluated ------------------------------------------------------
    def modes_at(self, at="nodes") -> np.ndarray:
        """Mode values ``(m, n_modes)`` at the nodes, the cells or given points.

        * ``"nodes"``: the nodal values of the P1 modes (exact, no cost).
        * ``"cells"``: the mean of each P1 mode over each cell, i.e. the mean of its
          vertex values (exact for P1, cheap; needs ``cells``, set when solved on a Mesh).
        * an array of points ``(m, dim)``: Nystrom evaluation (:meth:`evaluate_modes`),
          which costs ``m * n`` covariance evaluations; the result is cached for the
          last point set, so repeated sampling at the same points pays it once.
        """
        if isinstance(at, str):
            if at == "nodes":
                return self.modes
            if at == "cells":
                if self.cells is None:
                    raise ValueError("at='cells' needs the mesh cells: solve on a Mesh, or set kl.cells")
                return self.modes[self.cells].mean(axis=1)
            raise ValueError(f"at must be 'nodes', 'cells' or an array of points, got {at!r}")
        pts = np.ascontiguousarray(at, dtype=float)
        key = (pts.shape, hash(pts.tobytes()))
        if self._cache.get("key") != key:
            self._cache.clear()
            self._cache.update(key=key, modes=self.evaluate_modes(pts))
        return self._cache["modes"]

    def pointwise_variance(self, at="nodes") -> np.ndarray:
        """Variance of the truncated field, ``sum_k lambda_k phi_k(x)^2``, at ``at``.

        It is below the variance of the covariance model, ``C(x, x)``, by the
        truncation error (the usual KL convention); ``sample(..., rescale=True)``
        restores ``C(x, x)`` exactly.
        """
        return np.square(self.modes_at(at)) @ np.maximum(self.eigenvalues, 0.0)

    def target_variance(self, at="nodes") -> np.ndarray:
        """``C(x, x)`` of the covariance model at ``at`` (the untruncated variance)."""
        n = self.modes_at(at).shape[0]
        if isinstance(self.covariance, Callable):
            pts = self._points_at(at)
            return np.array([float(self.covariance(p[None], p[None])[0, 0]) for p in pts])
        return np.full(n, self.covariance.variance)

    def _points_at(self, at):
        if isinstance(at, str):
            if at == "nodes":
                return self.points
            return self.points[self.cells].mean(axis=1)  # cell centroids
        return np.asarray(at, dtype=float)

    def sample(self, n_samples: int = 1, *, xi: np.ndarray | None = None, method: str = "mc", mean=0.0,
               rng=None, return_xi: bool = False, at="nodes", rescale: bool = False, check_memory: bool = True):
        """Realisations ``(n_samples, m)`` at the nodes, the cells or given points.

        The germs are drawn with ``method`` ("mc", "lhs", "sobol" or "halton", see
        :func:`klfields.sampling.draw_germs`), or given as ``xi`` (n_samples, n_modes),
        e.g. quadrature points for polynomial chaos. With ``return_xi=True`` the result
        is ``(fields, xi)``: row ``i`` of ``xi`` generated realisation ``i``.

        ``at`` selects where the field is evaluated (see :meth:`modes_at`); ``mean`` must
        then be given at the same locations. ``rescale=True`` multiplies the fluctuation
        by ``sqrt(C(x, x) / pointwise_variance(x))`` so that each value has exactly the
        model variance; the correlation between points is then no longer the optimal
        truncated one. ``check_memory`` warns (does not stop) when the output is
        predicted to exceed the available memory.
        """
        from .resources import check_memory as _check, estimate_memory
        from .sampling import resolve_germs

        phi = self.modes_at(at)
        ns = n_samples if xi is None else np.atleast_2d(xi).shape[0]
        if check_memory:
            _check(estimate_memory(ns, phi.shape[0], self.n_modes)["required"], f"sampling {ns} fields")
        xi = resolve_germs(xi, n_samples, self.n_modes, method, rng)
        fluct = (xi * np.sqrt(np.maximum(self.eigenvalues, 0.0))) @ phi.T
        if rescale:
            fluct *= np.sqrt(self.target_variance(at) / np.maximum(self.pointwise_variance(at), 1e-300))
        fields = mean + fluct
        return (fields, xi) if return_xi else fields

    def evaluate_modes(self, points: np.ndarray, backend: str | None = None, block_mb: float = 256.0) -> np.ndarray:
        """Nystrom interpolation of the modes at arbitrary points: (m, k).

        phi_k(x) = 1/lambda_k * sum_j C(x, x_j) (M phi_k)_j

        At the nodes it reproduces the nodal values; between nodes it gives the smooth
        Nystrom extension (not the piecewise-linear P1 interpolant). The points are
        processed in blocks of at most ``block_mb`` MB of covariance values.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=float))
        op = CovarianceOperator(self.covariance, self.points, backend)
        Mphi = self.mass[:, None] * self.modes if np.ndim(self.mass) == 1 else self.mass @ self.modes
        step = max(1, int(block_mb * 2**20 / (8 * self.points.shape[0])))
        out = np.empty((pts.shape[0], self.n_modes))
        for a in range(0, pts.shape[0], step):
            out[a:a + step] = op.cross(pts[a:a + step]) @ Mphi
        return out / self.eigenvalues

    # -- files ----------------------------------------------------------------------------
    def _payload(self, prefix: str = "", cells: bool = True) -> dict:
        from .covariance import to_dict

        M = self.mass
        payload = dict(eigenvalues=self.eigenvalues, modes=self.modes, points=self.points,
                       total_variance=self.total_variance, covariance=np.array(json.dumps(to_dict(self.covariance))))
        if cells and self.cells is not None:
            payload["cells"] = self.cells
        if sparse.issparse(M):
            M = M.tocsr()
            payload.update(M_data=M.data, M_indices=M.indices, M_indptr=M.indptr)
        else:
            payload.update(M_lumped=M)
        return {prefix + k: v for k, v in payload.items()}

    @classmethod
    def _from_payload(cls, z, covariance: Covariance | None = None, prefix: str = "") -> "KLExpansion":
        from .covariance import from_dict, to_dict

        g = lambda k: z[prefix + k]  # noqa: E731
        n = g("points").shape[0]
        if prefix + "M_lumped" in z:
            M = g("M_lumped")
        else:
            M = sparse.csr_matrix((g("M_data"), g("M_indices"), g("M_indptr")), shape=(n, n))
        stored = json.loads(str(g("covariance"))) if prefix + "covariance" in z else None
        if covariance is None:
            if stored is None:
                raise ValueError("this file has no covariance (saved before klfields 0.2): pass covariance=...")
            covariance = from_dict(stored)
        elif stored is not None and to_dict(covariance) != stored:
            warnings.warn(f"the covariance passed to load ({to_dict(covariance)}) differs from the one stored "
                          f"with the expansion ({stored}); the expansion was computed with the stored one",
                          UserWarning, stacklevel=3)
        cells = g("cells") if prefix + "cells" in z else None
        return cls(g("eigenvalues"), g("modes"), g("points"), M, covariance, float(g("total_variance")),
                   cells=cells)

    def save(self, path: str, cells: bool = True) -> None:
        """Save eigenpairs, points, mass matrix, cells and covariance model (``.npz``).

        The file grows linearly with the mesh; the covariance matrix is never stored
        (it is recomputed from the points and the covariance model when needed).
        ``cells=False`` leaves out the connectivity, which for tetrahedral meshes takes
        about as much space as 20 modes; ``sample(at="cells")`` then needs ``kl.cells``
        to be set again after loading.
        """
        np.savez_compressed(path, **self._payload(cells=cells))

    @classmethod
    def load(cls, path: str, covariance: Covariance | None = None) -> "KLExpansion":
        """Read :meth:`save` files. The stored covariance is used unless ``covariance`` is
        given (needed for user kernels with Python functions, which cannot be stored);
        a warning is emitted when a given covariance differs from the stored one."""
        with np.load(path) as z:
            return cls._from_payload(z, covariance)


def _operator_trace(op: CovarianceOperator, M) -> float:
    """trace(Q M) using only the nonzeros of M (exact discrete total variance)."""
    if np.ndim(M) == 1:
        return float(op.cov.variance * M.sum())
    C = M.tocoo()
    xs = op.cov.scale_points(op.points)
    # C(x_i, x_j) only on the sparsity pattern of M (built-in stationary kernels)
    d = xs[C.row] - xs[C.col]
    vals = op.cov.variance * op.cov.correlation(np.sqrt(np.sum(d * d, axis=1)))
    return float(np.dot(vals, C.data))


def _fix_signs(modes: np.ndarray) -> np.ndarray:
    """Deterministic sign: largest-magnitude entry of each mode is positive."""
    idx = np.argmax(np.abs(modes), axis=0)
    s = np.sign(modes[idx, np.arange(modes.shape[1])])
    s[s == 0] = 1.0
    return modes * s


def solve(
    domain: Mesh | np.ndarray,
    covariance: Covariance | None = None,
    n_modes: int = 10,
    *,
    mass: str | sparse.spmatrix | np.ndarray = "consistent",
    method: str = "auto",
    matrix_free: bool | None = None,
    backend: str | None = None,
    precision: str = "double",
    tol: float = 1e-10,
    memory_limit_gb: float = 2.0,
) -> KLExpansion:
    """Compute the ``n_modes`` dominant KL eigenpairs.

    Parameters
    ----------
    domain
        A :class:`~klfields.mesh.Mesh`, or nodal coordinates ``(n, dim)`` when
        ``mass`` is given explicitly (e.g. a mass matrix assembled in FEniCS).
    mass
        ``"consistent"`` (P1), ``"lumped"``, a sparse matrix, or 1D weights.
    method
        ``"eigh"`` (dense LAPACK), ``"block"`` (block Krylov, see
        :mod:`klfields.eigensolvers`), ``"lanczos"`` (ARPACK), or ``"auto"``
        (``"eigh"`` up to 1000 nodes, or when ``n_modes > n / 20`` and the dense
        matrices fit in ``memory_limit_gb``; ``"block"`` otherwise).
    matrix_free
        Iterative methods only: never store Q. Default: True when a dense Q
        would exceed ``memory_limit_gb``.
    covariance
        Defaults to ``SquaredExponential(sigma=1, length_scale=1)``.
    backend
        ``"numpy"``, ``"cpp"`` (default), ``"cuda"`` (CuPy, opt-in).
    precision
        GPU only: ``"double"`` or ``"mixed"`` (FP32 kernel values and tile sums,
        FP64 sums across tiles; covariance products accurate to ~1e-7, so the
        iterative tolerance is raised to at least 1e-6).
    tol
        Relative residual ``||K phi - lambda phi||_M / lambda_1`` of the
        iterative solvers.
    """
    if covariance is None:
        covariance = SquaredExponential()
    cells = None
    if isinstance(domain, Mesh):
        points = domain.points
        cells = np.asarray(domain.cells)
        if isinstance(mass, str):
            M = mass_matrix(domain)
            M = lumped_mass(M) if mass == "lumped" else M
        else:
            M = mass
    else:
        points = np.ascontiguousarray(domain, dtype=float)
        if isinstance(mass, str):
            raise ValueError("pass a mass matrix or weights when domain is a point array")
        M = mass
    if sparse.issparse(M):
        M = sparse.csr_matrix(M)
    else:
        M = np.asarray(M, dtype=float)
        if M.ndim == 2:
            M = sparse.csr_matrix(M)
    lumped = np.ndim(M) == 1

    n = points.shape[0]
    if not 0 < n_modes < n:
        raise ValueError(f"need 0 < n_modes < n_points ({n})")
    op = CovarianceOperator(covariance, points, backend, precision)
    if precision == "mixed":
        tol = max(tol, 1e-6)  # below the round-off floor of FP32 kernel values

    dense_bytes = 8.0 * n * n
    if method == "auto":
        many = n_modes * _DENSE_RATIO > n and 3 * dense_bytes <= memory_limit_gb * 1e9  # eigh holds ~3 n x n arrays
        method = "eigh" if n <= _DENSE_LIMIT or many else "block"
    if matrix_free is None:
        matrix_free = method in ("lanczos", "block") and dense_bytes > memory_limit_gb * 1e9

    info = dict(method=method, matrix_free=bool(matrix_free), backend=op.backend, precision=precision,
                mass="lumped" if lumped else "consistent", n_points=n)

    if method == "eigh":
        # Q is built on the selected backend (GPU included); LAPACK does the eigensolve
        Q = op.dense()
        lo = n - n_modes
        if lumped:
            sw = np.sqrt(M)
            Q *= sw[:, None]
            Q *= sw[None, :]
            lam, Y = sla.eigh(Q, subset_by_index=[lo, n - 1], overwrite_a=True, driver="evr")
            phi = Y / sw[:, None]
        else:
            MQ = np.asarray(M @ Q)
            del Q
            A = np.asarray(M @ MQ.T)  # M Q M (symmetric)
            del MQ
            A = 0.5 * (A + A.T)
            lam, phi = sla.eigh(A, M.toarray(), subset_by_index=[lo, n - 1], overwrite_a=True)
        lam, phi = lam[::-1], phi[:, ::-1]
    elif method == "block":
        qmat = op.matmat if matrix_free else op.dense().__matmul__
        # basis of 2 * max_blocks * b doubles per node: cap it by memory_limit_gb
        b = n_modes + max(4, n_modes // 2)
        max_blocks = int(np.clip(memory_limit_gb * 1e9 / (16.0 * b * n), 4, 10))
        lam, phi, binfo = block_krylov(qmat, M, n_modes, tol=tol, block=b, max_blocks=max_blocks)
        info.update(binfo)
    elif method == "lanczos":
        if matrix_free:
            qmat = op.matmat
        else:
            Qd = op.dense()
            qmat = Qd.__matmul__
        ncv = min(n, max(2 * n_modes + 1, 20))
        if lumped:
            sw = np.sqrt(M)
            A = spla.LinearOperator((n, n), matvec=lambda x: sw * qmat(sw * x),
                                    matmat=lambda X: sw[:, None] * qmat(sw[:, None] * X), dtype=float)
            lam, Y = spla.eigsh(A, k=n_modes, which="LA", tol=tol, ncv=ncv)
            phi = Y / sw[:, None]
        else:
            A = spla.LinearOperator((n, n), matvec=lambda x: M @ qmat(M @ x), dtype=float)
            lu = spla.splu(M.tocsc())
            Minv = spla.LinearOperator((n, n), matvec=lu.solve, dtype=float)
            lam, phi = spla.eigsh(A, k=n_modes, M=M, Minv=Minv, which="LA", tol=tol, ncv=ncv)
        order = np.argsort(lam)[::-1]
        lam, phi = lam[order], phi[:, order]
    else:
        raise ValueError(f"unknown method {method!r}")

    phi = _fix_signs(np.ascontiguousarray(phi))
    total = _operator_trace(op, M) if covariance.kind >= 0 else np.nan
    return KLExpansion(np.asarray(lam), phi, points, M, covariance, total, info, cells)
