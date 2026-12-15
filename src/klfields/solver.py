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

from dataclasses import dataclass, field

import numpy as np
import scipy.linalg as sla
import scipy.sparse.linalg as spla
from scipy import sparse

from .backends import CovarianceOperator
from .covariance import Covariance, SquaredExponential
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

    @property
    def n_modes(self) -> int:
        return self.eigenvalues.size

    def variance_fraction(self) -> np.ndarray:
        """Cumulative fraction of the total variance captured by the first k modes.

        Uses the operator trace, so it needs no full eigen-decomposition (the
        legacy ``plot_energy_eigenvalues`` solved the full problem for this).
        """
        return np.cumsum(self.eigenvalues) / self.total_variance

    def truncate(self, n_modes: int | None = None, energy: float | None = None) -> "KLExpansion":
        if energy is not None:
            n_modes = int(np.searchsorted(self.variance_fraction(), energy) + 1)
        n_modes = min(n_modes or self.n_modes, self.n_modes)
        return KLExpansion(
            self.eigenvalues[:n_modes].copy(), self.modes[:, :n_modes].copy(), self.points,
            self.mass, self.covariance, self.total_variance, dict(self.info),
        )

    def sample(self, n_samples: int = 1, *, xi: np.ndarray | None = None, method: str = "mc", mean=0.0,
               rng=None, return_xi: bool = False):
        """Realisations at the nodes, shape ``(n_samples, n_points)``.

        The germs are drawn with ``method`` ("mc", "lhs", "sobol" or "halton", see
        :func:`klfields.sampling.draw_germs`), or given as ``xi`` (n_samples, n_modes),
        e.g. quadrature points for polynomial chaos. With ``return_xi=True`` the result
        is ``(fields, xi)``: row ``i`` of ``xi`` generated realisation ``i``.
        """
        from .sampling import resolve_germs

        xi = resolve_germs(xi, n_samples, self.n_modes, method, rng)
        fields = mean + (xi * np.sqrt(np.maximum(self.eigenvalues, 0.0))) @ self.modes.T
        return (fields, xi) if return_xi else fields

    def evaluate_modes(self, points: np.ndarray, backend: str | None = None) -> np.ndarray:
        """Nystrom interpolation of the modes at arbitrary points: (m, k).

        phi_k(x) = 1/lambda_k * sum_j C(x, x_j) (M phi_k)_j
        """
        op = CovarianceOperator(self.covariance, self.points, backend)
        Mphi = self.mass[:, None] * self.modes if np.ndim(self.mass) == 1 else self.mass @ self.modes
        return (op.cross(points) @ Mphi) / self.eigenvalues

    def save(self, path: str) -> None:
        M = self.mass
        payload = dict(eigenvalues=self.eigenvalues, modes=self.modes, points=self.points,
                       total_variance=self.total_variance)
        if sparse.issparse(M):
            M = M.tocsr()
            payload.update(M_data=M.data, M_indices=M.indices, M_indptr=M.indptr)
        else:
            payload.update(M_lumped=M)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str, covariance: Covariance) -> "KLExpansion":
        z = np.load(path)
        n = z["points"].shape[0]
        if "M_lumped" in z:
            M = z["M_lumped"]
        else:
            M = sparse.csr_matrix((z["M_data"], z["M_indices"], z["M_indptr"]), shape=(n, n))
        return cls(z["eigenvalues"], z["modes"], z["points"], M, covariance, float(z["total_variance"]))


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
    if isinstance(domain, Mesh):
        points = domain.points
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
    return KLExpansion(np.asarray(lam), phi, points, M, covariance, total, info)
