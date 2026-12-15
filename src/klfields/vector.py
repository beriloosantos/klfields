r"""Vector-valued (multivariate) random fields.

Separable (intrinsic coregionalization) model:

    C_ab(x, y) = B_ab * rho(x, y),     a, b = 1..p

with B a p x p SPD matrix of component (co)variances and rho a unit-variance
scalar correlation. Its KL eigenpairs are products of the eigenpairs of B and
of the scalar problem, so the vector KL costs one scalar KL plus a p x p eigh.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .solver import KLExpansion

__all__ = ["VectorKLExpansion", "vector_kl"]


@dataclass
class VectorKLExpansion:
    scalar: KLExpansion  # KL of rho (unit variance)
    B: np.ndarray  # (p, p) component covariance
    eigenvalues: np.ndarray  # (K,) descending: mu_a * lambda_k
    pairs: np.ndarray  # (K, 2): (component-eigen index a, scalar mode k)
    mu: np.ndarray  # eigenvalues of B
    V: np.ndarray  # eigenvectors of B (columns)

    @property
    def n_components(self) -> int:
        return self.B.shape[0]

    @property
    def n_modes(self) -> int:
        return self.eigenvalues.size

    def modes(self) -> np.ndarray:
        """Vector modes, shape (K, n_points, p): psi = v_a * phi_k(x)."""
        a, k = self.pairs[:, 0], self.pairs[:, 1]
        return self.scalar.modes.T[k][:, :, None] * self.V.T[a][:, None, :]

    def sample(self, n_samples: int = 1, *, xi=None, method: str = "mc", mean=0.0, rng=None,
               return_xi: bool = False):
        """Realisations of shape (n_samples, n_points, p).

        ``xi``, ``method`` and ``return_xi`` as in :meth:`KLExpansion.sample`.
        """
        from .sampling import resolve_germs

        xi = resolve_germs(xi, n_samples, self.n_modes, method, rng)
        a, k = self.pairs[:, 0], self.pairs[:, 1]
        phi = self.scalar.modes[:, k]  # (n, K)
        coef = xi * np.sqrt(self.eigenvalues)  # (s, K)
        # sum_K coef[s,K] phi[n,K] V[:, a_K]
        fields = mean + np.einsum("sK,nK,pK->snp", coef, phi, self.V[:, a])
        return (fields, xi) if return_xi else fields


def vector_kl(scalar: KLExpansion, B: np.ndarray, n_modes: int | None = None) -> VectorKLExpansion:
    """Combine a unit-variance scalar KL with a component covariance matrix B.

    ``scalar`` should come from a covariance with ``sigma=1``; component
    variances and cross-correlations live in ``B``.
    """
    B = np.atleast_2d(np.asarray(B, dtype=float))
    if not np.allclose(B, B.T):
        raise ValueError("B must be symmetric")
    mu, V = np.linalg.eigh(B)
    if mu.min() < -1e-12 * max(1.0, mu.max()):
        raise ValueError("B must be positive semi-definite")
    mu = np.maximum(mu, 0.0)
    prod = np.outer(mu, scalar.eigenvalues)  # (p, k)
    order = np.argsort(prod.ravel())[::-1]
    n_modes = n_modes or scalar.n_modes
    order = order[:n_modes]
    a, k = np.unravel_index(order, prod.shape)
    return VectorKLExpansion(scalar, B, prod.ravel()[order], np.column_stack([a, k]), mu, V)
