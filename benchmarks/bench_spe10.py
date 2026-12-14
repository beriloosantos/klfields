"""SPE10 log-permeability KL: legacy algorithm vs klfields (error and speedup).

Setup follows legacy/porous_media_pce/calc_kl_perm.py: domain 3.67 x 1.0,
SPE10 layer (60 x 220 cells), legacy defaults n_kl=8, l_kl=0.5, sigma_kl=0.5,
legacy kernel sigma^2 exp(-|x-y| / (2 l^2)), and germ xi ~ N(0, std(log10 K)).

Compared quantities: eigenvalues and eigenfunctions only.

Both codes get the *same* nodes and P1 mass matrix (the legacy runs used a
dolfin Q1 quadrilateral mesh; dolfin is not needed here), so differences come
from the algorithm only:

  legacy   : verbatim legacy/solution_parallel/compute_KL.py: Python-loop covariance,
             dense T = M^T Q M, scipy eigs (Arnoldi, non-symmetric)
  legacy+C : the same dense T + eigs, but the covariance built by klfields's C++
             kernel (separates language speedup from algorithmic speedup)
  klfields  : kf.solve, block Krylov on M Q M with sparse M (dense Q, matrix-free,
             or GPU mixed precision)

Mesh resolutions are coarsenings of the SPE10 grid. The legacy code runs only
up to --legacy-max nodes (memory 4 n^2 doubles, O(n^2) Python loop).

Usage: python benchmarks/bench_spe10.py [--legacy-max 3500] [--gpu]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from math import exp

import numpy as np
import scipy.sparse.linalg as spla
from scipy import sparse
from scipy.spatial import distance

import klfields as kf
from klfields import mesh as km

D2M2 = 9.869233e-13
LX, LY = 3.67, 1.0
N_KL, L_KL, SIGMA_KL = 8, 0.5, 0.5
RESOLUTIONS = [(55, 15), (73, 20), (110, 30), (147, 40), (220, 60)]


# --- legacy code, verbatim from legacy/solution_parallel/compute_KL.py (plotting/IO removed) ---
def legacy_covariance(p, sigma_kl, l_kl):
    npts = np.shape(p)[1]
    num_elements = int((npts * (npts + 1)) / 2 - npts)
    Qvec = np.zeros(num_elements)
    Q = np.zeros((npts, npts))
    sigmakl2 = sigma_kl**2
    lkl2 = l_kl**2
    Q_diag = sigmakl2
    coordp1 = np.zeros(num_elements)
    coordp2 = np.zeros(num_elements)
    countcoord = 0
    for p1 in range(1, npts):
        for p2 in range(p1):
            coordp1[countcoord] = p1
            coordp2[countcoord] = p2
            countcoord += 1
    for i in range(num_elements):
        p_i = [p[0, int(coordp1[i])], p[1, int(coordp1[i])]]
        p_j = [p[0, int(coordp2[i])], p[1, int(coordp2[i])]]
        Qvec[i] = sigmakl2 * exp(-distance.euclidean(p_i, p_j) / (2 * lkl2))
    for i in range(npts):
        Q[i, i] = Q_diag
    countcoord = 0
    for i in range(1, npts):
        for j in range(i):
            Q[i, j] = Qvec[countcoord]
            Q[j, i] = Q[i, j]
            countcoord += 1
    return sparse.csr_matrix(Q)


def legacy_eigen(Q, M_csr, n_kl):
    Q = Q.toarray() if not isinstance(Q, np.ndarray) else Q
    M = M_csr.toarray() if not isinstance(M_csr, np.ndarray) else M_csr
    auxm = np.dot(Q, M)
    Tmat = np.dot(np.transpose(M), auxm)
    lamb, phi = spla.eigs(Tmat, M=M, k=n_kl, which="LR")
    lamb, phi = lamb.real, phi.real
    order = np.argsort(lamb)[::-1]  # pairs kept together (no legacy flip bug)
    return lamb[order], phi[:, order]
# -----------------------------------------------------------------------------


def spe10_log_mean(nx, ny, path="data/spe10/perm_spe10_1.prm"):
    """log10 K [m^2] on an (ny, nx) grid by block averaging the 60 x 220 layer, then to nodes."""
    d = np.log10(D2M2 * np.loadtxt(path)).reshape(60, 220)
    yi = (np.arange(60) * ny) // 60
    xi = (np.arange(220) * nx) // 220
    cells = np.zeros((ny, nx))
    cnt = np.zeros((ny, nx))
    np.add.at(cells, (yi[:, None], xi[None, :]), d)
    np.add.at(cnt, (yi[:, None], xi[None, :]), 1)
    cells /= cnt
    # node value = mean of adjacent cells (rectangle() orders nodes with x slowest)
    pad = np.pad(cells, 1, mode="edge")
    nodes = 0.25 * (pad[:-1, :-1] + pad[1:, :-1] + pad[:-1, 1:] + pad[1:, 1:])  # (ny+1, nx+1)
    return nodes.T.ravel(), float(d.std())


def mode_error(phi_a, phi_b, M):
    """max_k (1 - |<a_k, b_k>_M| / (|a_k|_M |b_k|_M)): 0 = identical up to sign."""
    out = []
    for k in range(phi_a.shape[1]):
        a, b = phi_a[:, k], phi_b[:, k]
        out.append(1 - abs(a @ (M @ b)) / np.sqrt((a @ (M @ a)) * (b @ (M @ b))))
    return float(max(out))


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-max", type=int, default=3500, help="max nodes for the legacy run")
    ap.add_argument("--max-nodes", type=int, default=14000)
    ap.add_argument("--gpu", action="store_true", help="also run the GPU (mixed precision) backend")
    ap.add_argument("--samples", type=int, default=20)
    ap.add_argument("--out", default="outputs/spe10")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    cov = kf.from_legacy(SIGMA_KL, L_KL)
    rows = []
    for nx, ny in RESOLUTIONS:
        m = km.rectangle(LX, LY, nx, ny)
        n = m.n_points
        if n > args.max_nodes:
            continue
        M = km.mass_matrix(m)
        mean, std_log = spe10_log_mean(nx, ny)
        xi = np.random.default_rng(0).normal(0.0, std_log, (args.samples, N_KL))
        r = dict(grid=f"{nx}x{ny}", nodes=n)

        # klfields variants
        variants = {"klfields": dict(method="block", matrix_free=False),
                    "klfields_mf": dict(method="block", matrix_free=True)}
        if args.gpu and "cuda" in kf.available():
            variants["klfields_gpu"] = dict(method="block", matrix_free=True, backend="cuda", precision="mixed")
        res = {}
        for name, kw in variants.items():
            kl, t = timed(lambda: kf.solve(m, cov, N_KL, **kw))
            res[name] = kl
            r[f"t_{name}"] = t

        # legacy
        if n <= args.legacy_max:
            p = m.points.T.copy()  # legacy layout (2, npts)
            Q, t_cov = timed(lambda: legacy_covariance(p, SIGMA_KL, L_KL))
            (lam_l, phi_l), t_eig = timed(lambda: legacy_eigen(Q, M, N_KL))
            del Q
            r.update(t_legacy=t_cov + t_eig, t_legacy_cov=t_cov, t_legacy_eig=t_eig)
            Qc, t_cov_c = timed(lambda: kf.backends.CovarianceOperator(cov, m.points, "cpp").dense())
            _, t_eig_c = timed(lambda: legacy_eigen(Qc, M, N_KL))
            del Qc
            r["t_legacy_cppcov"] = t_cov_c + t_eig_c
            for name, kl in res.items():
                r[f"eig_err_{name}"] = float(np.max(np.abs(kl.eigenvalues - lam_l) / lam_l))
                r[f"mode_err_{name}"] = mode_error(kl.modes, phi_l, M)
                r[f"speedup_{name}"] = r["t_legacy"] / r[f"t_{name}"]
        r["lambda"] = res["klfields"].eigenvalues.tolist()
        r["variance_captured"] = float(res["klfields"].variance_fraction()[-1])

        # permeability samples in the legacy .prm format at the finest grid
        if (nx, ny) == (220, 60):
            fields = res["klfields"].sample(xi=xi[:3], mean=mean)
            for i, f in enumerate(fields):
                g = f.reshape(nx + 1, ny + 1)
                cellv = 0.25 * (g[:-1, :-1] + g[1:, :-1] + g[:-1, 1:] + g[1:, 1:])  # (nx, ny)
                np.savetxt(os.path.join(args.out, f"permSPE_lkl_{L_KL}_{i}.prm"), (10**cellv.T.ravel()) / D2M2)
        rows.append(r)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) and not k.startswith(("eig_", "mode_")) else v)
                          for k, v in r.items() if k != "lambda"}), flush=True)

    # discretisation convergence: eigenvalues vs the finest klfields run
    ref = np.array(rows[-1]["lambda"])
    for r in rows:
        r["disc_err_vs_finest"] = float(np.max(np.abs(np.array(r["lambda"]) - ref) / ref))
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(rows, fh, indent=1)
    print(f"\nsaved {args.out}/results.json")


if __name__ == "__main__":
    main()
