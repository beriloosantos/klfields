"""Storing the covariance matrix Q versus storing the expansion and recomputing Q.

For unit cubes of growing size (squared exponential, l = 0.5, 20 modes) this measures:

  Q route    assemble Q (C++), write it as an uncompressed .npy, read it back from disk
  KL route   write the expansion with KLExpansion.save (modes, points, mass matrix,
             cells, covariance model), read it back, and recompute Q from the stored
             points and covariance model (kf.covariance_matrix, C++); also one
             matrix-free product Q X with 20 columns, which is what the solver and any
             Q-based post-processing use without forming Q

Reads are cold: every file is flushed and evicted from the page cache
(posix_fadvise DONTNEED) before it is read, so the times are those of the disk.
Results go to <out>/results.json; sizes beyond the memory of the machine are
extrapolated from the measured disk bandwidth and assembly rate.

  python benchmarks/bench_storage.py --sizes 10,14,19,23 --out outputs/storage
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

import klfields as kf
from klfields import mesh


def _evict(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def _write_npy(path, a):
    with open(path, "wb") as fh:
        np.save(fh, a)
        fh.flush()
        os.fsync(fh.fileno())


def run(N, workdir, n_modes=20):
    m = mesh.box(1.0, 1.0, 1.0, N, N, N)
    cov = kf.SquaredExponential(sigma=1.0, length_scale=0.5)
    row = dict(N=N, nodes=m.n_points, cells=len(m.cells), n_modes=n_modes)

    t = time.perf_counter()
    kl = kf.solve(m, cov, n_modes, method="block", matrix_free=True, backend="cpp")
    row["t_solve"] = time.perf_counter() - t

    # KL route: write, cold read, recompute Q, one matrix-free product
    p_kl = os.path.join(workdir, f"kl_{N}.npz")
    t = time.perf_counter()
    kl.save(p_kl)
    row["t_write_kl"] = time.perf_counter() - t
    _evict(p_kl)
    row["size_kl"] = os.path.getsize(p_kl)
    t = time.perf_counter()
    back = kf.KLExpansion.load(p_kl)
    row["t_read_kl"] = time.perf_counter() - t
    t = time.perf_counter()
    Q = kf.covariance_matrix(back.points, back.covariance, backend="cpp")
    row["t_assemble_q"] = time.perf_counter() - t
    X = np.random.default_rng(0).standard_normal((m.n_points, n_modes))
    from klfields.backends import CovarianceOperator

    op = CovarianceOperator(back.covariance, back.points, "cpp")
    t = time.perf_counter()
    op.matmat(X)
    row["t_matmat"] = time.perf_counter() - t

    # Q route: write uncompressed, cold read
    p_q = os.path.join(workdir, f"Q_{N}.npy")
    t = time.perf_counter()
    _write_npy(p_q, Q)
    row["t_write_q"] = time.perf_counter() - t
    row["size_q"] = os.path.getsize(p_q)
    del Q
    _evict(p_q)
    t = time.perf_counter()
    Q2 = np.load(p_q)
    row["t_read_q"] = time.perf_counter() - t
    del Q2
    os.remove(p_q)
    os.remove(p_kl)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="10,14,19,23", help="cube subdivisions N (nodes = (N+1)^3)")
    ap.add_argument("--out", default="outputs/storage")
    ap.add_argument("--workdir", default=None, help="folder on the disk to test (default: --out)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    work = args.workdir or args.out
    os.makedirs(work, exist_ok=True)
    rows = []
    for N in map(int, args.sizes.split(",")):
        n = (N + 1) ** 3
        need = 2 * 8 * n * n
        avail = kf.resources.available_memory() or float("inf")
        if need > 0.8 * avail:
            print(f"skip N={N} ({n} nodes): Q needs {need / 1e9:.1f} GB, {avail / 1e9:.1f} GB available")
            continue
        r = run(N, work)
        rows.append(r)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    big = rows[-1]
    rates = dict(read_bandwidth=big["size_q"] / big["t_read_q"],  # bytes/s from disk
                 assembly_rate=big["nodes"] ** 2 / big["t_assemble_q"],  # entries/s (C++)
                 matmat_rate=big["nodes"] ** 2 / big["t_matmat"],  # kernel evaluations/s, 20 columns
                 kl_bytes_per_node=big["size_kl"] / big["nodes"])
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(dict(threads=kf.backends._cpu.max_threads() if kf.HAS_CPP else 1, rows=rows, rates=rates), fh,
                  indent=1)
    print(json.dumps(rates))


if __name__ == "__main__":
    main()
