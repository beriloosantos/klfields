"""Large-scale 3D scaling of klfields (server benchmark): eigenvalues/eigenfunctions, time, memory.

Cases
  cube  unit cube [0,1]^3, Kuhn-split box mesh, squared exponential kernel (sigma 1,
        l = 0.5). The kernel is separable, so the exact eigenpairs are products of
        three 1D Gauss-Legendre Nystrom eigenpairs: eigenvalue and eigenfunction
        errors are measured against this reference at every size.
  lv    truncated ellipsoidal left ventricle (applications.lv.lv_ellipsoid), squared
        exponential kernel with l = 10 mm (about the wall thickness), the cardiac use
        case. No analytic reference: backends are compared with each other.

Variants
  cpu_mf      C++/OpenMP, matrix-free, block Krylov (double)
  cpu_dense   C++/OpenMP, stored Q, block Krylov (only when Q fits in RAM)
  gpu_double  CuPy/NVRTC, matrix-free, block Krylov, FP64
  gpu_mixed   CuPy/NVRTC, matrix-free, block Krylov, FP32 kernel values + FP64 sums
  ot_spectra  OpenTURNS KarhunenLoeveP1Algorithm, Spectra solver (stores Q; for the
              strong-scaling comparison)

Each (case, size, variant) runs in a subprocess with a timeout; results are
appended to <out>/runs.jsonl as they finish (safe to interrupt and resume:
finished runs are skipped) and collected in <out>/results.json.

Strong scaling of the CPU backend: --threads 1,2,4,8,16,32,64 runs the variants of
--threads-variants (default cpu_mf) on the cube of --threads-size nodes, with
OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS and the OpenTURNS TBB pool
set per run.

Usage
  python benchmarks/bench_scaling.py --sizes 1e4,3e4,1e5 --variants cpu_mf,gpu_mixed   # quick
  python benchmarks/bench_scaling.py --preset server --gpu                             # full
  python benchmarks/bench_scaling.py --cases cube --variants cpu_mf --sizes 1e5 \
      --threads 1,2,4,8,16,32,64 --threads-variants ot_spectra                       # OpenTURNS threads
      (--threads-variants cpu_dense: klfields with stored Q; several variants: comma list)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N_MODES = {"cube": 20, "lv": 20}
ELL = {"cube": 0.5, "lv": 0.010}
PRESETS = {
    "laptop": dict(sizes=[1e4, 3e4], variants=["cpu_mf", "cpu_dense", "gpu_mixed"]),
    "server": dict(sizes=[1e4, 3e4, 1e5, 3e5, 1e6],
                   variants=["cpu_mf", "cpu_dense", "gpu_double", "gpu_mixed"]),
}


# ---------------------------------------------------------------- meshes
def make_mesh(case, n_target):
    import klfields.mesh as km
    from klfields.applications.lv import lv_ellipsoid

    if case == "cube":
        N = max(2, round(n_target ** (1 / 3)) - 1)
        return km.box(1.0, 1.0, 1.0, N, N, N)
    # LV: keep the element aspect ratio of the default mesh (n_circ = 2 n_long)
    nt = max(2, round((n_target / 2) ** (1 / 3) / 4))
    nl = max(8, round(np.sqrt(n_target / (2 * (nt + 1)))))
    return lv_ellipsoid(n_long=nl, n_circ=2 * nl, n_trans=nt)


# ---------------------------------------------------------------- reference (cube)
def nystrom_1d(a, ell, nq=300):
    t, w = np.polynomial.legendre.leggauss(nq)
    x, w = 0.5 * a * (t + 1), 0.5 * a * w
    K = np.exp(-((x[:, None] - x[None, :]) ** 2) / (2 * ell**2))
    sw = np.sqrt(w)
    lam, V = np.linalg.eigh(sw[:, None] * K * sw[None, :])
    lam, V = lam[::-1], V[:, ::-1]
    U = V / sw[:, None]

    def evaluate(xe, k):
        Ke = np.exp(-((xe[:, None] - x[None, :]) ** 2) / (2 * ell**2))
        return (Ke * w) @ U[:, k] / lam[k]

    return lam, evaluate


def cube_reference(points, n_modes, ell, n1d=10):
    lam1, ev = nystrom_1d(1.0, ell)
    lam1 = lam1[:n1d]
    prod = lam1[:, None, None] * lam1[None, :, None] * lam1[None, None, :]
    order = np.argsort(prod.ravel())[::-1]
    idx = np.array(np.unravel_index(order, prod.shape)).T
    lam = prod.ravel()[order]
    m = n_modes
    while m < lam.size - 1 and lam[m] >= lam[n_modes - 1] * (1 - 1e-3):  # complete the last eigenspace
        m += 1
    cache = {}

    def f1(axis, k):
        if (axis, k) not in cache:
            cache[(axis, k)] = ev(points[:, axis], k)
        return cache[(axis, k)]

    modes = np.column_stack([f1(0, i) * f1(1, j) * f1(2, k) for i, j, k in idx[:m]])
    return lam[:m], modes


def eigen_errors(lam, phi, ref_lam, ref_modes, M, rel_cluster=1e-3):
    k = min(len(lam), len(ref_lam))
    eig = np.abs(lam[:k] - ref_lam[:k]) / ref_lam[:k]

    def mnorm(v):
        return v / np.sqrt(np.einsum("ik,ik->k", v, M @ v))

    phi, R = mnorm(phi[:, :k]), mnorm(ref_modes)
    fun = []
    for i in range(k):
        cl = np.nonzero(np.abs(ref_lam - ref_lam[i]) <= rel_cluster * ref_lam[i])[0]
        c = R[:, cl].T @ (M @ phi[:, i])
        fun.append(max(0.0, 1.0 - float(np.sqrt(np.sum(c**2)))))
    return eig.tolist(), fun


# ---------------------------------------------------------------- child
VARIANT_KW = {
    "cpu_mf": dict(method="block", matrix_free=True, backend="cpp"),
    "cpu_dense": dict(method="block", matrix_free=False, backend="cpp"),
    "gpu_double": dict(method="block", matrix_free=True, backend="cuda", precision="double"),
    "gpu_mixed": dict(method="block", matrix_free=True, backend="cuda", precision="mixed"),
}


def run_openturns(mesh, ell, n_modes):
    import openturns as ot

    threads = int(os.environ.get("OMP_NUM_THREADS", "0"))
    if threads and hasattr(ot, "TBB"):
        ot.TBB.SetThreadsNumber(threads)
    ot.ResourceMap.SetAsString("KarhunenLoeveP1Algorithm-EigenvaluesSolver", "SPECTRA")
    d = mesh.points.shape[1]
    t0 = time.perf_counter()
    otm = ot.Mesh(ot.Sample(mesh.points), [list(map(int, c)) for c in mesh.cells])
    cov = ot.SquaredExponential([ell] * d, [1.0])  # same kernel as kf.SquaredExponential
    algo = ot.KarhunenLoeveP1Algorithm(otm, cov, 0.0)
    algo.setNbModes(n_modes)
    algo.run()
    res = algo.getResult()
    lam = np.array(res.getEigenvalues())
    modes = np.column_stack([np.array(res.getModesAsProcessSample()[k]).ravel() for k in range(len(lam))])
    return lam, modes, time.perf_counter() - t0


def child(case, n_target, variant, out):
    import klfields as kf

    mesh = make_mesh(case, n_target)
    if variant == "ot_spectra":
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
        before = _status_mb("VmRSS")
        lam, modes, elapsed = run_openturns(mesh, ELL[case], N_MODES[case])
        peak = _status_mb("VmHWM") - before
        np.savez(out, lam=lam, modes=modes)
        print(json.dumps(dict(time=elapsed, peak_mb=peak, nodes=mesh.n_points, cells=len(mesh.cells))))
        return
    cov = kf.SquaredExponential(sigma=1.0, length_scale=ELL[case])
    kw = dict(VARIANT_KW[variant], memory_limit_gb=8.0)
    if variant.startswith("gpu"):
        import klfields.mesh as km

        kf.solve(km.box(1, 1, 1, 4, 4, 4), cov, 4, **kw)  # warm-up: CUDA context + NVRTC

    with open("/proc/self/clear_refs", "w") as fh:  # reset peak RSS (VmHWM)
        fh.write("5")
    before = _status_mb("VmRSS")
    t0 = time.perf_counter()
    kl = kf.solve(mesh, cov, N_MODES[case], **kw)
    elapsed = time.perf_counter() - t0
    peak = _status_mb("VmHWM") - before
    np.savez(out, lam=kl.eigenvalues, modes=kl.modes)
    print(json.dumps(dict(time=elapsed, peak_mb=peak, nodes=mesh.n_points, cells=len(mesh.cells),
                          products=kl.info.get("products"), columns=kl.info.get("columns"),
                          restarts=kl.info.get("restarts"))))


def _status_mb(field):
    with open("/proc/self/status") as fh:
        for line in fh:
            if line.startswith(field + ":"):
                return int(line.split()[1]) / 1024
    raise RuntimeError(field)


def _mem_available():
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                cap = float(os.environ.get("KLF_MEM_CAP_GB", "inf")) * 1e9  # shared servers
                return min(int(line.split()[1]) * 1024, cap)
    return float("inf")


# ---------------------------------------------------------------- driver
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default=None)
    ap.add_argument("--cases", default="cube,lv")
    ap.add_argument("--sizes", default=None, help="target node counts, e.g. 1e4,3e4,1e5")
    ap.add_argument("--variants", default=None, help=f"comma list of {list(VARIANT_KW)}")
    ap.add_argument("--gpu", action="store_true", help="include GPU variants of the preset")
    ap.add_argument("--threads", default=None, help="CPU strong scaling: comma list of thread counts")
    ap.add_argument("--threads-size", type=float, default=1e5)
    ap.add_argument("--threads-variants", default="cpu_mf", help="variants of the strong-scaling runs")
    ap.add_argument("--timeout", type=int, default=4 * 3600)
    ap.add_argument("--out", default="outputs/scaling")
    ap.add_argument("--child", nargs=4, metavar=("CASE", "N", "VARIANT", "OUT"))
    args = ap.parse_args()
    if args.child:
        case, n, variant, out = args.child
        return child(case, float(n), variant, out)

    sys.path.insert(0, os.path.join(HERE, "..", "src"))
    sys.path.insert(0, HERE)
    import klfields.mesh as km
    from bench_packages import machine_info

    preset = PRESETS[args.preset or "laptop"]
    sizes = [float(s) for s in args.sizes.split(",")] if args.sizes else preset["sizes"]
    variants = args.variants.split(",") if args.variants else preset["variants"]
    if not args.gpu and not args.variants:
        variants = [v for v in variants if not v.startswith("gpu")]
    os.makedirs(args.out, exist_ok=True)
    log = os.path.join(args.out, "runs.jsonl")
    done = set()
    if os.path.exists(log):
        with open(log) as fh:
            for line in fh:
                r = json.loads(line)
                done.add((r["case"], r["target"], r["variant"], r.get("threads")))
    machine = machine_info()
    print(json.dumps(machine), flush=True)

    jobs = [(c, n, v, None) for c in args.cases.split(",") for n in sizes for v in variants]
    if args.threads:
        jobs += [("cube", args.threads_size, v, int(t)) for v in args.threads_variants.split(",")
                 for t in args.threads.split(",")]

    refs = {}
    last = {}  # (case, variant, threads) -> (nodes, seconds) of the largest finished run, or "timeout"
    if os.path.exists(log):
        with open(log) as fh:
            for line in fh:
                r = json.loads(line)
                k = (r["case"], r["variant"], r.get("threads"))
                if "time" in r:
                    last[k] = (r["nodes"], r["time"])
                elif str(r.get("error", "")).startswith(("timeout", "skipped: predicted")):
                    last[k] = "timeout"
    for case, n, variant, threads in jobs:
        if (case, n, variant, threads) in done:
            continue
        mesh = make_mesh(case, n)
        row = dict(case=case, target=n, variant=variant, threads=threads, nodes=mesh.n_points)
        need = (1.3 * 8.0 * mesh.n_points**2 if variant in ("cpu_dense", "ot_spectra") else 0) + 2e9
        prev = last.get((case, variant, threads))
        # cost grows like n^2: skip a size the previous one predicts to exceed the timeout
        pred = prev[1] * (mesh.n_points / prev[0]) ** 2 if isinstance(prev, tuple) else 0.0
        if need > 0.8 * _mem_available():
            row["error"] = f"skipped: needs ~{need / 1e9:.0f} GB"
        elif prev == "timeout" or pred > args.timeout:
            row["error"] = f"skipped: predicted > {args.timeout}s" + (f" (~{pred:.0f}s)" if pred else "")
            last[(case, variant, threads)] = "timeout"
        else:
            npz = os.path.join(args.out, f"{case}-{int(n)}-{variant}-{threads}.npz")
            env = dict(os.environ)
            if threads:
                for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                    env[k] = str(threads)
            cmd = [sys.executable, __file__, "--child", case, str(n), variant, npz]
            try:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, env=env)
                if p.returncode != 0:
                    row["error"] = (p.stderr.strip().splitlines() or ["failed"])[-1]
                else:
                    row.update(json.loads(p.stdout.strip().splitlines()[-1]))
                    last[(case, variant, threads)] = (mesh.n_points, row["time"])
                    z = np.load(npz)
                    lam, modes = z["lam"], z["modes"]
                    row["eigenvalues"] = lam.tolist()
                    M = km.mass_matrix(mesh)
                    if case == "cube":
                        key = (case, mesh.n_points)
                        if key not in refs:
                            refs[key] = cube_reference(mesh.points, N_MODES[case], ELL[case])
                        e, f = eigen_errors(lam, modes, *refs[key], M)
                        row.update(eig_err=e, fun_err=f, eig_err_max=max(e), fun_err_max=max(f))
                    # cross-variant check against the first finished variant of the same mesh
                    base = os.path.join(args.out, f"{case}-{int(n)}-base.npz")
                    if not os.path.exists(base):
                        os.replace(npz, base)
                        row["cross_ref"] = variant
                    else:
                        zb = np.load(base)
                        row["vs_base_eig"] = float(np.max(np.abs(lam - zb["lam"]) / zb["lam"]))
                        os.remove(npz)
            except subprocess.TimeoutExpired:
                row["error"] = f"timeout > {args.timeout}s"
                last[(case, variant, threads)] = "timeout"
        with open(log, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(json.dumps({k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in row.items()
                          if k not in ("eigenvalues", "eig_err", "fun_err")}), flush=True)

    with open(log) as fh:
        rows = [json.loads(l) for l in fh]
    with open(os.path.join(args.out, "results.json"), "w") as fh:
        json.dump(dict(machine=machine, n_modes=N_MODES, ell=ELL, rows=rows), fh, indent=1)
    print(f"saved {args.out}/results.json")


if __name__ == "__main__":
    main()
