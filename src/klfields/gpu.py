"""GPU backend: CuPy + NVRTC runtime compilation of ``_core/kernels.hpp``.

No CUDA toolkit is needed at install time (``pip install klfields[cuda]``). The
kernel source is the same header the C++/OpenMP backend uses, so CPU and GPU
evaluate identical formulas.

precision
    ``"double"``: FP64 everywhere (reference).
    ``"mixed"``: kernel values and the partial sums over one tile of 128 points
    in FP32, the sum across tiles in FP64 (relative error ~1e-7). Much faster on
    consumer GPUs whose FP64 rate is 1/32 or 1/64 of FP32 (GeForce series).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    import cupy as cp

    def _gpu_ok() -> bool:
        try:
            return cp.cuda.runtime.getDeviceCount() > 0
        except Exception:
            return False

    HAS_GPU = _gpu_ok()
except ImportError:  # pragma: no cover
    cp = None
    HAS_GPU = False

__all__ = ["HAS_GPU", "GpuCovariance", "device_info"]

_HEADER = (Path(__file__).parent / "_core" / "kernels.hpp").read_text(encoding="utf-8")

# One thread per output row i and right-hand side; points j streamed through
# shared memory tiles. X, Y row-major (n, m).
_SOURCE = _HEADER + r"""
#define TILE 128
#define MAXD 4

template <typename R>
__device__ __forceinline__ R corr(int kind, R r2, const klfields::KernelParams& kp) {
    return (R)klfields::correlation_from_r2(kind, (double)r2, kp);
}
// FP32 fast paths for the closed-form kernels (mixed precision)
template <>
__device__ __forceinline__ float corr<float>(int kind, float r2, const klfields::KernelParams& kp) {
    switch (kind) {
        case 0: return expf(-0.5f * r2);
        case 1: return expf(-sqrtf(r2));
        case 2: { float a = 1.7320508f * sqrtf(r2); return (1.f + a) * expf(-a); }
        case 3: { float r = sqrtf(r2), a = 2.2360680f * r; return (1.f + a + 5.f * r2 / 3.f) * expf(-a); }
        default: return (float)klfields::correlation_from_r2(kind, (double)r2, kp);
    }
}

// Each thread owns row i and up to MC right-hand sides (columns col0..col0+MC-1),
// so one kernel evaluation serves MC columns (block eigensolvers send 8-30 columns).
// MC is a template parameter (1, 8, 16 or 32) chosen from m on the host.
template <typename R, int MC>
__device__ void matmat_impl(const double* __restrict__ pts, int n, int d, int kind, double sigma2,
                            double param, const double* __restrict__ table, int ntab, double inv_dr,
                            const double* __restrict__ X, int m, double* __restrict__ Y) {
    // shared tiles: point coordinates and the matching rows of X (as R)
    __shared__ R tile[TILE * MAXD];
    __shared__ R xs[TILE * MC];
    klfields::KernelParams kp{param, table, ntab, inv_dr};
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int col0 = blockIdx.y * MC;
    const int mc = min(MC, m - col0);
    R xi[MAXD] = {0, 0, 0, 0};
    if (i < n) for (int k = 0; k < d; ++k) xi[k] = (R)pts[i * d + k];
    double acc[MC];
#pragma unroll
    for (int c = 0; c < MC; ++c) acc[c] = 0.0;
    for (int j0 = 0; j0 < n; j0 += TILE) {
        const int jmax = min(TILE, n - j0);
        const int jl = j0 + threadIdx.x;
        if (jl < n) for (int k = 0; k < d; ++k) tile[threadIdx.x * d + k] = (R)pts[jl * d + k];
        for (int e = threadIdx.x; e < jmax * MC; e += blockDim.x) {
            const int t = e / MC, q = e % MC;
            xs[e] = q < mc ? (R)X[(size_t)(j0 + t) * m + col0 + q] : (R)0;
        }
        __syncthreads();
        if (i < n) {
            // partial sums over one tile in R (FP32 in mixed precision), then FP64 across tiles
            R part[MC];
#pragma unroll
            for (int q = 0; q < MC; ++q) part[q] = 0;
            for (int jj = 0; jj < jmax; ++jj) {
                R r2 = 0;
                for (int k = 0; k < d; ++k) { R t = xi[k] - tile[jj * d + k]; r2 += t * t; }
                const R c = corr<R>(kind, r2, kp);
#pragma unroll
                for (int q = 0; q < MC; ++q) part[q] += c * xs[jj * MC + q];
            }
#pragma unroll
            for (int q = 0; q < MC; ++q) acc[q] += (double)part[q];
        }
        __syncthreads();
    }
    if (i < n) for (int q = 0; q < mc; ++q) Y[(size_t)i * m + col0 + q] = sigma2 * acc[q];
}

#define KLF_MATMAT(NAME, R, MCOLS)                                                                         \
    extern "C" __global__ void NAME(const double* pts, int n, int d, int kind, double sigma2, double param,   \
                                    const double* table, int ntab, double inv_dr, const double* X, int m,     \
                                    double* Y) {                                                              \
        matmat_impl<R, MCOLS>(pts, n, d, kind, sigma2, param, table, ntab, inv_dr, X, m, Y);                  \
    }
KLF_MATMAT(matmat_f64_1, double, 1)
KLF_MATMAT(matmat_f64_8, double, 8)
KLF_MATMAT(matmat_f64_16, double, 16)
KLF_MATMAT(matmat_f64_32, double, 32)
KLF_MATMAT(matmat_f32_1, float, 1)
KLF_MATMAT(matmat_f32_8, float, 8)
KLF_MATMAT(matmat_f32_16, float, 16)
KLF_MATMAT(matmat_f32_32, float, 32)

// Dense block of the covariance: rows [r0, r0 + nr), all columns, row-major.
extern "C" __global__ void dense_rows(const double* pts, int n, int d, int kind, double sigma2, double param,
                                      const double* table, int ntab, double inv_dr, int r0, int nr, double* out) {
    klfields::KernelParams kp{param, table, ntab, inv_dr};
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)nr * n) return;
    const int i = r0 + (int)(idx / n), j = (int)(idx % n);
    double r2 = 0.0;
    for (int k = 0; k < d; ++k) { double t = pts[i * d + k] - pts[j * d + k]; r2 += t * t; }
    out[idx] = sigma2 * klfields::correlation_from_r2(kind, r2, kp);
}
"""


@lru_cache(maxsize=1)
def _module():
    return cp.RawModule(code=_SOURCE, options=("--std=c++14",), name_expressions=None)


def device_info() -> dict:
    if not HAS_GPU:
        return {}
    p = cp.cuda.runtime.getDeviceProperties(0)
    return dict(name=p["name"].decode(), compute_capability=f"{p['major']}.{p['minor']}",
                memory_gb=p["totalGlobalMem"] / 1e9)


class GpuCovariance:
    """Device-resident points; matrix-free ``Q @ X`` and dense row blocks."""

    BLOCK = 128

    def __init__(self, scaled_points: np.ndarray, backend_args: tuple, precision: str = "double"):
        if not HAS_GPU:
            raise RuntimeError("no CUDA device available (CuPy could not find a GPU/driver)")
        if scaled_points.shape[1] > 4:
            raise ValueError("GPU backend supports dim <= 4")
        if precision not in ("double", "mixed"):
            raise ValueError("precision must be 'double' or 'mixed'")
        kind, sigma2, param, table, rmax = backend_args
        self.n, self.d = scaled_points.shape
        self.pts = cp.asarray(np.ascontiguousarray(scaled_points, dtype=np.float64))
        self.table = cp.asarray(table if table.size else np.zeros(1))
        ntab = int(table.size)
        inv_dr = (ntab - 1) / rmax if ntab else 0.0
        self._scalars = (np.int32(kind), np.float64(sigma2), np.float64(param))
        self._tab = (self.table, np.int32(ntab), np.float64(inv_dr))
        mod = _module()
        pre = "matmat_f32" if precision == "mixed" else "matmat_f64"
        self._matmat = {mc: mod.get_function(f"{pre}_{mc}") for mc in (1, 8, 16, 32)}
        self._dense = mod.get_function("dense_rows")

    def matmat(self, X):
        """X: NumPy or CuPy (n, m). Returns the same array type."""
        on_host = isinstance(X, np.ndarray)
        Xd = cp.ascontiguousarray(cp.asarray(X, dtype=cp.float64))
        m = Xd.shape[1]
        Y = cp.empty_like(Xd)
        mc = next((c for c in (1, 8, 16) if m <= c), 32)  # columns per thread: one kernel value serves mc columns
        grid = ((self.n + self.BLOCK - 1) // self.BLOCK, (m + mc - 1) // mc)
        kind, sigma2, param = self._scalars
        self._matmat[mc](grid, (self.BLOCK,), (self.pts, np.int32(self.n), np.int32(self.d), kind, sigma2, param,
                                           *self._tab, Xd, np.int32(m), Y))
        return cp.asnumpy(Y) if on_host else Y

    def dense(self, to_host: bool = True, row_block: int = 4096):
        """Full Q built on the device in row blocks."""
        Q = cp.empty((self.n, self.n), dtype=cp.float64)
        kind, sigma2, param = self._scalars
        for r0 in range(0, self.n, row_block):
            nr = min(row_block, self.n - r0)
            out = Q[r0 : r0 + nr]
            threads = 256
            blocks = (nr * self.n + threads - 1) // threads
            self._dense((blocks,), (threads,), (self.pts, np.int32(self.n), np.int32(self.d), kind, sigma2, param,
                                                *self._tab, np.int32(r0), np.int32(nr), out))
        return cp.asnumpy(Q) if to_host else Q
