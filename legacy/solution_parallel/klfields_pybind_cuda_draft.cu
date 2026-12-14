// CUDA backend (experimental, untested on hardware in this repo yet).
//
// Two paths, following legacy/cad_parallel/compute_KL.cu:
//  * CudaCovariance.matmat: matrix-free Y = Q X with point tiles staged in shared
//    memory. Q is never stored; device memory is O(n * (dim + m)).
//  * dense_eigh: dense Q built on the device, then cuSOLVER syevd for the
//    standard symmetric problem W^1/2 Q W^1/2 (lumped mass). Memory O(n^2).
//
// Differences from the legacy code:
//  * no T = M^T Q M dense products (M is sparse, so mass weighting is done in
//    Python or as a diagonal scaling here);
//  * beta = 0 in GEMMs (legacy used beta = 1 on uninitialised d_Tmat);
//  * any spatial dimension; coordinates are pre-scaled by the length scales.
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <stdexcept>
#include <vector>
#include <string>

#include "kernels.hpp"

namespace py = pybind11;
using CArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

#define KLF_CUDA(call)                                                                \
    do {                                                                              \
        cudaError_t e_ = (call);                                                      \
        if (e_ != cudaSuccess)                                                        \
            throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(e_)); \
    } while (0)

#define KLF_CUSOLVER(call)                                                              \
    do {                                                                                \
        cusolverStatus_t s_ = (call);                                                   \
        if (s_ != CUSOLVER_STATUS_SUCCESS)                                              \
            throw std::runtime_error("cuSOLVER error " + std::to_string((int)s_));      \
    } while (0)

namespace {

constexpr int MAX_DIM = 4;
constexpr int TILE = 128;

// One thread per output row i; points j are streamed through shared memory.
// X and Y are row-major (n, m).
__global__ void matmat_kernel(const double* __restrict__ pts, int n, int d, int kind, double sigma2,
                              const double* __restrict__ X, int m, double* __restrict__ Y) {
    __shared__ double tile[TILE * MAX_DIM];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    double xi[MAX_DIM] = {0, 0, 0, 0};
    if (i < n)
        for (int k = 0; k < d; ++k) xi[k] = pts[i * d + k];
    const int col = blockIdx.y;  // one grid row per right-hand side
    double acc = 0.0;
    for (int j0 = 0; j0 < n; j0 += TILE) {
        const int jl = j0 + threadIdx.x;
        if (threadIdx.x < TILE && jl < n)
            for (int k = 0; k < d; ++k) tile[threadIdx.x * d + k] = pts[jl * d + k];
        __syncthreads();
        const int jmax = min(TILE, n - j0);
        if (i < n) {
            for (int jj = 0; jj < jmax; ++jj) {
                double r2 = 0.0;
                for (int k = 0; k < d; ++k) {
                    const double t = xi[k] - tile[jj * d + k];
                    r2 += t * t;
                }
                acc += klfields::correlation_from_r2(kind, r2) * X[(j0 + jj) * m + col];
            }
        }
        __syncthreads();
    }
    if (i < n) Y[i * m + col] = sigma2 * acc;
}

// Dense symmetric (column-major == row-major) weighted covariance:
// A_ij = w_i^1/2 * C(x_i, x_j) * w_j^1/2.
__global__ void dense_kernel(const double* __restrict__ pts, int n, int d, int kind, double sigma2,
                             const double* __restrict__ sqrtw, double* __restrict__ A) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long total = (long long)n * n;
    if (idx >= total) return;
    const int i = (int)(idx / n), j = (int)(idx % n);
    double r2 = 0.0;
    for (int k = 0; k < d; ++k) {
        const double t = pts[i * d + k] - pts[j * d + k];
        r2 += t * t;
    }
    A[idx] = sqrtw[i] * sigma2 * klfields::correlation_from_r2(kind, r2) * sqrtw[j];
}

class CudaCovariance {
   public:
    CudaCovariance(const CArray& coords, int kind, double sigma2) : kind_(kind), sigma2_(sigma2) {
        if (coords.ndim() != 2) throw std::invalid_argument("coords must be (n, dim)");
        n_ = (int)coords.shape(0);
        d_ = (int)coords.shape(1);
        if (d_ > MAX_DIM) throw std::invalid_argument("CUDA backend supports dim <= 4");
        KLF_CUDA(cudaMalloc(&pts_, sizeof(double) * n_ * d_));
        KLF_CUDA(cudaMemcpy(pts_, coords.data(), sizeof(double) * n_ * d_, cudaMemcpyHostToDevice));
    }
    ~CudaCovariance() { cudaFree(pts_); }
    CudaCovariance(const CudaCovariance&) = delete;
    CudaCovariance& operator=(const CudaCovariance&) = delete;

    py::array_t<double> matmat(const CArray& X) {
        if (X.ndim() != 2 || X.shape(0) != n_) throw std::invalid_argument("X must be (n, m)");
        const int m = (int)X.shape(1);
        py::array_t<double> out({(py::ssize_t)n_, (py::ssize_t)m});
        double *dX = nullptr, *dY = nullptr;
        const size_t bytes = sizeof(double) * (size_t)n_ * m;
        KLF_CUDA(cudaMalloc(&dX, bytes));
        KLF_CUDA(cudaMalloc(&dY, bytes));
        KLF_CUDA(cudaMemcpy(dX, X.data(), bytes, cudaMemcpyHostToDevice));
        {
            py::gil_scoped_release release;
            dim3 grid((n_ + TILE - 1) / TILE, m);
            matmat_kernel<<<grid, TILE>>>(pts_, n_, d_, kind_, sigma2_, dX, m, dY);
            KLF_CUDA(cudaGetLastError());
            KLF_CUDA(cudaDeviceSynchronize());
        }
        KLF_CUDA(cudaMemcpy(out.mutable_data(), dY, bytes, cudaMemcpyDeviceToHost));
        cudaFree(dX);
        cudaFree(dY);
        return out;
    }

    // Returns all eigenpairs of W^1/2 Q W^1/2 in ascending order (syevd).
    py::tuple dense_eigh(const CArray& weights) {
        if (weights.ndim() != 1 || weights.shape(0) != n_) throw std::invalid_argument("weights must be (n,)");
        std::vector<double> sw(n_);
        for (int i = 0; i < n_; ++i) sw[i] = std::sqrt(weights.data()[i]);
        double *dA = nullptr, *dw = nullptr, *dEval = nullptr, *work = nullptr;
        int* dInfo = nullptr;
        const size_t nn = (size_t)n_ * n_;
        KLF_CUDA(cudaMalloc(&dA, sizeof(double) * nn));
        KLF_CUDA(cudaMalloc(&dw, sizeof(double) * n_));
        KLF_CUDA(cudaMalloc(&dEval, sizeof(double) * n_));
        KLF_CUDA(cudaMalloc(&dInfo, sizeof(int)));
        KLF_CUDA(cudaMemcpy(dw, sw.data(), sizeof(double) * n_, cudaMemcpyHostToDevice));
        py::array_t<double> evals(n_);
        py::array_t<double> evecs({(py::ssize_t)n_, (py::ssize_t)n_});
        int info = 0;
        {
            py::gil_scoped_release release;
            const int threads = 256;
            const long long blocks = ((long long)nn + threads - 1) / threads;
            dense_kernel<<<(unsigned)blocks, threads>>>(pts_, n_, d_, kind_, sigma2_, dw, dA);
            KLF_CUDA(cudaGetLastError());
            cusolverDnHandle_t h;
            KLF_CUSOLVER(cusolverDnCreate(&h));
            int lwork = 0;
            KLF_CUSOLVER(cusolverDnDsyevd_bufferSize(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n_, dA,
                                                     n_, dEval, &lwork));
            KLF_CUDA(cudaMalloc(&work, sizeof(double) * lwork));
            KLF_CUSOLVER(cusolverDnDsyevd(h, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER, n_, dA, n_, dEval,
                                          work, lwork, dInfo));
            KLF_CUDA(cudaMemcpy(&info, dInfo, sizeof(int), cudaMemcpyDeviceToHost));
            cusolverDnDestroy(h);
        }
        if (info != 0) throw std::runtime_error("cusolverDnDsyevd failed, info=" + std::to_string(info));
        KLF_CUDA(cudaMemcpy(evals.mutable_data(), dEval, sizeof(double) * n_, cudaMemcpyDeviceToHost));
        // cuSOLVER is column-major: column k of dA is eigenvector k. Copied as
        // row-major this gives evecs[k, :] = eigenvector k (transposed in Python).
        KLF_CUDA(cudaMemcpy(evecs.mutable_data(), dA, sizeof(double) * nn, cudaMemcpyDeviceToHost));
        cudaFree(dA);
        cudaFree(dw);
        cudaFree(dEval);
        cudaFree(dInfo);
        cudaFree(work);
        return py::make_tuple(evals, evecs);
    }

    int n() const { return n_; }

   private:
    double* pts_ = nullptr;
    int n_ = 0, d_ = 0, kind_;
    double sigma2_;
};

int device_count() {
    int c = 0;
    if (cudaGetDeviceCount(&c) != cudaSuccess) return 0;
    return c;
}

}  // namespace

PYBIND11_MODULE(_cuda, m) {
    m.doc() = "klfields CUDA backend (experimental)";
    m.def("device_count", &device_count);
    py::class_<CudaCovariance>(m, "CudaCovariance")
        .def(py::init<const CArray&, int, double>(), py::arg("coords"), py::arg("kind"), py::arg("sigma2"))
        .def("matmat", &CudaCovariance::matmat, py::arg("X"))
        .def("dense_eigh", &CudaCovariance::dense_eigh, py::arg("weights"))
        .def_property_readonly("n", &CudaCovariance::n);
}
