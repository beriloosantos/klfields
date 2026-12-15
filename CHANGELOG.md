# Changelog

All notable changes to klfields are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/) (0.x: the API may still change).

## [Unreleased]

### Added
- Sampling methods for the germs: `method="mc"` (default), `"lhs"`, `"sobol"` and
  `"halton"` in `KLExpansion.sample`, `VectorKLExpansion.sample`,
  `lognormal_permeability` and `sample_frame_angles` (new module `klfields.sampling`,
  `kf.draw_germs`).
- `return_xi=True` returns the germs with the fields; `kf.save_samples` and
  `kf.load_samples` store and read germs, fields, eigenvalues, method and seed in one
  `.npz` file.
- `sample_frame_angles` accepts the germs per axis (`xi={"f": ..., "s": ...}`).
- Prebuilt wheels for Windows (x86_64) and macOS (Apple Silicon), with the OpenMP
  runtime bundled (MSVC `vcomp140.dll`, Homebrew `libomp`); CI tests on Linux,
  Windows and macOS.

### Changed
- `sample_frame_angles` draws the germs of all axes as one joint design: with two or
  more axes, the same seed gives different angles than in 0.1.0 (single-axis calls
  and every other `sample` method with the default `method="mc"` are unchanged).

### Fixed
- CMake finds Homebrew's libomp on macOS and warns when OpenMP is missing instead of
  silently building a single-threaded extension.
- The GPU kernel header is read as UTF-8 regardless of the system code page.

## [0.1.0] - 2026-12-10

First public release, archived on Zenodo: https://doi.org/10.5281/zenodo.25072737

### Added
- `kf.solve`: P1 Galerkin KL eigenproblem on 1D/2D/3D simplex meshes, with
  consistent, lumped or user-supplied mass matrices.
- Eigensolvers: dense LAPACK (`eigh`), block Krylov with M-inner-product
  Rayleigh-Ritz and thick restart (`block`), ARPACK (`lanczos`); `auto` picks
  `eigh` up to 1000 nodes or for many modes (n_modes > n/20), `block` otherwise.
- Matrix-free covariance products in C++/OpenMP (32 x 128 tiles) and CUDA through
  CuPy/NVRTC, in double or mixed precision.
- Covariances: squared exponential, exponential, Matérn 3/2 and 5/2, rational
  quadratic, user isotropic (`Isotropic`, tabulated at compiled speed) and fully
  general (`Callable`); anisotropic length scales; `from_legacy` for the kernel of
  the earlier scripts.
- `KLExpansion`: sampling with user germs, `variance_fraction` from the operator
  trace, `truncate`, Nyström `evaluate_modes`, save/load.
- Vector fields with correlated components (`vector_kl`).
- `klfields.fem` (P1 stiffness, gradients, Dirichlet solves), mesh I/O through
  meshio, VTU output.
- Applications: log-normal permeability, left-ventricle meshes and rule-based
  fibres, fibre perturbation and dispersion metrics.
- Demos (scripts and notebooks), examples, benchmarks, tests.

[Unreleased]: https://github.com/beriloosantos/klfields/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/beriloosantos/klfields/releases/tag/v0.1.0
