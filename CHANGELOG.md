# Changelog

All notable changes to klfields are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/) (0.x: the API may still change).

## [Unreleased]

### Changed
- Release workflow: PyPI re-runs no longer fail on files already
  published, and a release whose tag does not match the package version fails clearly.
- README: version-neutral status line and absolute links, so the PyPI page works.

### Added
- Demo 06: fibers on a left atrium surface mesh (FiberNet model, downloaded on first use),
  with in-plane rotations about the surface normal and a VTU file for ParaView.

## [0.2.0] - 2026-12-15

Archived on Zenodo: https://doi.org/10.5281/zenodo.25267834

### Added
- Sampling methods for the germs: `method="mc"` (default), `"lhs"`, `"sobol"` and
  `"halton"` in `KLExpansion.sample`, `VectorKLExpansion.sample`,
  `lognormal_permeability` and `sample_frame_angles` (new module `klfields.sampling`,
  `kf.draw_germs`).
- `return_xi=True` returns the germs with the fields; `kf.save_samples` and
  `kf.load_samples` store and read germs, fields, eigenvalues, method and seed in one
  `.npz` file.
- `sample_frame_angles` accepts the germs per axis (`xi={"f": ..., "s": ...}`).
- `at=` in every `sample` method: `"nodes"` (default), `"cells"` (cell means of the P1
  field) or an array of points (Nyström extension, cached per point set);
  `KLExpansion.modes_at`. `kf.solve` keeps the mesh cells in `KLExpansion.cells`.
- `pointwise_variance()` and `target_variance()` for scalar and vector expansions, and
  `sample(..., rescale=True)` to match the model variance exactly.
- `kl.save` stores the covariance model and the cells; `KLExpansion.load(path)` needs no
  covariance for the built-in models and warns when a given one differs.
  `VectorKLExpansion.save`/`load`. `save(path, cells=False)` leaves out the cells.
- `benchmarks/bench_storage.py`: storing Q versus storing the expansion and recomputing Q.
- Memory and disk checks: `sample`, `vector sample` and `covariance_matrix` warn with
  `KLFieldsResourceWarning` when the output may not fit in memory, `save_samples` when
  the file may not fit on disk; the run continues. `kf.estimate_memory`.
- `kf.covariance_matrix`: dense covariance or cross-covariance with the compiled backends.
- `io.write_vtu` writes cell data and vector fields.
- `klfields.inverse` (extra `[inverse]`): `KLInverseProblem` and `calibrate`, pymoo
  problems on the KL germs with bounds, optional Gaussian prior, transforms and several
  objectives; parallel misfit evaluation with `n_workers=` (processes or threads) or any
  pymoo runner (`runner=`).
- Prebuilt wheels for Windows (x86_64) and macOS (Apple Silicon), with the OpenMP
  runtime bundled (MSVC `vcomp140.dll`, Homebrew `libomp`); CI tests on Linux,
  Windows and macOS. The macOS wheels target the macOS version of the build runner
  (older versions build from the sdist with `brew install libomp`).

### Changed
- `sample_frame_angles` draws the germs of all axes as one joint design: with two or
  more axes, the same seed gives different angles than in 0.1.0 (single-axis calls
  and every other `sample` method with the default `method="mc"` are unchanged).

### Fixed
- `evaluate_modes` processes the points in blocks, instead of forming the full
  `(m, n)` cross-covariance.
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

[Unreleased]: https://github.com/beriloosantos/klfields/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/beriloosantos/klfields/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/beriloosantos/klfields/releases/tag/v0.1.0
