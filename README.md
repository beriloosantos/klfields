# klfields

Karhunen-Loève (KL) expansion of scalar and vector Gaussian random fields on
1D/2D/3D finite element meshes. Compiled C++/OpenMP backend, optional CUDA
backend, and matrix-free solvers whose memory grows linearly with mesh size.

[![tests](https://github.com/beriloosantos/klfields/actions/workflows/tests.yml/badge.svg)](https://github.com/beriloosantos/klfields/actions/workflows/tests.yml)
[![PyPI](https://img.shields.io/pypi/v/klfields.svg)](https://pypi.org/project/klfields/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25071678.svg)](https://doi.org/10.5281/zenodo.25071678)

> Status: alpha (current version in the PyPI badge above). The API may still change; see [CHANGELOG.md](https://github.com/beriloosantos/klfields/blob/main/CHANGELOG.md).

## Install

```bash
pip install klfields                       # CPU (C++/OpenMP); Linux, Windows, macOS (Apple Silicon)
pip install "klfields[cuda]"               # + GPU backend (CuPy, no CUDA toolkit needed)
pip install "klfields[io]"                 # + mesh files through meshio
pip install "klfields[inverse]"            # + inverse problems on the KL coefficients (pymoo)
```

### From source

```bash
git clone https://github.com/beriloosantos/klfields.git && cd klfields
python -m venv .venv && . .venv/bin/activate
pip install scikit-build-core pybind11 numpy scipy
pip install -e . --no-build-isolation      # builds the C++/OpenMP backend
pip install meshio pytest                  # mesh files (gmsh, VTU, XDMF, dolfin XML) and tests
pip install cupy-cuda12x                   # optional GPU backend (no CUDA toolkit needed)
pytest
```

## Quick start

```python
import numpy as np
import klfields as kf
from klfields import mesh

m = mesh.box(1.0, 0.5, 0.5, 20, 10, 10)                 # or mesh.read("lv.msh")
cov = kf.Matern52(sigma=0.3, length_scale=(0.4, 0.2, 0.2))  # anisotropic
kl = kf.solve(m, cov, n_modes=32)                       # auto: dense LAPACK / block Krylov / matrix-free
print(kl.eigenvalues[:5], kl.variance_fraction()[-1])
fields = kl.sample(100, rng=0)                          # (100, n_points)
kl_gpu = kf.solve(m, cov, 32, backend="cuda", precision="mixed")  # GPU, if available
my = kf.Isotropic(rho=lambda r: np.exp(-r) * np.cos(2 * r), length_scale=0.2)  # user kernel, compiled speed

# vector field with correlated components
unit = kf.solve(m, kf.Matern52(sigma=1.0, length_scale=0.3), 32)
vkl = kf.vector_kl(unit, B=[[1.0, 0.3, 0.0], [0.3, 1.0, 0.0], [0.0, 0.0, 0.5]])
u = vkl.sample(10)                                      # (10, n_points, 3)
```

### Sampling and saving the germs

Every `sample` method draws the standard normal germs (the KL coefficients) with
`method="mc"` (default), `"lhs"`, `"sobol"` or `"halton"`, or takes them as `xi=...`
(e.g. quadrature points for polynomial chaos). `return_xi=True` returns them with the
fields, and `kf.save_samples` stores both, so row `i` of `xi` always matches
realization `i`:

```python
fields, xi = kl.sample(256, method="sobol", rng=0, return_xi=True)  # xi: (256, n_modes)
kf.save_samples("run1.npz", xi, fields, kl=kl, method="sobol", seed=0)

z = kf.load_samples("run1.npz")               # dict: xi, fields, eigenvalues, method, seed, ...
same = kl.sample(xi=z["xi"])                  # the germs alone rebuild the fields
```

The same options exist in `vector_kl(...).sample`, `lognormal_permeability` and
`sample_frame_angles` (one germ array per axis, drawn as a single joint design).

### Where the field is evaluated

`sample` (and `pointwise_variance`) take `at=`:

| `at=` | values | accuracy | cost |
|---|---|---|---|
| `"nodes"` (default) | one per mesh node | exact: the P1 field of the expansion | none |
| `"cells"` | one per element: mean of its vertex values | exact cell average of the P1 field | negligible (needs the mesh, kept by `kf.solve`) |
| points `(m, dim)` | at any points (sensors, another mesh) | Nyström extension: equals the nodal values at the nodes and is smooth between them, so it differs from linear interpolation of the nodal values | `m x n` covariance evaluations, done once per point set and cached; memory is processed in blocks of 256 MB |

`mean` must be given at the same locations. For many points, evaluating on the mesh and
interpolating with your own solver is cheaper than the Nyström extension.

### Variance of the truncated field

A truncated expansion has the pointwise variance `kl.pointwise_variance()` =
`sum_k lambda_k phi_k(x)^2`, smaller than the model variance `C(x, x)`
(`kl.target_variance()`) by the truncation error; this is the usual KL convention.
`sample(..., rescale=True)` scales each value to the model variance exactly, at the cost
of a correlation structure that is no longer the optimal truncated one. Keep enough
modes (`variance_fraction`) rather than relying on the rescaling.

### Memory and disk

`sample` warns with `kf.KLFieldsResourceWarning` when the requested array is predicted not
to fit in the available memory, and `save_samples` when the file may not fit on disk. The
run is not stopped: to stop instead, use
`warnings.simplefilter("error", kf.KLFieldsResourceWarning)`; to skip the check,
`check_memory=False`. `kf.estimate_memory(n_samples, n_values, n_modes)` gives the numbers
beforehand, e.g. to choose a batch size (the saved germs make each batch reproducible).

### Saving, the covariance matrix and ParaView

- `kl.save` stores the covariance model with the expansion, so `KLExpansion.load(path)`
  needs no arguments (kernels defined by Python functions must be passed again);
  `VectorKLExpansion.save`/`load` do the same for vector fields. The file grows linearly
  with the mesh (about 200 bytes per node for a tetrahedral mesh and 20 modes, compressed);
  `save(path, cells=False)` leaves out the connectivity. The covariance matrix is never
  stored: recomputing it from the stored points and covariance model is faster than reading
  it from disk (`benchmarks/bench_storage.py`).
- `kf.covariance_matrix(mesh, cov)` returns the dense `Q` (or the cross-covariance with
  `other=` points) with the compiled backends. It needs `8 n^2` bytes; the solver never
  forms it in matrix-free mode.
- `kf.io.write_vtu(path, mesh, point_data=..., cell_data=...)` writes nodal and cell fields,
  scalar or vector (e.g. `at="cells"` samples, fiber directions).

### Inverse problems (pymoo)

`klfields.inverse` wraps a misfit as a [pymoo](https://pymoo.org) problem whose variables are
the KL germs, so a calibration searches `n_modes` coefficients instead of one value per node:

```python
from klfields.inverse import calibrate

def misfit(field):                        # e.g. run the forward model and compare with data
    return np.mean((forward(field) - data) ** 2)

res = calibrate(kl, misfit, n_modes=20, n_gen=200, seed=0)      # differential evolution
res.xi, res.field                         # best germs and field; res.result is the pymoo Result
kf.save_samples("calibrated.npz", res.xi[None], res.field[None], kl=kl, method="DE")
```

Any pymoo algorithm can be passed (`algorithm=`); several objectives use NSGA-II by default.
`prior_weight=1` adds the Gaussian prior of the expansion (`|xi|^2 / 2`), which gives the MAP
estimate when the misfit is a negative log-likelihood. `transform=` maps the field before the
misfit (e.g. `lambda f: 10 ** f`), `vectorized=True` evaluates a whole population at once, and
`at=` evaluates at cells or points.

The misfits of a population run in parallel with `n_workers=k` (local processes, or
`threads=True`) or with any pymoo runner (`runner=`: joblib, Dask, Ray); the fields are built
in the main process and only the forward-model calls are distributed. With processes the
misfit must be a top-level function and cannot rely on globals set at run time, so pass the
data with it:

```python
from functools import partial

def misfit(field, observed):              # top level, picklable
    return np.mean((forward(field) - observed) ** 2)

res = calibrate(kl, partial(misfit, observed=data), n_workers=8, n_gen=200, seed=0)
```

This is an integration with pymoo; built-in solvers that exploit the KL structure are planned
(see [`docs/roadmap.md`](https://github.com/beriloosantos/klfields/blob/main/docs/roadmap.md)).

Tutorials (scripts and Jupyter notebooks): see [`demos/`](https://github.com/beriloosantos/klfields/blob/main/demos/README.md).

No FEniCS needed: `klfields.fem` has P1 stiffness/gradients/Laplace solves, and
`klfields.applications.lv` builds LV meshes and rule-based fibers
(`examples/lv_fibers_kl.py` runs the full fiber-uncertainty pipeline).

Mass matrices from other FE codes (FEniCS/dolfinx, scikit-fem, ...) can be
passed directly: `kf.solve(points, cov, k, mass=M)`.

## Architecture

![klfields architecture](https://github.com/beriloosantos/klfields/raw/main/docs/images/architecture.png)

`klfields.solve` combines the mesh tools, a covariance model and an eigensolver. All
three reach the covariance only through `CovarianceOperator` (dense assembly, the
product `Q X` and cross-covariances), which has NumPy, C++/OpenMP and CUDA backends.
The covariance functions are written once in `src/klfields/_core/kernels.hpp` and
shared by the C++ and CUDA code. The application modules build on the returned
expansion.

## Formulation

A second-order random field $k(\mathbf{x},\theta)$ with mean $\bar{K}(\mathbf{x})$ and
covariance $C(\mathbf{x},\mathbf{y})$ is written in its Karhunen-Loève expansion
[1, 2, 3], truncated after $n_{KL}$ terms:

$$k(\mathbf{x},\theta) \approx \bar{K}(\mathbf{x}) + \sum_{i=1}^{n_{KL}} \eta_i(\theta)\sqrt{\lambda_i}\,\phi_i(\mathbf{x}),$$

where $\eta_i$ are uncorrelated random variables with zero mean and unit variance
(standard normal for Gaussian fields) and $(\lambda_i,\phi_i)$ are the eigenpairs of
the Fredholm integral equation of the second kind

$$\int_D C(\mathbf{x},\mathbf{y})\,\phi_i(\mathbf{y})\,d\mathbf{y} = \lambda_i\,\phi_i(\mathbf{x}).$$

The truncated expansion is optimal in the mean-square sense for a fixed number of
terms, which is why the same eigenproblem appears as the proper orthogonal
decomposition, kernel principal component analysis, or low-rank approximations of
Gaussian processes. In uncertainty quantification it turns a random field into a
few random variables for Monte Carlo or polynomial chaos [3, 4].

klfields discretizes the eigenproblem with P1 (linear) finite elements, with the
kernel interpolated in the same basis. The Galerkin method gives the generalized
eigenproblem

$$\mathbf{M}\mathbf{Q}\mathbf{M}\,\boldsymbol{\phi}_i = \lambda_i\,\mathbf{M}\boldsymbol{\phi}_i, \qquad
M_{ij} = \int_D v_i v_j\,d\mathbf{x}, \qquad Q_{ij} = C(\mathbf{x}_i,\mathbf{x}_j),$$

for the nodal values $\boldsymbol{\phi}_i$ of each eigenfunction, where $v_j$ are the
basis functions [3, 5]. The mass matrix $\mathbf{M}$ is sparse, but $\mathbf{Q}$ is
dense, with $n^2$ entries for $n$ nodes. klfields keeps $\mathbf{M}$ sparse,
computes only the leading eigenpairs with a block Krylov method, and can apply
$\mathbf{Q}$ without storing it (memory $O(n)$), on CPUs (C++/OpenMP) or GPUs (CUDA).

This formulation was used in our earlier work to generate random permeability
fields for foam flow in porous media [6] and, in cardiac mechanics, to perturb the
fiber orientation of left-ventricle models [7], a vector-valued application with an
isotropic perturbation.

### References

Foundational works

1. K. Karhunen. Über lineare Methoden in der Wahrscheinlichkeitsrechnung. *Annales
   Academiae Scientiarum Fennicae, Series A. I. Mathematica-Physica* 37:1-79, 1947.
2. M. Loève. *Elementary Probability Theory*. Springer, 1977.
3. R. G. Ghanem, P. D. Spanos. *Stochastic Finite Elements: A Spectral Approach*.
   Springer, 1991 (revised edition: Dover, 2003).
   https://doi.org/10.1007/978-1-4612-3094-6
4. O. P. Le Maître, O. M. Knio. *Spectral Methods for Uncertainty Quantification*.
   Springer, 2010.
5. C. Schwab, R. A. Todor. Karhunen-Loève approximation of random fields by
   generalized fast multipole methods. *Journal of Computational Physics*
   217(1):100-122, 2006. https://doi.org/10.1016/j.jcp.2006.01.048

Previous work of the authors

6. B. de Oliveira Santos, R. Weber dos Santos, I. Igreja, G. Chapiro, B. M. Rocha.
   Impacts of permeability heterogeneities on foam flow in porous media:
   uncertainty quantification and sensitivity analysis. *Gas Science and
   Engineering* 142:205710, 2025. https://doi.org/10.1016/j.jgsce.2025.205710
7. B. de Oliveira Santos, R. M. Guedes, L. P. da Silva Barra, R. F. Marcomini,
   R. Weber dos Santos, B. M. Rocha. Forward uncertainty quantification and
   sensitivity analysis of the Holzapfel-Ogden model for the left ventricular
   passive mechanics. In *Computational Science - ICCS 2022*, Lecture Notes in
   Computer Science, Springer, pp. 749-761, 2022.
   https://doi.org/10.1007/978-3-031-08760-8_61

## Benchmarks

* SPE10 domain (896 to 119,641 nodes, 8 modes, exact reference): klfields and
  OpenTURNS agree to round-off; UQpy's eigenvalue errors are 16 to 64 times larger.
* 119,641 nodes, 8 modes: 42.6 s and 450 MB matrix-free on 32 CPU threads (OpenTURNS
  with Spectra: 239 s and 109 GB); 1.9 s on an A100 in mixed precision.
* Cube with 10^6 nodes, 20 modes: 2,949 s on 32 CPU threads, 136 s (double) and
  73 s (mixed) on an A100, using 7.1 GB (a stored covariance matrix would need 8 TB).
* Storing Q does not save time either (laptop, 8 threads, NVMe, cold reads, 20 modes):

  | nodes | Q file, read | expansion file, read | recompute Q from the expansion |
  |---|---|---|---|
  | 8,000 | 512 MB, 0.59 s | 1.6 MB, 0.02 s | 0.33 s |
  | 13,824 | 1.53 GB, 2.0 s | 2.8 MB, 0.02 s | 1.0 s |

  Reading Q is limited by the disk bandwidth (0.77 GB/s here) and grows as n^2 bytes,
  while recomputing it is parallel arithmetic that scales with cores and GPUs; writing
  the 1.53 GB Q took 10.8 s against 0.25 s for the expansion. At 10^5 nodes Q would
  be 80 GB (about 100 s to read here), at 10^6 nodes 8 TB; the saved expansion stays at
  about 200 bytes per node. Script: `benchmarks/bench_storage.py`.

Scripts and instructions: [`benchmarks/`](https://github.com/beriloosantos/klfields/tree/main/benchmarks) and
[`benchmarks/server/README.md`](https://github.com/beriloosantos/klfields/blob/main/benchmarks/server/README.md).

## Project history

klfields replaces earlier research scripts used for permeability fields in porous
media and fiber uncertainty in cardiac models. The Python scripts are kept in
[`legacy/`](https://github.com/beriloosantos/klfields/blob/main/legacy/README.md), together with the first parallel versions (C with
OpenMP/MPI, and CUDA) from a course project, in
[`legacy/solution_parallel/`](https://github.com/beriloosantos/klfields/tree/main/legacy/solution_parallel).

## Citing

If you use klfields, please cite the archived software:

> B. de Oliveira Santos, G. Chapiro, R. Weber dos Santos, B. M. Rocha. klfields:
> scalable Karhunen-Loève expansion of random fields on finite element meshes.
> Zenodo. https://doi.org/10.5281/zenodo.25071678

This DOI always points to the latest version; each release also has its own DOI
on the Zenodo page. GitHub's "Cite this repository" button gives the same
reference in BibTeX and APA (from [CITATION.cff](https://github.com/beriloosantos/klfields/blob/main/CITATION.cff)).

## Contributing and support

Bug reports, questions and feature requests: open an
[issue](https://github.com/beriloosantos/klfields/issues). Pull requests are
welcome; see [CONTRIBUTING.md](https://github.com/beriloosantos/klfields/blob/main/CONTRIBUTING.md).

## License

MIT, see [LICENSE.txt](https://github.com/beriloosantos/klfields/blob/main/LICENSE.txt).
