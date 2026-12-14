# Legacy code (pre-package)

Unmodified copies of the scripts that this package replaces, kept for
reference and regression comparison. Do not import them from the package.

| Folder | Origin | What it is |
|---|---|---|
| `cardiac_lv/` | 2021 scripts | LV mesh, ldrb fibres, KL fibre perturbation, MDI/HA metrics (FEniCS 2019 + pulse + ldrb) |
| `cardiac_3d_monodomain/` | 2021 scripts | Hand-written FE + KL fibres + monodomain (Mitchell-Schaeffer) |
| `porous_media_pce/` | MSc scripts | KL of log-permeability (SPE10) for PCE studies |
| `solution_parallel/` | course project, Dec 2024 - Jan 2025 (also at https://github.com/beriloosantos/parallel_programming) | Covariance matrix and KL in Python, C (sequential, OpenMP, MPI) and CUDA: the first parallel versions |

Known issues: the kernel is
exponential with length 2l² (not squared exponential), the 3D LV cases use 2D
distance, the mode sort/flip is wrong, and the fibre perturbation is additive.

Reproduce the legacy kernel with `klfields.from_legacy(sigma_kl, l_kl)`.
