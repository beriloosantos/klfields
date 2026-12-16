# Roadmap

Planned work, with the reasoning behind it. Items move to the CHANGELOG when released.

## Built-in inverse solvers (next release)

`klfields.inverse` currently wraps pymoo, which treats the calibration as a black box with
box bounds. In a calibration almost all the time is spent in the forward model, so speed comes
from needing fewer forward runs. A built-in solver can exploit two facts pymoo does not know:
the unknowns are KL germs with a standard Gaussian prior, and the field is linear in them,
`k = mean + Phi sqrt(Lambda) xi`.

Typical cost for 30 modes, in forward runs (orders of magnitude from the literature, to be
measured on our own problems before quoting them):

| approach | forward runs | notes |
|---|---|---|
| pymoo DE (current default: population 60, 200 generations) | ~12,000 | global, structure-blind |
| ensemble smoother / ensemble Kalman inversion (ES-MDA, EKI) | ~400-800 (100 members x 4-8 iterations) | derivative-free, parallel per iteration, uses the Gaussian prior, returns a posterior ensemble (uncertainty) |
| L-BFGS with user gradients dF/dk | ~20-100 forward + adjoint solves | exact chain rule dF/dxi = sqrt(Lambda) Phi^T dF/dk |
| projection of a known field | 0 | closed form (done by hand in the SPE10 demo and paper figure) |

Plan:

1. `kl.project(field, mean=...)`: germs of a given field, `xi = Lambda^{-1/2} Phi^T M (k - mean)`.
2. ES-MDA / EKI with a parallel ensemble runner (same `runner=` / `n_workers=` interface as
   `calibrate`), returning the calibrated ensemble and its germs, ready for `save_samples`.
3. Gradient-based calibration (L-BFGS) when the forward model provides `dF/dk` (adjoints),
   with the Gaussian prior as regularization.
4. Mode continuation: calibrate the leading modes first and add modes progressively.
5. Later: posterior sampling with preconditioned Crank-Nicolson (pCN) MCMC, robust to the
   number of KL modes.

Keep pymoo for what it does best: multimodal misfits (global search), several objectives
(NSGA-II Pareto fronts), constraints and non-smooth problems. Do not reimplement GA/NSGA-II.

First step: prototype ES-MDA on the SPE10 example and measure the forward runs against DE.

## Other items

- macOS wheels for older versions: 0.2.0 wheels are tagged `macosx_26_0_arm64` because
  Homebrew's libomp targets the runner's macOS. Bundle conda-forge `llvm-openmp` (built for
  macOS 11) instead, set `MACOSX_DEPLOYMENT_TARGET=11.0`, and upload the extra wheels to the
  existing release (PyPI accepts new files for an existing version).
- Batch sampling generator (`iter_samples`) to keep memory bounded for very large runs.
- Non-stationary covariance models; hierarchical approximations of Q; multi-GPU execution
  (also listed in the paper appendix).
- Rerun `benchmarks/bench_storage.py` on the server (sizes near 10^5 nodes).
