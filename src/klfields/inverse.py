r"""Inverse problems on the KL coefficients, through pymoo (``pip install klfields[inverse]``).

The unknown field is parameterized by its KL germs, ``f(xi) = mean + Phi diag(sqrt(lambda)) xi``,
so a calibration searches ``n_modes`` coefficients instead of one value per node. The
user supplies a misfit ``misfit(field) -> float`` (or several objectives), which usually
runs the forward model and compares it with data; :class:`KLInverseProblem` wraps it as
a pymoo ``Problem`` whose variables are the germs, and :func:`calibrate` runs a pymoo
algorithm and returns the best germs and field.

``prior_weight`` adds ``prior_weight * |xi|^2 / 2`` to every objective. When the misfit
is a negative log-likelihood, ``prior_weight=1`` gives the maximum a posteriori estimate
under the Gaussian prior of the KL expansion; it also regularizes the poorly informed
high-order modes. The bounds ``[-bound, bound]`` (default 4, i.e. four standard deviations
of the prior) keep the search in the region where the prior has mass.

Parallel evaluation: the fields of a population are built in the main process (one
matrix product), and only the misfit calls, which usually run the forward model, are
distributed. ``runner=`` accepts any pymoo runner (``StarmapParallelization``,
``JoblibParallelization``, ``DaskParallelization``, ``RayParallelization``) or a callable
``runner(f, X) -> list``; :func:`calibrate` also takes ``n_workers=k`` (a local process
pool, or threads with ``threads=True``). With processes the misfit must be picklable (a
top-level function, not a lambda or closure), and the workers do not see globals set at
run time (Python >= 3.14 starts them with ``forkserver`` on Linux and ``spawn`` elsewhere):
pass the data with the function, e.g. ``functools.partial(misfit, data=observed)``.
Threads avoid both restrictions but only help when the forward model releases the GIL
(compiled solvers, external executables). When the forward
model is itself parallel, keep workers x threads per worker within the number of cores.

This module is an integration with pymoo; klfields does not implement its own optimizers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

__all__ = ["KLInverseProblem", "CalibrationResult", "calibrate"]


def _pymoo():
    try:
        import pymoo  # noqa: F401
        from pymoo.core.problem import Problem
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("klfields.inverse needs pymoo: pip install 'klfields[inverse]' (or pip install pymoo)") \
            from exc
    return Problem


def _make_problem_class():
    Problem = _pymoo()

    class _KLInverseProblem(Problem):
        def __init__(self, kl, misfit, *, mean=0.0, n_modes=None, n_obj=1, bound=4.0, prior_weight=0.0,
                     transform=None, at="nodes", vectorized=False, runner=None):
            self.kl = kl if n_modes is None else kl.truncate(n_modes)
            self.misfit = misfit
            self.mean = mean
            self.prior_weight = float(prior_weight)
            self.transform = transform
            self.at = at
            self.vectorized = vectorized
            self.runner = runner
            if vectorized and runner is not None:
                raise ValueError("runner distributes single fields; use vectorized=False with a runner")
            n = self.kl.n_modes
            super().__init__(n_var=n, n_obj=n_obj, xl=-float(bound) * np.ones(n), xu=float(bound) * np.ones(n))

        def field(self, xi: np.ndarray) -> np.ndarray:
            """Field(s) for germs ``xi`` (n_modes,) or (pop, n_modes), after ``transform``."""
            f = self.kl.sample(xi=np.atleast_2d(xi), mean=self.mean, at=self.at, check_memory=False)
            if self.transform is not None:
                f = self.transform(f)
            return f[0] if np.ndim(xi) == 1 else f

        def _evaluate(self, X, out, *args, **kwargs):
            fields = self.field(X)
            if self.vectorized:
                F = np.asarray(self.misfit(fields), dtype=float).reshape(X.shape[0], -1)
            else:
                vals = self.runner(self.misfit, list(fields)) if self.runner is not None else \
                    [self.misfit(f) for f in fields]
                F = np.array([np.atleast_1d(v) for v in vals], dtype=float).reshape(X.shape[0], -1)
            if F.shape[1] != self.n_obj:
                raise ValueError(f"misfit returned {F.shape[1]} objectives, expected n_obj={self.n_obj}")
            if self.prior_weight:
                F = F + 0.5 * self.prior_weight * np.sum(X * X, axis=1, keepdims=True)
            out["F"] = F

    return _KLInverseProblem


def KLInverseProblem(kl, misfit: Callable[[np.ndarray], Any], *, mean=0.0, n_modes: int | None = None,
                     n_obj: int = 1, bound: float = 4.0, prior_weight: float = 0.0, transform=None, at="nodes",
                     vectorized: bool = False, runner=None):
    """pymoo ``Problem`` whose variables are the KL germs of ``kl``.

    Parameters
    ----------
    kl : KLExpansion
        The expansion of the unknown field (use :meth:`~klfields.KLExpansion.truncate`
        or ``n_modes`` to calibrate fewer modes).
    misfit : callable
        ``misfit(field) -> float`` or a sequence of ``n_obj`` floats; with
        ``vectorized=True`` it receives all fields of a population, ``(pop, m)``, and
        returns ``(pop,)`` or ``(pop, n_obj)``.
    mean, at : as in :meth:`~klfields.KLExpansion.sample`.
    transform : callable, optional
        Applied to the field before the misfit, e.g. ``lambda f: 10.0 ** f`` for a
        log10 permeability.
    bound, prior_weight : see the module docstring.
    runner : pymoo runner or callable ``runner(f, fields) -> list``, optional
        Evaluates the misfit of the population in parallel (see the module docstring).

    The returned object also has ``field(xi)``, which rebuilds the field of any germs.
    """
    return _make_problem_class()(kl, misfit, mean=mean, n_modes=n_modes, n_obj=n_obj, bound=bound,
                                 prior_weight=prior_weight, transform=transform, at=at, vectorized=vectorized,
                                 runner=runner)


@dataclass
class CalibrationResult:
    """Outcome of :func:`calibrate`.

    For one objective, ``xi`` (n_modes,) and ``field`` are the best solution and ``F``
    its objective value; for several, they hold the Pareto set: ``xi`` (n_front,
    n_modes), ``field`` (n_front, m), ``F`` (n_front, n_obj). ``result`` is the pymoo
    ``Result`` (history, timings, the algorithm state).
    """

    xi: np.ndarray
    field: np.ndarray
    F: np.ndarray
    problem: Any
    result: Any


def calibrate(kl, misfit, *, algorithm=None, n_gen: int = 100, pop_size: int | None = None, seed=None,
              verbose: bool = False, n_workers: int | None = None, threads: bool = False,
              **problem_kw) -> CalibrationResult:
    """Minimize ``misfit`` over the KL germs with a pymoo algorithm.

    ``algorithm`` is any pymoo algorithm instance; the default is differential
    evolution (``DE``) for one objective and ``NSGA2`` for several, with a population of
    ``max(20, 2 n_modes)``. ``problem_kw`` are passed to :func:`KLInverseProblem`. The
    returned germs can be saved with :func:`klfields.save_samples` and turned into
    fields with ``kl.sample(xi=...)``.

    ``n_workers=k`` evaluates the misfits of each population on ``k`` local processes
    (``threads=True``: threads); the pool is closed at the end. For other back ends
    (joblib, Dask, Ray) pass ``runner=`` instead. The result does not depend on the
    number of workers.
    """
    _pymoo()
    if n_workers is not None and n_workers > 1:
        if problem_kw.get("runner") is not None:
            raise ValueError("give either n_workers or runner, not both")
        from multiprocessing.pool import Pool, ThreadPool

        from pymoo.parallelization.starmap import StarmapParallelization

        with (ThreadPool if threads else Pool)(n_workers) as pool:
            return calibrate(kl, misfit, algorithm=algorithm, n_gen=n_gen, pop_size=pop_size, seed=seed,
                             verbose=verbose, runner=StarmapParallelization(pool.starmap), **problem_kw)
    from pymoo.optimize import minimize

    problem = KLInverseProblem(kl, misfit, **problem_kw)
    pop = pop_size or max(20, 2 * problem.n_var)
    if algorithm is None:
        if problem.n_obj == 1:
            from pymoo.algorithms.soo.nonconvex.de import DE

            algorithm = DE(pop_size=pop)
        else:
            from pymoo.algorithms.moo.nsga2 import NSGA2

            algorithm = NSGA2(pop_size=pop)
    res = minimize(problem, algorithm, ("n_gen", n_gen), seed=seed, verbose=verbose)
    xi = np.asarray(res.X, dtype=float)
    return CalibrationResult(xi=xi, field=problem.field(xi), F=np.asarray(res.F, dtype=float), problem=problem,
                             result=res)
