r"""Germs (KL coefficients) for sampling, and saving them with the samples.

A KL realisation is ``mean + sum_i xi_i sqrt(lambda_i) phi_i``, with independent
standard normal germs ``xi``. :func:`draw_germs` draws the ``(n_samples, n_modes)``
germ matrix with one of the methods below; every ``sample`` method of the package
accepts ``method=...`` (or the germs themselves through ``xi=...``) and returns them
with ``return_xi=True``. :func:`save_samples` stores the germs next to the fields, so
row ``i`` of ``xi`` always matches realisation ``i`` (e.g. for sensitivity analysis or
surrogates built on the KL coefficients), and :func:`load_samples` reads them back.

Methods
  ``"mc"``      plain Monte Carlo (``Generator.standard_normal``)
  ``"lhs"``     Latin hypercube sampling (``scipy.stats.qmc.LatinHypercube``)
  ``"sobol"``   scrambled Sobol' sequence (``scipy.stats.qmc.Sobol``); balanced
                when ``n_samples`` is a power of 2
  ``"halton"``  scrambled Halton sequence (``scipy.stats.qmc.Halton``)

The quasi-random and stratified methods draw uniform points in ``[0, 1)^n_modes`` and
map them to normals with the inverse normal CDF.
"""

from __future__ import annotations

import warnings
from typing import Mapping

import numpy as np
from scipy.special import ndtri

__all__ = ["METHODS", "draw_germs", "save_samples", "load_samples"]

METHODS = ("mc", "lhs", "sobol", "halton")


def _qmc(cls, rng, **kw):
    """QMC engine seeded by a Generator (``rng=`` since SciPy 1.15, ``seed=`` before)."""
    try:
        return cls(rng=rng, **kw)
    except TypeError:
        return cls(seed=rng, **kw)


def draw_germs(n_samples: int, n_modes: int, method: str = "mc", *, rng=None, scramble: bool = True) -> np.ndarray:
    """Standard normal germs of shape ``(n_samples, n_modes)``.

    ``rng`` is anything accepted by ``numpy.random.default_rng`` (seed, Generator or
    None); the same seed and method give the same germs. ``scramble`` applies to the
    Sobol' and Halton sequences (unscrambled sequences start at the origin, which is
    mapped to the first point of the inverse CDF that is not infinite).
    """
    n_samples, n_modes = int(n_samples), int(n_modes)
    if n_samples < 1 or n_modes < 1:
        raise ValueError("n_samples and n_modes must be positive")
    method = method.lower()
    rng = np.random.default_rng(rng)
    if method == "mc":
        return rng.standard_normal((n_samples, n_modes))
    from scipy.stats import qmc

    if method == "lhs":
        u = _qmc(qmc.LatinHypercube, rng, d=n_modes).random(n_samples)
    elif method == "sobol":
        if n_samples & (n_samples - 1):
            warnings.warn(f"Sobol' points are balanced for powers of 2; got n_samples={n_samples}",
                          stacklevel=2)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # scipy repeats the power-of-2 warning
            u = _qmc(qmc.Sobol, rng, d=n_modes, scramble=scramble).random(n_samples)
    elif method == "halton":
        u = _qmc(qmc.Halton, rng, d=n_modes, scramble=scramble).random(n_samples)
    else:
        raise ValueError(f"unknown sampling method {method!r}; choose from {METHODS}")
    eps = 0.5 / (n_samples * 1024)  # keep the inverse CDF finite at 0 and 1
    return ndtri(np.clip(u, eps, 1.0 - eps))


def resolve_germs(xi, n_samples: int, n_modes: int, method: str, rng) -> np.ndarray:
    """Germs given by the user (checked) or drawn with ``method``."""
    if xi is None:
        return draw_germs(n_samples, n_modes, method, rng=rng)
    xi = np.atleast_2d(np.asarray(xi, dtype=float))
    if xi.shape[1] != n_modes:
        raise ValueError(f"xi has {xi.shape[1]} columns, expected n_modes={n_modes}")
    return xi


def save_samples(path, xi, fields=None, *, kl=None, method: str | None = None, seed=None, **extra) -> None:
    """Save germs and (optionally) the fields they generated in one ``.npz`` file.

    ``xi`` and ``fields`` are arrays, or dicts of arrays (e.g. one per fiber axis from
    :func:`klfields.applications.fibers.sample_frame_angles`). ``kl`` (a scalar or
    vector expansion) stores its eigenvalues, so a later analysis knows which
    expansion produced the germs; ``method`` and ``seed`` record how they were drawn.
    Extra keyword arrays are stored as given.
    """
    from . import __version__
    from .resources import check_disk

    payload = {"klfields_version": __version__}
    for name, val in (("xi", xi), ("fields", fields)):
        if val is None:
            continue
        if isinstance(val, Mapping):
            payload[f"{name}_keys"] = np.array(list(val), dtype=str)
            payload.update({f"{name}__{k}": np.asarray(v) for k, v in val.items()})
        else:
            payload[name] = np.asarray(val)
    if kl is not None:
        payload["eigenvalues"] = np.asarray(kl.eigenvalues)
    if method is not None:
        payload["method"] = np.array(method)
    if seed is not None:
        payload["seed"] = np.array(seed)
    payload.update({k: np.asarray(v) for k, v in extra.items()})
    check_disk(sum(np.asarray(v).nbytes for v in payload.values()), path, f"saving samples to {path}")
    np.savez_compressed(path, **payload)


def load_samples(path) -> dict:
    """Read a file written by :func:`save_samples`; dict entries are rebuilt as dicts."""
    out = {}
    with np.load(path) as z:
        keys = set(z.files)
        for name in ("xi", "fields"):
            if f"{name}_keys" in keys:
                axes = [str(k) for k in z[f"{name}_keys"]]
                out[name] = {k: z[f"{name}__{k}"] for k in axes}
                keys -= {f"{name}_keys", *(f"{name}__{k}" for k in axes)}
        for k in keys:
            v = z[k]
            out[k] = v.item() if v.ndim == 0 else v
    return out
