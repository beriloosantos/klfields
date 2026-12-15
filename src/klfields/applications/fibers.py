"""Cardiac fibre perturbation with KL random fields.

The legacy scripts (legacy/cardiac_lv) added the same scalar KL value to all
three fibre components and renormalised. That changes the direction by an
amount that depends on the original orientation and biases fibres toward
(1, 1, 1). Here the KL field is an *angle* and the fibre frame is rotated
about one of its own axes, so |f| = 1 exactly and the frame stays orthonormal.

Axis meaning for a rule-based frame (s = transmural, as in ldrb/Bayer 2012):
  about s -> helix angle (f stays in the wall tangent plane)
  about n -> transverse / imbrication angle (f tilts out of the wall plane)
  about f -> sheet angle (f unchanged, s and n rotate)
The legacy behaviour is kept as ``mode="legacy_additive"`` for reproducibility.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "rotate_about_axis", "perturb_fibers", "perturb_frame", "sample_frame_angles",
    "helix_angle", "mean_dispersion_index", "grid_dispersion_index",
]


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rotate_about_axis(v: np.ndarray, axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Rodrigues rotation of vectors ``v (n, 3)`` about unit ``axis (n, 3)`` by ``angle (n,)`` rad."""
    k = _unit(np.asarray(axis, dtype=float))
    v = np.asarray(v, dtype=float)
    c, s = np.cos(angle)[:, None], np.sin(angle)[:, None]
    return v * c + np.cross(k, v) * s + k * np.sum(k * v, axis=1, keepdims=True) * (1.0 - c)


def perturb_fibers(f, angle, axis=None, *, s=None, mode: str = "rotation"):
    """Perturb a fibre field with a KL realisation.

    Parameters
    ----------
    f : (n, 3) fibre directions at the KL nodes.
    angle : (n,) KL sample, interpreted as radians (mode="rotation") or as an
        additive scalar (mode="legacy_additive").
    axis : (n, 3) rotation axis; defaults to f x s (sheet normal, i.e. a
        transverse-angle perturbation) if ``s`` is given. Pass ``axis=s`` to
        perturb the helix angle. Prefer :func:`perturb_frame`.
    Returns (n, 3) unit vectors. With ``s`` given and mode="rotation", returns
    the rotated pair (f', s') so the orthonormal frame is preserved.
    """
    f = _unit(np.asarray(f, dtype=float))
    angle = np.asarray(angle, dtype=float)
    if mode == "legacy_additive":
        return _unit(f + angle[:, None])
    if mode != "rotation":
        raise ValueError(mode)
    if axis is None:
        if s is None:
            raise ValueError("give axis or the sheet direction s")
        axis = np.cross(f, s)
    fr = rotate_about_axis(f, axis, angle)
    if s is not None:
        return fr, rotate_about_axis(np.asarray(s, float), axis, angle)
    return fr


_AXES = ("f", "s", "n")


def perturb_frame(f, s, n=None, *, angles: dict):
    """Rotate the orthonormal fibre frame (f, s, n) about 1 to 3 of its own axes.

    ``angles`` maps axis name -> nodal angle (radians). With s transmural:
    ``{"s": a}`` perturbs the helix angle only; ``{"s": a, "n": b}`` adds the
    transverse (out-of-wall) angle; ``"f"`` rotates the sheet about the fibre
    and leaves f unchanged.
    Rotations are applied in the order f, s, n about the *current* frame
    (intrinsic), so the frame stays orthonormal.
    """
    f = _unit(np.asarray(f, float))
    s = _unit(np.asarray(s, float))
    n = _unit(np.cross(f, s)) if n is None else _unit(np.asarray(n, float))
    unknown = set(angles) - set(_AXES)
    if unknown:
        raise ValueError(f"unknown axes {unknown}; use 'f', 's', 'n'")
    for ax in _AXES:
        if ax not in angles:
            continue
        a = np.asarray(angles[ax], float)
        k = {"f": f, "s": s, "n": n}[ax]
        f, s, n = (rotate_about_axis(v, k, a) if v is not k else v for v in (f, s, n))
    return f, s, n


def sample_frame_angles(kl, axes=("n",), n_samples: int = 1, *, xi=None, method: str = "mc", rng=None,
                        return_xi: bool = False, at="nodes", rescale: bool = False):
    """Independent KL angle fields per axis.

    * ``kl`` a single :class:`~klfields.KLExpansion` -> **isotropic**: same
      covariance for every axis, independent germs (one KL solve in total).
    * ``kl`` a dict ``{"n": kl_n, "s": kl_s, ...}`` -> **anisotropic**: each
      axis has its own variance/correlation length (one KL solve per axis).

    Returns ``{axis: (n_samples, n_points)}``; feed sample ``i`` to
    :func:`perturb_frame` as ``{ax: out[ax][i] for ax in out}``.

    The germs of all axes are drawn together with ``method`` (one point set of
    dimension sum of n_modes, so quasi-random designs stay balanced across axes), or
    given as ``xi = {axis: (n_samples, n_modes)}``. With ``return_xi=True`` the result
    is ``(angles, xi)`` with ``xi`` in the same dict form. ``at`` and ``rescale`` as
    in :meth:`klfields.KLExpansion.sample`; ``at="cells"`` gives one angle per cell,
    for fibers stored per element.
    """
    from ..sampling import draw_germs

    if isinstance(kl, dict):
        axes = tuple(kl)
    for ax in axes:
        if ax not in _AXES:
            raise ValueError(f"unknown axis {ax!r}")
    kls = {ax: (kl[ax] if isinstance(kl, dict) else kl) for ax in axes}
    if xi is None:
        sizes = [kls[ax].n_modes for ax in axes]
        joint = draw_germs(n_samples, sum(sizes), method, rng=rng)
        xi = dict(zip(axes, np.split(joint, np.cumsum(sizes)[:-1], axis=1)))
    elif set(xi) != set(axes):
        raise ValueError(f"xi must have one entry per axis {axes}, got {tuple(xi)}")
    out = {ax: kls[ax].sample(xi=xi[ax], at=at, rescale=rescale) for ax in axes}
    return (out, xi) if return_xi else out


def helix_angle(f, e_circ, e_long) -> np.ndarray:
    """Helix angle in degrees from local circumferential/longitudinal unit vectors."""
    f = _unit(np.asarray(f, float))
    return np.degrees(np.arctan2(np.sum(f * e_long, 1), np.sum(f * e_circ, 1)))


def mean_dispersion_index(points, f, radius: float) -> np.ndarray:
    """Mean Dispersion Index of fibre directions within ``radius`` of each point.

    MDI = sqrt(sum (t_i - t_bar)^2) / (sqrt(6) t_bar), t_i eigenvalues of the
    scatter matrix T = mean(f f^T) over the neighbourhood. Replaces the O(n^2)
    double loop over cells in the legacy scripts by a KD-tree query.
    """
    from scipy.spatial import cKDTree

    points = np.asarray(points, float)
    f = _unit(np.asarray(f, float))
    tree = cKDTree(points)
    neigh = tree.query_ball_point(points, r=radius)
    out = np.empty(len(points))
    for i, nb in enumerate(neigh):
        F = f[nb]
        T = F.T @ F / len(nb)
        t = np.linalg.eigvalsh(T)
        tb = t.mean()
        out[i] = np.sqrt(np.sum((t - tb) ** 2)) / (np.sqrt(6.0) * tb)
    return out


def grid_dispersion_index(points, f, n_boxes: int = 10, min_count: int = 2):
    """MDI on a regular grid of ``n_boxes**3`` boxes covering the bounding box.

    The method of Santos, Rocha & Marcomini (ENMC 2021), following
    Garcia-Canadilla et al. (2019): the fibre vectors whose points (e.g. cell
    centroids) fall in a box give the scatter matrix S = mean(f f^T), and
    MDI = sqrt(sum (t_i - t_bar)^2) / (sqrt(6) t_bar) from its eigenvalues
    (1 = aligned, 0 = isotropic). Vectorised: one pass to bin, one batched eigvalsh.

    Returns
    -------
    mdi : (n_boxes, n_boxes, n_boxes) array, NaN for boxes with < ``min_count`` vectors
    box_of_point : (n,) flat box index of every point (``mdi.ravel()[box_of_point]``
        maps the box value back to the points/cells)
    """
    points = np.asarray(points, float)
    f = _unit(np.asarray(f, float))
    lo, hi = points.min(axis=0), points.max(axis=0)
    ijk = np.floor((points - lo) / np.where(hi > lo, hi - lo, 1.0) * n_boxes).astype(int)
    ijk = np.clip(ijk, 0, n_boxes - 1)
    box = np.ravel_multi_index(ijk.T, (n_boxes,) * points.shape[1])
    nb = n_boxes ** points.shape[1]
    S = np.zeros((nb, 3, 3))
    np.add.at(S, box, f[:, :, None] * f[:, None, :])
    cnt = np.bincount(box, minlength=nb)
    ok = cnt >= min_count
    t = np.linalg.eigvalsh(S[ok] / cnt[ok, None, None])
    tb = t.mean(axis=1)
    mdi = np.full(nb, np.nan)
    mdi[ok] = np.sqrt(np.sum((t - tb[:, None]) ** 2, axis=1)) / (np.sqrt(6.0) * tb)
    return mdi.reshape((n_boxes,) * points.shape[1]), box
