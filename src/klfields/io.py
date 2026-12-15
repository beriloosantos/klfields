"""Readers for the text files produced by the pre-package workflow (legacy/)."""

from __future__ import annotations

import numpy as np
from scipy import sparse

__all__ = ["read_legacy_points", "read_legacy_mass", "write_vtu"]


def read_legacy_points(path: str) -> np.ndarray:
    """``coordinates_*.txt`` / ``my_points.txt``: one row per spatial dimension -> (n, dim)."""
    p = np.loadtxt(path)
    return np.ascontiguousarray(p.T if p.shape[0] <= 3 else p)


def read_legacy_mass(path: str, n: int | None = None) -> sparse.csr_matrix:
    """``Matrix_M_*.txt``: ``row col value`` triplets exported from dolfin."""
    t = np.loadtxt(path)
    i, j = t[:, 0].astype(np.int64), t[:, 1].astype(np.int64)
    n = n or int(max(i.max(), j.max()) + 1)
    return sparse.csr_matrix((t[:, 2], (i, j)), shape=(n, n))


def write_vtu(path: str, mesh, point_data: dict | None = None, cell_data: dict | None = None) -> None:
    """Write a mesh with nodal and/or cell fields for ParaView. Needs meshio.

    Each field is an array of shape ``(n,)`` (scalar) or ``(n, p)`` (vector, e.g. fiber
    directions or a vector KL sample); ``n`` is the number of nodes for ``point_data``
    and of cells for ``cell_data``. Two-component vectors are padded with zeros to
    three, as ParaView expects.
    """
    import meshio

    def prep(data, n, kind):
        out = {}
        for name, v in (data or {}).items():
            v = np.asarray(v, dtype=float)
            if v.shape[0] != n:
                raise ValueError(f"{kind} field {name!r} has {v.shape[0]} values, expected {n}")
            if v.ndim == 2 and v.shape[1] == 2:
                v = np.column_stack([v, np.zeros(n)])
            out[name] = v
        return out

    ctype = {2: "line", 3: "triangle", 4: "tetra"}[mesh.cells.shape[1]]
    pdata = prep(point_data, mesh.points.shape[0], "point")
    cdata = {k: [v] for k, v in prep(cell_data, mesh.cells.shape[0], "cell").items()}
    meshio.write(path, meshio.Mesh(mesh.points, [(ctype, mesh.cells)], point_data=pdata, cell_data=cdata))
