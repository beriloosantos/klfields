"""Demo 06: vector-valued fields and uncertain cardiac fibres on a left ventricle."""

# %% [markdown]
# # 06 · Vector fields and an application to cardiac fibres
#
# The KL expansion is not only for scalar material properties. This notebook shows
#
# 1. **vector fields** whose components are correlated with each other (`kf.vector_kl`);
# 2. **uncertain fibre directions** in a left ventricle (LV): a KL field gives a random rotation angle at every node,
#    and the reference fibres are rotated by it.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import klfields as kf
from klfields import mesh
from klfields.applications import lv
from klfields.applications.fibers import helix_angle, perturb_frame, sample_frame_angles

ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "data" / "meshes").is_dir())

# %% [markdown]
# ## 1. Vector fields with correlated components
#
# A separable model: $\mathrm{Cov}[u_a(\mathbf{x}), u_b(\mathbf{y})] = B_{ab}\, C(\mathbf{x}, \mathbf{y})$, where $B$ is a
# symmetric positive definite matrix between components. Solve the scalar KL of $C$ once (unit variance) and
# `kf.vector_kl(unit_kl, B)` builds the vector expansion from it.

# %%
nx, ny = 60, 30
m = mesh.rectangle(2.0, 1.0, nx, ny)
unit = kf.solve(m, kf.Matern52(sigma=1.0, length_scale=0.3), 40)
B = np.array([[1.0, 0.8], [0.8, 1.0]])  # strongly correlated x and y components
vkl = kf.vector_kl(unit, B)
u = vkl.sample(2000, rng=0)  # (samples, nodes, components)
print("sample shape:", u.shape)
print("empirical correlation between components at one node:", np.corrcoef(u[:, 500, 0], u[:, 500, 1])[0, 1].round(3))

fig, ax = plt.subplots(figsize=(9, 4.5))
p = m.points
ax.quiver(p[::3, 0], p[::3, 1], u[0, ::3, 0], u[0, ::3, 1], np.hypot(u[0, ::3, 0], u[0, ::3, 1]), cmap="viridis")
ax.set_aspect("equal")
ax.set_title("one vector realization (correlation 0.8 between components)")
plt.show()

# %% [markdown]
# ## 2. Left ventricle: reference fibres
#
# `klfields.applications.lv` reads or generates an LV mesh, tags the endocardium, epicardium and base, and builds
# rule-based fibres (Bayer et al., 2012) with helix angle +60° at the endocardium and -60° at the epicardium.
# This is the legacy LV mesh of the project (1786 nodes, metres).

# %%
heart = mesh.read(str(ROOT / "data" / "meshes" / "LV_mesh_3_6395" / "mesh_3_6395.xml"))
lv.mark_lv_boundaries(heart)
fb = lv.rule_based_fibers(heart, alpha_endo=60, alpha_epi=-60)
print({k: len(v) for k, v in heart.facet_tags.items()}, "boundary facets")

fig, ax = plt.subplots(figsize=(6, 3.4))
ax.plot(fb.transmural, fb.helix, ".", ms=2)
ax.set(xlabel="transmural coordinate (0 endo, 1 epi)", ylabel="helix angle [deg]", title="reference fibres")
plt.show()

# %% [markdown]
# ## 3. Random rotation angles from a KL expansion
#
# The perturbation angle is a Gaussian field with standard deviation 0.1 rad (~6°) and a correlation length of 5 mm.
# `sample_frame_angles` draws one angle field per rotation axis, and `perturb_frame` rotates the local frame
# (fibre $f$, sheet $s$, normal $n$). Rotating about $s$ changes the helix angle.

# %%
kl_ang = kf.solve(heart, kf.SquaredExponential(sigma=0.10, length_scale=0.005), 64)
print(f"64 modes: {100 * kl_ang.variance_fraction()[-1]:.1f}% of the variance")
# A 5 mm correlation length on a ventricle ~7 cm tall is short, so 64 modes capture only part of the variance.
# Increase n_modes (or use kl_ang.truncate(energy=...) on a larger solve) when the small scales matter.

angles = sample_frame_angles(kl_ang, axes=("s",), n_samples=3, rng=1)
fig, axs = plt.subplots(1, 3, figsize=(14, 3.4), sharey=True)
for i, ax in enumerate(axs):
    f, s, n = perturb_frame(fb.f, fb.s, fb.n, angles={"s": angles["s"][i]})
    h = helix_angle(f, fb.e_c, fb.e_l)
    ax.plot(fb.transmural, fb.helix, ".", ms=1.5, color="0.75", label="reference")
    ax.plot(fb.transmural, h, ".", ms=1.5, label="perturbed")
    ax.set(xlabel="transmural coordinate", title=f"sample {i + 1}: mean |Δ helix| = {np.abs(h - fb.helix).mean():.1f}°")
axs[0].set_ylabel("helix angle [deg]")
axs[0].legend(markerscale=6, frameon=False)
plt.tight_layout()
plt.show()

# %% [markdown]
# The angle field is smooth in space because of the correlation length: neighbouring fibres rotate together.

# %%
fig = plt.figure(figsize=(6, 5))
ax = fig.add_subplot(projection="3d")
sc = ax.scatter(heart.points[:, 0], heart.points[:, 2], heart.points[:, 1], c=np.degrees(angles["s"][0]), cmap="RdBu_r", s=6)
fig.colorbar(sc, shrink=0.6, label="rotation angle [deg]")
ax.set_axis_off()
plt.show()

# %% [markdown]
# For the full study (isotropic vs anisotropic perturbations, mean dispersion index, VTU output for ParaView), run
# `python examples/lv_fibers_kl.py`.

# %% [markdown]
# ## 4. Left atrium: fibers on a surface mesh
#
# Thin tissues such as the atrial wall are often modeled as surfaces. `klfields` solves the Galerkin problem
# directly on triangle meshes embedded in 3D, so the same steps apply. Here the left atrium model of FiberNet
# (Ruiz Herrera et al., *Eng. Comput.* 2022, https://doi.org/10.1007/s00366-022-01709-3; data under the AGPL-3.0
# license, downloaded on first use) has fibers given per triangle and a local frame whose third vector `c` is
# normal to the surface. On a surface, the natural perturbation is a single angle that rotates each fiber in the
# tangent plane, about `c`, so one scalar KL field is enough.

# %%
import urllib.request

import meshio
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from klfields.applications.fibers import perturb_fibers

la_path = ROOT / "data" / "fibernet" / "LA_model.vtk"
if not la_path.exists():
    la_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve("https://raw.githubusercontent.com/fsahli/FiberNet/main/data/LA_model.vtk", la_path)
raw = meshio.read(str(la_path))
atrium = mesh.read(str(la_path))
f0 = raw.cell_data["fibers"][0]
c0 = raw.cell_data["c_cell"][0]
c0 /= np.linalg.norm(c0, axis=1)[:, None]
print(f"{atrium.n_points} nodes, {len(atrium.cells)} triangles, topological dimension {atrium.tdim} in 3D")

kl_la = kf.solve(atrium, kf.SquaredExponential(sigma=0.1, length_scale=10.0), 100)  # rad, mm
print(f"100 modes: {100 * kl_la.variance_fraction()[-1]:.1f}% of the variance")

theta = kl_la.sample(1, rng=1, at="cells")[0]  # one angle per triangle
f1 = perturb_fibers(f0, theta, axis=c0)
dev = np.degrees(np.arccos(np.clip(np.abs(np.sum(f1 * f0, axis=1)), 0, 1)))
print(f"deviation: mean {dev.mean():.1f} deg, 95th percentile {np.percentile(dev, 95):.1f} deg; "
      f"still tangent: max |f.c| = {np.abs(np.sum(f1 * c0, axis=1)).max():.2f} (as in the reference)")

# %% [markdown]
# The left panel shows the deviation from the reference fibers. In the right panel, the reference fibers (gray) and
# the perturbed ones (red) are drawn on the side of the atrium facing the viewer, a few millimeters apart.

# %%
P, T = atrium.points, atrium.cells
ctr = P[T].mean(axis=1)
nrm = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
nrm /= np.linalg.norm(nrm, axis=1)[:, None]
nrm *= np.sign(np.sum((ctr - P.mean(axis=0)) * nrm, axis=1))[:, None]  # outward
elev, azim = 20, -60
cam = np.array([np.cos(np.radians(elev)) * np.cos(np.radians(azim)),
                np.cos(np.radians(elev)) * np.sin(np.radians(azim)), np.sin(np.radians(elev))])
front = np.nonzero(nrm @ cam > 0.25)[0]
_, first = np.unique(np.floor(ctr[front] / 4.0).astype(int), axis=0, return_index=True)  # one fiber per 4 mm
sel = front[first]

fig = plt.figure(figsize=(13, 4.5))
for k, title in enumerate(["fiber deviation [deg]", "fibers: reference (gray), perturbed (red)"]):
    ax = fig.add_subplot(1, 2, k + 1, projection="3d")
    ax.computed_zorder = False
    color = plt.get_cmap("magma_r")(np.clip(dev / np.percentile(dev, 99), 0, 1)) if k == 0 else (0.93, 0.93, 0.93, 1)
    ax.add_collection3d(Poly3DCollection(P[T], facecolors=color, edgecolors="none", zorder=1))
    if k == 1:
        for v, col, lw, z in ((f0, "#555555", 2.6, 2), (f1, "#d62728", 1.1, 3)):
            base = ctr[sel] + 0.8 * nrm[sel]
            seg = np.stack([base - 1.6 * v[sel], base + 1.6 * v[sel]], axis=1)
            ax.add_collection3d(Line3DCollection(seg, colors=col, linewidths=lw, zorder=z))
    for i in range(3):
        getattr(ax, "set_" + "xyz"[i] + "lim")(P[:, i].min(), P[:, i].max())
    ax.set_box_aspect(np.ptp(P, axis=0))
    ax.view_init(elev, azim)
    ax.set_axis_off()
    ax.set_title(title)
plt.tight_layout()
plt.show()

# %% [markdown]
# The deviations are realistic (a few degrees), so the red fibers stay close to the gray ones; regions with large
# deviation in the left panel are where they visibly turn. For an interactive view, write the fields to a VTU file
# and open it in ParaView:

# %%
kf.io.write_vtu(ROOT / "outputs" / "atrium_fibers.vtu", atrium,
                cell_data={"fiber_reference": f0, "fiber_perturbed": f1, "deviation_deg": dev, "angle_rad": theta})
print("wrote outputs/atrium_fibers.vtu")

# %% [markdown]
# The covariance uses the straight-line (3D) distance between points. With a correlation length that is small
# compared with the atrium, this is close to the distance along the surface; points on opposite walls that are
# close in 3D are slightly correlated.
