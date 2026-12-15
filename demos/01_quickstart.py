"""Demo 01: first KL expansion with klfields (1D)."""

# %% [markdown]
# # 01 · Quick start: a KL expansion in 1D
#
# A Gaussian random field $f(\mathbf{x}, \theta)$ with mean $\bar{f}(\mathbf{x})$ and covariance
# $C(\mathbf{x}, \mathbf{y})$ can be written as the **Karhunen-Loève (KL) expansion**
#
# $$ f(\mathbf{x}, \theta) = \bar{f}(\mathbf{x}) + \sum_{i=1}^{\infty} \sqrt{\lambda_i}\, \phi_i(\mathbf{x})\, \xi_i(\theta), \qquad \xi_i \sim \mathcal{N}(0, 1), $$
#
# where $(\lambda_i, \phi_i)$ are the eigenpairs of the covariance operator
# $\int_D C(\mathbf{x}, \mathbf{y})\, \phi_i(\mathbf{y})\, d\mathbf{y} = \lambda_i \phi_i(\mathbf{x})$.
# Keeping only the first $n_{KL}$ terms gives the best $n_{KL}$-term approximation in the mean-square sense.
#
# `klfields` solves this eigenproblem with P1 finite elements on any 1D/2D/3D simplex mesh.
# In this notebook you will:
#
# 1. build a mesh and pick a covariance;
# 2. compute the eigenpairs with `kf.solve`;
# 3. look at the eigenvalue decay and the captured variance;
# 4. draw realizations with `kl.sample`, and build one by hand to see that it is just the sum above;
# 5. choose the sampling method of the germs $\xi$ (Monte Carlo, Latin hypercube, Sobol', Halton) and save
#    them with the realizations.

# %%
import matplotlib.pyplot as plt
import numpy as np

import klfields as kf
from klfields import mesh

print("klfields backends available:", kf.available())

# %% [markdown]
# ## 1. Mesh and covariance
#
# `mesh.interval(a, b, n)` makes a 1D mesh with `n` elements (`n + 1` nodes). `mesh.rectangle` and `mesh.box`
# make 2D and 3D meshes, and `mesh.read` loads gmsh, VTU, XDMF or legacy dolfin files (demo 03).
#
# The covariance is an object: here a squared exponential $C(x, y) = \sigma^2 \exp\!\big(-|x-y|^2 / 2\ell^2\big)$.

# %%
m = mesh.interval(0.0, 1.0, 400)
cov = kf.SquaredExponential(sigma=1.0, length_scale=0.1)
print(m.n_points, "nodes")

# %% [markdown]
# ## 2. Solve for the leading eigenpairs
#
# `kf.solve(mesh, covariance, n_modes)` returns a `KLExpansion`. It picks the method automatically
# (dense LAPACK for small meshes or many modes, block Krylov above ~1000 nodes, matrix-free when the covariance matrix would not fit in memory).

# %%
kl = kf.solve(m, cov, n_modes=20)
print("eigenvalues:", np.round(kl.eigenvalues[:6], 4))
print("method:", kl.info["method"], "| backend:", kl.info["backend"])
print("modes array:", kl.modes.shape, "(nodes x modes)")

# %% [markdown]
# The eigenfunctions are oscillating functions with more zeros as $i$ grows: each mode adds a finer spatial scale.

# %%
x = m.points[:, 0]
fig, ax = plt.subplots(figsize=(8, 3.2))
for i in range(5):
    ax.plot(x, kl.modes[:, i], lw=1.8, label=rf"$\phi_{i + 1}$")
ax.set_xlabel("x")
ax.set_title("first eigenfunctions")
ax.legend(ncol=5, frameon=False)
plt.show()

# %% [markdown]
# ## 3. How many modes do I need?
#
# The eigenvalues decay, and `kl.variance_fraction()` gives the cumulative share of the total variance
# $\sum_{i \le m} \lambda_i / \int_D C(\mathbf{x}, \mathbf{x})\, d\mathbf{x}$. The total comes from the trace of the
# discrete operator, so you do not need to compute every mode to know it.

# %%
vf = kl.variance_fraction()
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.2))
a1.semilogy(np.arange(1, kl.n_modes + 1), kl.eigenvalues, "o-")
a1.set_xlabel("i")
a1.set_title(r"eigenvalues $\lambda_i$")
a2.plot(np.arange(1, kl.n_modes + 1), 100 * vf, "o-")
a2.axhline(95, color="gray", ls="--")
a2.set_xlabel("number of modes m")
a2.set_title("variance captured [%]")
plt.tight_layout()
plt.show()

kl95 = kl.truncate(energy=0.95)  # keep the fewest modes that reach 95 %
print(f"{kl95.n_modes} modes capture {100 * kl95.variance_fraction()[-1]:.1f}% of the variance")

# %% [markdown]
# ## 4. Realizations
#
# `kl.sample(n, rng=seed, mean=...)` draws $\xi \sim \mathcal{N}(0, I)$ and returns an array `(n, n_points)`.
# You can also pass your own germ `xi` (shape `(n, n_modes)`), for example quadrature or Sobol points for
# polynomial chaos or stochastic collocation.

# %%
samples = kl95.sample(5, rng=0, mean=2.0)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(x, samples.T, lw=1.4)
ax.axhline(2.0, color="k", ls="--", lw=1, label="mean")
ax.set_xlabel("x")
ax.set_title(f"5 realizations ({kl95.n_modes} modes)")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# The same thing by hand: a realization is the mean plus the modes weighted by $\sqrt{\lambda_i}\,\xi_i$.
# Adding the terms one at a time shows how the field gains detail.

# %%
rng = np.random.default_rng(1)
xi = rng.standard_normal(kl.n_modes)
terms = np.sqrt(kl.eigenvalues) * xi * kl.modes  # (nodes, modes): column i is sqrt(l_i) xi_i phi_i

fig, ax = plt.subplots(figsize=(8, 3.5))
for mm, c in zip((1, 2, 4, 8, 20), plt.cm.viridis(np.linspace(0, 0.9, 5))):
    ax.plot(x, terms[:, :mm].sum(axis=1), color=c, lw=1.8, label=f"m = {mm}")
ax.set_xlabel("x")
ax.set_title("partial sums of the expansion")
ax.legend(frameon=False, ncol=5)
plt.show()

assert np.allclose(terms.sum(axis=1), kl.sample(xi=xi)[0])  # identical to kl.sample with the same xi

# %% [markdown]
# ## 5. Check: the sample covariance matches $C$
#
# With many samples, the empirical covariance between a point and the rest of the domain should approach
# $C(x_0, \cdot)$ (up to the truncation error).

# %%
big = kl.sample(20000, rng=2)
i0 = np.searchsorted(x, 0.5)
emp = (big * big[:, [i0]]).mean(axis=0)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.plot(x, cov(x[:, None], x[[i0], None])[:, 0], "k", lw=2, label=r"exact $C(x, 0.5)$")
ax.plot(x, emp, "--", lw=2, label="empirical (20 000 samples)")
ax.set_xlabel("x")
ax.legend(frameon=False)
plt.show()

# %% [markdown]
# ## 6. Sampling methods and saving the germs
#
# The germs $\xi$ (the KL coefficients) are drawn with `method="mc"` (default), `"lhs"` (Latin hypercube),
# `"sobol"` or `"halton"` (scrambled quasi-random sequences mapped to normals). Stratified and quasi-random
# germs fill the space more evenly, so statistics converge faster. Below, the variance of the field average
# over the domain is estimated with each method and compared with its exact value,
# $\sum_i \lambda_i \bar{\phi}_i^2$, where $\bar{\phi}_i$ is the domain average of mode $i$.

# %%
w = kl.mass @ np.ones(kl.points.shape[0])          # quadrature weights of the P1 mass matrix
avg = (w @ kl.modes) / w.sum()                     # domain average of each mode
exact = np.sum(kl.eigenvalues * avg**2)
ns = 2 ** np.arange(4, 12)
fig, ax = plt.subplots(figsize=(8, 3.2))
for method in kf.sampling.METHODS:
    err = [np.mean([abs((kl.sample(n, method=method, rng=s) @ w / w.sum()).var() - exact) / exact
                    for s in range(20)]) for n in ns]
    ax.loglog(ns, err, "o-", lw=1.4, label=method)
ax.loglog(ns, 2 * ns**-0.5, "k:", lw=1, label=r"$n^{-1/2}$")
ax.set_xlabel("number of samples")
ax.set_ylabel("relative error of the variance")
ax.legend(frameon=False, ncol=5)
plt.show()

# %% [markdown]
# For a later analysis (sensitivity indices per KL mode, surrogates, re-running one realization), keep the
# germs matched with the realizations: `return_xi=True` returns them, and `kf.save_samples` stores the germs,
# the fields, the eigenvalues, the method and the seed in one `.npz` file. Row `i` of `xi` generated
# realization `i`, so the germs alone rebuild the fields.

# %%
import os
import tempfile

fields, xi = kl.sample(64, method="sobol", rng=0, return_xi=True)
print("fields", fields.shape, " germs", xi.shape)
run = os.path.join(tempfile.mkdtemp(), "run1.npz")
kf.save_samples(run, xi, fields, kl=kl, method="sobol", seed=0)
z = kf.load_samples(run)
print("stored:", sorted(z))
print("germs rebuild the fields:", np.allclose(kl.sample(xi=z["xi"]), fields))
print("realization 10 from its germ:", np.allclose(kl.sample(xi=z["xi"][10])[0], fields[10]))

# %% [markdown]
# ## Save and reload
#
# `kl.save("file.npz")` stores eigenvalues, modes, points and the mass matrix; `KLExpansion.load` reads them back.

# %%
path = os.path.join(tempfile.mkdtemp(), "kl_1d.npz")
kl.save(path)
kl2 = kf.KLExpansion.load(path, cov)
print("reloaded:", kl2.n_modes, "modes, same eigenvalues:", np.allclose(kl2.eigenvalues, kl.eigenvalues))

# %% [markdown]
# **Next:** demo 02 compares covariance models, including your own kernels.
