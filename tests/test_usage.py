"""Sampling at cells/points, pointwise variance, save/load with covariance, resource
warnings, covariance_matrix, write_vtu and the pymoo inverse integration."""

import warnings

import numpy as np
import pytest

import klfields as kf
from klfields import mesh, resources
from klfields.applications.fibers import sample_frame_angles
from klfields.applications.porous_media import lognormal_permeability


@pytest.fixture(scope="module")
def m():
    return mesh.rectangle(1.0, 0.5, 14, 7)


@pytest.fixture(scope="module")
def kl(m):
    return kf.solve(m, kf.SquaredExponential(sigma=0.7, length_scale=0.25), 10, backend="numpy")


# -- where the field is evaluated -------------------------------------------------------------
def test_cells_are_vertex_means(kl, m):
    f, xi = kl.sample(5, rng=0, return_xi=True)
    fc = kl.sample(xi=xi, at="cells")
    assert fc.shape == (5, m.cells.shape[0])
    np.testing.assert_allclose(fc, f[:, m.cells].mean(axis=2))


def test_cells_need_mesh(kl):
    bare = kf.KLExpansion(kl.eigenvalues, kl.modes, kl.points, kl.mass, kl.covariance, kl.total_variance)
    with pytest.raises(ValueError, match="cells"):
        bare.sample(1, at="cells")


def test_points_nystrom_matches_nodes_and_is_cached(kl):
    xi = kf.draw_germs(4, kl.n_modes, rng=1)
    np.testing.assert_allclose(kl.sample(xi=xi, at=kl.points), kl.sample(xi=xi), atol=1e-8)
    pts = np.array([[0.13, 0.21], [0.5, 0.25], [0.91, 0.44]])
    a = kl.sample(xi=xi, at=pts)
    first = kl.modes_at(pts)
    assert kl.modes_at(pts) is first  # cached for the last point set
    assert a.shape == (4, 3)
    # blocked evaluation gives the same values as one block
    np.testing.assert_allclose(kl.evaluate_modes(pts, block_mb=1e-6), kl.evaluate_modes(pts), atol=1e-12)


def test_applications_at_cells(kl, m):
    K, xi = lognormal_permeability(kl, -12.0, 3, rng=2, return_xi=True, at="cells")
    assert K.shape == (3, m.cells.shape[0])
    np.testing.assert_allclose(np.log10(K), kl.sample(xi=xi, mean=-12.0, at="cells"))
    ang = sample_frame_angles(kl, axes=("f", "n"), n_samples=2, rng=3, at="cells")
    assert all(v.shape == (2, m.cells.shape[0]) for v in ang.values())


# -- pointwise variance and rescaling --------------------------------------------------------------
def test_pointwise_variance_and_rescale(kl):
    pv, tv = kl.pointwise_variance(), kl.target_variance()
    assert np.all(pv <= tv + 1e-12) and np.allclose(tv, 0.49)
    xi = kf.draw_germs(20000, kl.n_modes, rng=4)
    np.testing.assert_allclose(kl.sample(xi=xi).var(axis=0), pv, rtol=0.05)
    np.testing.assert_allclose(kl.sample(xi=xi, rescale=True).var(axis=0), tv, rtol=0.05)
    np.testing.assert_allclose(kl.pointwise_variance("cells").shape, (kl.cells.shape[0],))


def test_vector_variance_and_rescale(kl):
    unit = kf.solve(kf.Mesh(kl.points, kl.cells), kf.SquaredExponential(1.0, 0.25), 10, backend="numpy")
    B = np.array([[1.0, 0.4], [0.4, 0.25]])
    vkl = kf.vector_kl(unit, B)
    xi = kf.draw_germs(20000, vkl.n_modes, rng=5)
    np.testing.assert_allclose(vkl.sample(xi=xi).var(axis=0), vkl.pointwise_variance(), rtol=0.06)
    np.testing.assert_allclose(vkl.sample(xi=xi, rescale=True).var(axis=0), vkl.target_variance(), rtol=0.06)
    np.testing.assert_allclose(vkl.target_variance()[0], np.diag(B))
    assert vkl.sample(2, at="cells").shape == (2, kl.cells.shape[0], 2)


# -- save / load ---------------------------------------------------------------------------------
def test_save_load_restores_covariance_and_cells(kl, tmp_path):
    kl.save(tmp_path / "kl.npz")
    back = kf.KLExpansion.load(tmp_path / "kl.npz")
    assert back.covariance == kl.covariance
    np.testing.assert_array_equal(back.cells, kl.cells)
    np.testing.assert_allclose(back.sample(xi=np.ones(kl.n_modes)), kl.sample(xi=np.ones(kl.n_modes)))
    with pytest.warns(UserWarning, match="differs"):
        kf.KLExpansion.load(tmp_path / "kl.npz", kf.SquaredExponential(sigma=2.0, length_scale=0.25))


def test_anisotropic_and_function_covariances(m, tmp_path):
    aniso = kf.solve(m, kf.Matern52(sigma=np.float64(1.5), length_scale=(0.3, 0.1)), 4, backend="numpy")
    aniso.save(tmp_path / "a.npz")
    assert kf.KLExpansion.load(tmp_path / "a.npz").covariance == aniso.covariance
    iso = kf.Isotropic(rho=lambda r: np.exp(-r), length_scale=0.3)
    k2 = kf.solve(m, iso, 4, backend="numpy")
    k2.save(tmp_path / "f.npz")
    with pytest.raises(ValueError, match="Python function"):
        kf.KLExpansion.load(tmp_path / "f.npz")
    assert kf.KLExpansion.load(tmp_path / "f.npz", iso).covariance is iso


def test_old_files_without_covariance(kl, tmp_path):
    np.savez(tmp_path / "old.npz", eigenvalues=kl.eigenvalues, modes=kl.modes, points=kl.points,
             total_variance=kl.total_variance, M_lumped=np.ones(kl.points.shape[0]))
    with pytest.raises(ValueError, match="pass covariance"):
        kf.KLExpansion.load(tmp_path / "old.npz")
    assert kf.KLExpansion.load(tmp_path / "old.npz", kl.covariance).n_modes == kl.n_modes


def test_vector_save_load(kl, tmp_path):
    vkl = kf.vector_kl(kl, np.array([[1.0, 0.2, 0.0], [0.2, 0.5, 0.0], [0.0, 0.0, 0.3]]), n_modes=12)
    vkl.save(tmp_path / "v.npz")
    back = kf.VectorKLExpansion.load(tmp_path / "v.npz")
    assert back.n_modes == 12
    xi = kf.draw_germs(3, 12, rng=6)
    np.testing.assert_allclose(back.sample(xi=xi), vkl.sample(xi=xi))


# -- resource warnings ---------------------------------------------------------------------------
def test_memory_warning_does_not_stop(kl, monkeypatch):
    monkeypatch.setattr(resources, "available_memory", lambda: 1000)
    with pytest.warns(kf.KLFieldsResourceWarning, match="continues"):
        f = kl.sample(50, rng=0)
    assert f.shape == (50, kl.points.shape[0])  # the run continued
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kl.sample(50, rng=0, check_memory=False)  # opt out
    with warnings.catch_warnings():
        warnings.simplefilter("error", kf.KLFieldsResourceWarning)
        with pytest.raises(kf.KLFieldsResourceWarning):
            kl.sample(50, rng=0)  # the user decides to stop
    est = kf.estimate_memory(50, kl.points.shape[0], kl.n_modes)
    assert est["required"] > 0 and not est["fits"]


def test_disk_warning(kl, tmp_path, monkeypatch):
    monkeypatch.setattr(resources, "free_disk", lambda path: 10)
    f, xi = kl.sample(5, rng=0, return_xi=True)
    with pytest.warns(kf.KLFieldsResourceWarning, match="free"):
        kf.save_samples(tmp_path / "s.npz", xi, f)
    assert (tmp_path / "s.npz").exists()


def test_resource_probes_are_sane(tmp_path):
    assert resources.available_memory() is None or resources.available_memory() > 0
    assert resources.free_disk(tmp_path / "missing" / "file.npz") > 0


# -- covariance matrix and VTU ------------------------------------------------------------------
def test_covariance_matrix(kl, m):
    cov = kl.covariance
    Q = kf.covariance_matrix(m, cov)
    np.testing.assert_allclose(Q, cov(m.points, m.points), atol=1e-12)
    pts = np.array([[0.1, 0.1], [0.9, 0.4]])
    for backend in kf.available():
        if backend == "cuda":
            continue
        C = kf.covariance_matrix(m.points, cov, pts, backend=backend)
        np.testing.assert_allclose(C, cov(m.points, pts), atol=1e-12)


def test_write_vtu_cell_and_vector_data(kl, m, tmp_path):
    meshio = pytest.importorskip("meshio")
    vkl = kf.vector_kl(kl, np.eye(2))
    kf.io.write_vtu(tmp_path / "out.vtu", m,
                    point_data={"k": kl.sample(1, rng=0)[0], "u": vkl.sample(1, rng=0)[0]},
                    cell_data={"k_cell": kl.sample(1, rng=0, at="cells")[0]})
    r = meshio.read(tmp_path / "out.vtu")
    assert r.point_data["u"].shape == (m.points.shape[0], 3)  # 2D vectors padded to 3
    assert r.cell_data["k_cell"][0].shape == (m.cells.shape[0],)
    with pytest.raises(ValueError, match="expected"):
        kf.io.write_vtu(tmp_path / "bad.vtu", m, cell_data={"x": np.zeros(3)})


# -- inverse problems with pymoo ---------------------------------------------------------------
@pytest.fixture(scope="module")
def truth(kl):
    xi = np.zeros(kl.n_modes)
    xi[:4] = [1.0, -0.6, 0.4, 0.3]
    return xi, kl.sample(xi=xi)[0]


def test_calibrate_recovers_germs(kl, truth):
    pytest.importorskip("pymoo")
    from klfields.inverse import calibrate

    xi_true, f_true = truth
    res = calibrate(kl, lambda f: np.mean((f - f_true) ** 2), n_modes=4, n_gen=80, seed=1)
    np.testing.assert_allclose(res.xi, xi_true[:4], atol=0.05)
    np.testing.assert_allclose(res.problem.field(res.xi), res.field)


def test_calibrate_vectorized_transform_prior_multiobjective(kl, truth):
    pytest.importorskip("pymoo")
    from klfields.inverse import KLInverseProblem, calibrate

    xi_true, f_true = truth
    K_true = 10.0 ** f_true
    res = calibrate(kl, lambda K: np.mean((np.log10(K) - f_true) ** 2, axis=1), n_modes=4, transform=lambda f: 10 ** f,
                    vectorized=True, prior_weight=1e-4, n_gen=80, seed=2)
    np.testing.assert_allclose(10 ** kl.sample(xi=np.r_[res.xi, np.zeros(6)])[0], K_true, rtol=0.1)

    left = kl.points[:, 0] < 0.5
    two = lambda f: [np.mean((f - f_true)[left] ** 2), np.mean((f - f_true)[~left] ** 2)]  # noqa: E731
    mo = calibrate(kl, two, n_modes=3, n_obj=2, n_gen=30, pop_size=24, seed=3)
    assert mo.F.ndim == 2 and mo.F.shape[1] == 2 and mo.xi.shape[1] == 3

    p = KLInverseProblem(kl, lambda f: 0.0, prior_weight=1.0, bound=2.0)
    out = {}
    p._evaluate(np.ones((2, kl.n_modes)), out)
    np.testing.assert_allclose(out["F"][:, 0], 0.5 * kl.n_modes)
    assert np.all(p.xl == -2.0) and np.all(p.xu == 2.0)
    with pytest.raises(ValueError, match="objectives"):
        KLInverseProblem(kl, lambda f: [1.0, 2.0])._evaluate(np.zeros((1, kl.n_modes)), {})


def test_save_without_cells(kl, tmp_path):
    kl.save(tmp_path / "with.npz")
    kl.save(tmp_path / "without.npz", cells=False)
    back = kf.KLExpansion.load(tmp_path / "without.npz")
    assert back.cells is None
    assert (tmp_path / "without.npz").stat().st_size < (tmp_path / "with.npz").stat().st_size
    np.testing.assert_allclose(back.sample(xi=np.ones(kl.n_modes)), kl.sample(xi=np.ones(kl.n_modes)))
    with pytest.raises(ValueError, match="cells"):
        back.sample(1, at="cells")
    back.cells = kl.cells  # set again after loading
    assert back.sample(1, rng=0, at="cells").shape == (1, kl.cells.shape[0])
    vkl = kf.vector_kl(kl, np.eye(2))
    vkl.save(tmp_path / "v.npz", cells=False)
    assert kf.VectorKLExpansion.load(tmp_path / "v.npz").scalar.cells is None


def _mse(field, target):  # top level: picklable for process pools
    return float(np.mean((field - target) ** 2))


def test_calibrate_parallel_matches_serial(kl, truth):
    pytest.importorskip("pymoo")
    from functools import partial

    from klfields.inverse import KLInverseProblem, calibrate

    misfit = partial(_mse, target=truth[1])  # the data travels with the function to the workers
    kw = dict(n_modes=4, n_gen=15, pop_size=20, seed=4)
    serial = calibrate(kl, misfit, **kw)
    threaded = calibrate(kl, misfit, n_workers=3, threads=True, **kw)
    np.testing.assert_allclose(threaded.xi, serial.xi)
    np.testing.assert_allclose(threaded.F, serial.F)
    procs = calibrate(kl, misfit, n_workers=2, **kw)
    np.testing.assert_allclose(procs.xi, serial.xi)
    calls = []
    runner = lambda f, X: (calls.append(len(X)), [f(x) for x in X])[1]  # noqa: E731
    calibrate(kl, misfit, runner=runner, **kw)
    assert calls and all(c == 20 for c in calls)  # one call per population
    with pytest.raises(ValueError, match="either n_workers or runner"):
        calibrate(kl, misfit, n_workers=2, runner=runner, **kw)
    with pytest.raises(ValueError, match="vectorized"):
        KLInverseProblem(kl, misfit, vectorized=True, runner=runner)
