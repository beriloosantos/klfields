"""Germ sampling methods, return_xi and save/load of germs with the samples."""

import numpy as np
import pytest

import klfields as kf
from klfields import mesh
from klfields.applications.fibers import sample_frame_angles
from klfields.applications.porous_media import lognormal_permeability
from klfields.sampling import METHODS, draw_germs, load_samples, save_samples


@pytest.fixture(scope="module")
def kl():
    m = mesh.rectangle(1.0, 1.0, 12, 12)
    return kf.solve(m, kf.SquaredExponential(sigma=1.0, length_scale=0.3), 6, backend="numpy")


@pytest.mark.parametrize("method", METHODS)
def test_draw_germs_shape_finite_reproducible(method):
    a = draw_germs(64, 5, method, rng=3)
    b = draw_germs(64, 5, method, rng=3)
    c = draw_germs(64, 5, method, rng=4)
    assert a.shape == (64, 5) and np.all(np.isfinite(a))
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("method", METHODS)
def test_draw_germs_are_standard_normal(method):
    xi = draw_germs(4096, 3, method, rng=0)
    np.testing.assert_allclose(xi.mean(axis=0), 0.0, atol=0.06)
    np.testing.assert_allclose(xi.std(axis=0), 1.0, atol=0.05)
    np.testing.assert_allclose(np.corrcoef(xi.T)[np.triu_indices(3, 1)], 0.0, atol=0.06)


def test_lhs_is_stratified():
    """Each of the n equal-probability strata of every coordinate holds one point."""
    from scipy.special import ndtr

    n = 50
    u = ndtr(draw_germs(n, 4, "lhs", rng=1))
    for col in u.T:
        assert np.array_equal(np.sort(np.floor(col * n).astype(int)), np.arange(n))


def test_quasi_random_beats_mc_on_the_mean():
    """For a smooth integrand QMC/LHS errors are far below MC at the same n."""
    f = lambda xi: np.exp(0.3 * xi.sum(axis=1))  # noqa: E731
    exact = np.exp(0.5 * 0.09 * 4)
    err = {m: np.mean([abs(f(draw_germs(256, 4, m, rng=s)).mean() - exact) for s in range(10)])
           for m in METHODS}
    assert err["sobol"] < 0.5 * err["mc"]
    assert err["halton"] < 0.5 * err["mc"]
    assert err["lhs"] < err["mc"]


def test_sobol_warns_for_non_power_of_two():
    with pytest.warns(UserWarning, match="powers of 2"):
        draw_germs(100, 2, "sobol", rng=0)


def test_unknown_method_and_bad_xi(kl):
    with pytest.raises(ValueError, match="unknown sampling method"):
        draw_germs(4, 2, "grid")
    with pytest.raises(ValueError, match="columns"):
        kl.sample(xi=np.zeros((3, kl.n_modes + 1)))


@pytest.mark.parametrize("method", METHODS)
def test_return_xi_regenerates_fields(kl, method):
    fields, xi = kl.sample(16, method=method, rng=7, return_xi=True)
    assert xi.shape == (16, kl.n_modes) and fields.shape == (16, kl.points.shape[0])
    np.testing.assert_allclose(kl.sample(xi=xi), fields)
    np.testing.assert_allclose(kl.sample(xi=xi[5]), fields[5:6])  # one realisation from its germ
    np.testing.assert_allclose(kl.sample(16, method=method, rng=7), fields)  # same seed, same fields


def test_vector_and_permeability_return_xi(kl):
    vkl = kf.vector_kl(kl, np.array([[1.0, 0.3], [0.3, 0.5]]))
    v, xi = vkl.sample(8, method="lhs", rng=2, return_xi=True)
    assert v.shape == (8, kl.points.shape[0], 2) and xi.shape == (8, vkl.n_modes)
    np.testing.assert_allclose(vkl.sample(xi=xi), v)

    K, xi = lognormal_permeability(kl, -12.0, 8, method="sobol", rng=2, return_xi=True)
    np.testing.assert_allclose(np.log10(K), kl.sample(xi=xi, mean=-12.0))


def test_frame_angles_joint_germs(kl):
    ang, xi = sample_frame_angles(kl, axes=("f", "s", "n"), n_samples=32, method="sobol", rng=0,
                                  return_xi=True)
    assert set(xi) == {"f", "s", "n"} and all(x.shape == (32, kl.n_modes) for x in xi.values())
    for ax in ang:
        np.testing.assert_allclose(kl.sample(xi=xi[ax]), ang[ax])
    # one joint Sobol' design across axes: the same as splitting a single draw
    joint = draw_germs(32, 3 * kl.n_modes, "sobol", rng=0)
    np.testing.assert_allclose(np.hstack([xi[a] for a in ("f", "s", "n")]), joint)
    again = sample_frame_angles(kl, axes=("f", "s", "n"), xi=xi)
    for ax in ang:
        np.testing.assert_allclose(again[ax], ang[ax])
    with pytest.raises(ValueError, match="one entry per axis"):
        sample_frame_angles(kl, axes=("f", "s"), xi={"f": xi["f"]})


def test_save_load_roundtrip(kl, tmp_path):
    fields, xi = kl.sample(10, method="halton", rng=11, return_xi=True)
    path = tmp_path / "samples.npz"
    save_samples(path, xi, fields, kl=kl, method="halton", seed=11, note="test run")
    z = load_samples(path)
    np.testing.assert_array_equal(z["xi"], xi)
    np.testing.assert_array_equal(z["fields"], fields)
    np.testing.assert_array_equal(z["eigenvalues"], kl.eigenvalues)
    assert z["method"] == "halton" and z["seed"] == 11 and z["note"] == "test run"
    assert z["klfields_version"] == kf.__version__
    np.testing.assert_allclose(kl.sample(xi=z["xi"]), fields)  # the germs alone rebuild the fields


def test_save_load_dict_germs(kl, tmp_path):
    ang, xi = sample_frame_angles(kl, axes=("s", "n"), n_samples=4, rng=5, return_xi=True)
    path = tmp_path / "angles.npz"
    save_samples(path, xi, ang, method="mc", seed=5)
    z = load_samples(path)
    assert set(z["xi"]) == {"s", "n"} and set(z["fields"]) == {"s", "n"}
    for ax in ("s", "n"):
        np.testing.assert_array_equal(z["xi"][ax], xi[ax])
        np.testing.assert_array_equal(z["fields"][ax], ang[ax])
    save_samples(tmp_path / "xi_only.npz", xi["s"])
    assert set(load_samples(tmp_path / "xi_only.npz")) == {"xi", "klfields_version"}
