import numpy as np
import pytest

from hhgsfa import SFA, Analytic, SaddlePoint

LAM = 1030e-9
MODELS = (SFA, SaddlePoint, Analytic)


@pytest.mark.parametrize("Model", MODELS)
def test_same_call_same_shape(Model):
    model = Model("Ar", LAM)
    assert np.shape(model.harmonic_dipole(1.5e18, 21)) == ()
    assert model.harmonic_dipole([1e18, 2e18], [21, 23, 25]).shape == (2, 3)
    assert model.harmonic_dipole([[1e18], [2e18]], 21).shape == (2, 1)


@pytest.mark.parametrize("Model", (SaddlePoint, Analytic))
def test_quantum_paths_add_up_to_harmonic_dipole(Model):
    model = Model("Ar", LAM)
    paths = model.quantum_paths([1e18, 2e18], [21, 25])
    assert list(paths) == ["short", "long"] and paths.short is paths["short"]
    assert all(x.shape == (2, 2) for path in paths.values() for x in path)
    np.testing.assert_allclose(paths.d, paths.short.d + paths.long.d)
    np.testing.assert_allclose(model.harmonic_dipole([1e18, 2e18], [21, 25]), paths.d)


@pytest.mark.parametrize("Model", (SaddlePoint, Analytic))
def test_one_path(Model):
    paths = Model("Ar", LAM, paths=("long",)).quantum_paths(1.5e18, 31)
    assert list(paths) == ["long"] and paths.d == paths.long.d
    with pytest.raises(AttributeError, match="only long"):
        _ = paths.short


def test_sfa_does_not_separate_paths():
    with pytest.raises(NotImplementedError, match="SaddlePoint"):
        SFA("Ar", LAM).quantum_paths(1.5e18, 21)


@pytest.mark.parametrize("Model", (SaddlePoint, Analytic))
def test_below_threshold_warns(Model):
    with pytest.warns(UserWarning, match="below the ionization potential"):
        d = Model("Ar", LAM).harmonic_dipole(1.5e18, [11, 21])
    assert np.isnan(d[0]) and np.isfinite(d[1])


@pytest.mark.parametrize("Model", MODELS)
def test_unknown_gas(Model):
    with pytest.raises(ValueError, match="He, Ne, Ar, Kr, Xe"):
        Model("H", LAM)


@pytest.mark.parametrize(("Model", "path"), [(SaddlePoint, "short2"), (Analytic, "medium")])
def test_unknown_path(Model, path):
    with pytest.raises(ValueError, match="not among"):
        Model("Ar", LAM, paths=("short", path))


@pytest.mark.parametrize("path", ["2", "long2"])
def test_weight_of_a_path_not_computed(path):
    with pytest.raises(ValueError, match="not among"):
        Analytic("Ar", LAM, weights={path: 0.5})


@pytest.mark.parametrize("Model", MODELS)
def test_no_orders(Model):
    assert Model("Ar", LAM).harmonic_dipole([1e18, 2e18], []).shape == (2, 0)


def test_energies():
    model = SFA("Ar", LAM)
    assert np.isclose(model.ionization_potential, 15.76, atol=0.01)
    assert np.isclose(model.photon_energy, 1239.842 / 1030, rtol=1e-6)
    assert np.isclose(model.ponderomotive_energy(1.5e18), 9.337e-14 * 1.5e14 * 1.03**2, rtol=1e-3)
    I = np.array([1e18, 2e18])
    np.testing.assert_allclose(model.cutoff_energy(I), 15.76 + 3.17 * model.ponderomotive_energy(I), rtol=1e-3)
    np.testing.assert_allclose(model.cutoff_order(I) * model.photon_energy, model.cutoff_energy(I))
    np.testing.assert_allclose(model.cutoff_order(model.cutoff_intensity([21, 31])), [21, 31])
    np.testing.assert_allclose(Analytic("Ar", LAM).cutoff_intensity([21, 31]), model.cutoff_intensity([21, 31]))
    assert np.isnan(model.cutoff_intensity(11))


def test_repr():
    assert repr(SaddlePoint("Ar", LAM)) == "SaddlePoint('Ar', 1.03e-06, paths=('short', 'long'), margin=3)"
    assert repr(SFA("Ne", 800e-9, first_return=False)).startswith("SFA('Ne', 8e-07, first_return=False,")
