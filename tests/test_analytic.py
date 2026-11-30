import numpy as np
import pytest
from scipy.constants import c, e, epsilon_0, fine_structure, hbar, m_e

from hhgsfa import PATHS, Analytic

LAM, Q = 1030e-9, 17
OMEGA = 2 * np.pi * c / LAM
IP = 0.5792 * 27.211386 * e
C_UP = {"short": 3.17, "long": 3.17, "short2": 1.54, "long2": 1.54, "short3": 2.40, "long3": 2.40}
MODEL = Analytic("Ar", LAM, paths=PATHS)


@pytest.mark.parametrize("path", PATHS)
def test_cutoff_energy(path):
    I = MODEL.cutoff_intensity(Q, path)
    up = e**2 * I / (2 * epsilon_0 * c * m_e * OMEGA**2)
    assert np.isclose(Q * hbar * OMEGA, IP + C_UP[path] * up, rtol=1e-6)


@pytest.mark.parametrize("path", PATHS)
def test_nan_below_cutoff_only(path):
    I_cut = MODEL.cutoff_intensity(Q, path)
    I = np.linspace(0, 3 * I_cut, 301)
    phase = MODEL.quantum_paths(I, Q)[path].phase
    assert np.isnan(phase[I < I_cut]).all() and np.isfinite(phase[I >= I_cut]).all()


@pytest.mark.parametrize("path", PATHS)
def test_phase_slope_matches_finite_differences(path):
    I = np.linspace(1.05, 3, 20001) * MODEL.cutoff_intensity(Q, path)
    p = MODEL.quantum_paths(I, Q)[path]
    np.testing.assert_allclose(p.phase_slope[1:-1], np.gradient(p.phase, I)[1:-1], rtol=1e-5)


def test_long_path_alpha_at_high_intensity():
    alpha = -fine_structure * LAM**3 / (2 * np.pi * m_e * c**3)
    assert np.isclose(MODEL.quantum_paths(1e22, Q).long.phase_slope, alpha, rtol=1e-3)


def test_below_threshold_gives_nan():
    with pytest.warns(UserWarning, match="below the ionization potential"):
        paths = MODEL.quantum_paths([1e18], 13)
    assert all(np.isnan(x).all() for path in paths.values() for x in path)
    assert np.isnan(MODEL.cutoff_intensity(13))


def test_amplitude_and_frozen_phase():
    model = Analytic("Ar", LAM, paths=("long",), q_eff=4)
    I_cut = model.cutoff_intensity(Q, "long")
    I = np.linspace(0.1, 3, 50) * I_cut
    d = model.harmonic_dipole(I, Q)
    np.testing.assert_allclose(np.abs(d), I**2, rtol=1e-12)
    below = I < I_cut
    np.testing.assert_allclose(np.angle(d[below] / model.harmonic_dipole(I_cut, Q)), 0, atol=1e-12)


def test_weights():
    I = np.linspace(1, 3, 10) * 1e18
    d = Analytic("Ar", LAM, weights={"long": 0.3}).harmonic_dipole(I, Q)
    paths = Analytic("Ar", LAM).quantum_paths(I, Q)
    np.testing.assert_allclose(d, paths.short.d + 0.3 * paths.long.d, rtol=1e-12)


def test_orders_as_an_array():
    I, q = np.linspace(1, 3, 10) * 1e18, np.array([17, 21, 25])
    d = MODEL.harmonic_dipole(I, q)
    for k in range(len(q)):
        np.testing.assert_allclose(d[:, k], MODEL.harmonic_dipole(I, q[k]), rtol=1e-12)
