import numpy as np
import pytest
from scipy.constants import c, e, epsilon_0, h

from hhgsfa import SFA, Analytic, _kernels, harmonic, spectrum

LAM, I0 = 1030e-9, 1.5e18
EV_PHOTON = h * c / LAM / e
MODEL = SFA("Ar", LAM)


def pulse(n=None, per_cycle=128, fwhm=15e-15, span=40e-15):
    t = np.linspace(-span, span, n) if n else np.arange(-span, span, LAM / c / per_cycle)
    return t, np.exp(-2 * np.log(2) * t**2 / fwhm**2) * np.cos(2 * np.pi * c / LAM * t)


def sfa_spectrum(I=I0, **kwargs):
    t, p = pulse(**kwargs)
    return spectrum(t, MODEL.dipole(t, np.sqrt(2 * I / (c * epsilon_0)) * p))


def band(eV, S, lo, hi):
    return np.mean(np.abs(S[(eV > lo) & (eV < hi)]) ** 2)


def test_zero_field_gives_zero_dipole():
    t, _ = pulse()
    assert not MODEL.dipole(t, np.zeros_like(t)).any()


def test_odd_harmonics():
    """Long pulse, so the chirp of the long path does not smear the lines."""
    eV, S = sfa_spectrum(fwhm=100e-15, span=220e-15)
    at = lambda q: np.abs(np.interp(q * EV_PHOTON, eV, S))
    for q in (19, 21, 31, 41):
        assert at(q) > 100 * at(q - 1) and at(q) > 100 * at(q + 1)


def test_cutoff_law():
    cutoff = MODEL.cutoff_energy(I0)
    eV, S = sfa_spectrum(per_cycle=256)
    assert band(eV, S, 25, cutoff - 10) > 1e3 * band(eV, S, cutoff + 15, cutoff + 30)


def test_spectrum_is_harmonic_on_the_fft_grid():
    t, p = pulse()
    eV, S = spectrum(t, p)
    k = np.argmin(np.abs(eV - 17 * EV_PHOTON))
    assert np.isclose(S[k], harmonic(t, p, eV[k] / EV_PHOTON, LAM), rtol=1e-9)


def test_spectrum_axis():
    t, _ = pulse()
    eV, _ = spectrum(t, np.zeros_like(t))
    assert eV[0] == 0 and np.allclose(np.diff(eV), h / (len(t) * (t[1] - t[0])) / e)


@pytest.mark.parametrize("first_return", [True, False])
def test_harmonics_converge(first_return):
    q = np.arange(13, 30, 2)
    S = []
    for n in (1500, 3000):
        t, p = pulse(n=n)
        D = SFA("Ar", LAM, first_return=first_return).dipole(t, np.sqrt(2 * 2e17 / (c * epsilon_0)) * p)
        S.append(harmonic(t, D, q, LAM))
    assert np.abs(S[0] - S[1]).max() < 1e-3 * np.abs(S[1]).max()


def test_numba_matches_numpy(monkeypatch):
    if _kernels.njit is None:
        pytest.skip("numba not installed")
    t, p = pulse()
    E = np.sqrt(2 * I0 / (c * epsilon_0)) * p
    D_numba = MODEL.dipole(t, E)
    monkeypatch.setattr(_kernels, "njit", None)
    np.testing.assert_allclose(D_numba, MODEL.dipole(t, E), rtol=1e-9, atol=1e-12 * np.abs(D_numba).max())


def test_harmonic_dipole_numba_matches_numpy(monkeypatch):
    if _kernels.njit is None:
        pytest.skip("numba not installed")
    d_numba = MODEL.harmonic_dipole(I0, [17, 21, 31])
    monkeypatch.setattr(_kernels, "njit", None)
    np.testing.assert_allclose(MODEL.harmonic_dipole(I0, [17, 21, 31]), d_numba, rtol=1e-9)


def test_harmonic_of_a_harmonic_wave():
    t, sigma = np.linspace(-200e-15, 200e-15, 40001), 20e-15
    D = np.exp(-((t / sigma) ** 2)) * np.cos(2 * np.pi * 17 * c / LAM * t)
    assert np.isclose(harmonic(t, D, 17, LAM), 0.5 * np.sqrt(np.pi) * sigma / np.sqrt(2 * np.pi), rtol=1e-9)


def test_harmonic_time_convention():
    t, sigma, A = np.linspace(-200e-15, 200e-15, 40001), 20e-15, 0.3 - 0.8j
    D = np.real(A * np.exp(-1j * 2 * np.pi * 17 * c / LAM * t)) * np.exp(-((t / sigma) ** 2))
    assert np.isclose(harmonic(t, D, 17, LAM), A * 0.5 * np.sqrt(np.pi) * sigma / np.sqrt(2 * np.pi), rtol=1e-9)


def test_harmonic_shapes():
    t, p = pulse()
    D = np.stack([p, 2 * p])
    assert np.shape(harmonic(t, p, 17, LAM)) == ()
    assert harmonic(t, D, [15, 17, 19], LAM).shape == (2, 3)
    d = harmonic(t, p, 17, LAM)
    np.testing.assert_allclose(harmonic(t, D, 17, LAM), np.array([1, 2]) * d)


def test_nonuniform_grid_raises():
    t, p = pulse()
    t[10] += 1e-18
    with pytest.raises(ValueError, match="uniform"):
        MODEL.dipole(t, p)


def test_harmonic_above_nyquist_raises():
    t, p = pulse(per_cycle=8)
    with pytest.raises(ValueError, match="Nyquist"):
        harmonic(t, p, 17, LAM)


def test_coarse_grid_warns_at_the_call():
    t, p = pulse(per_cycle=48)
    with pytest.warns(UserWarning, match="too coarse") as dipole:
        MODEL.dipole(t, np.sqrt(2 * I0 / (c * epsilon_0)) * p)
    with pytest.warns(UserWarning, match="too coarse") as harmonic_dipole:
        SFA("Ar", LAM, points_per_cycle=48).harmonic_dipole(I0, 21)
    assert {w.filename for w in [*dipole, *harmonic_dipole]} == {__file__}


@pytest.mark.parametrize("extra", [-100, 100])
def test_field_and_grid_of_different_lengths_raise(extra):
    t, p = pulse()
    with pytest.raises(ValueError, match="same shape"):
        MODEL.dipole(t, np.resize(p, len(t) + extra))


@pytest.mark.parametrize("options", [{"ramp": 0}, {"flat": 3, "last": 3}, {"last": 1.5}, {"last": 0}])
def test_invalid_options_raise(options):
    with pytest.raises(ValueError):
        SFA("Ar", LAM, **options)


def test_harmonic_dipole_beyond_the_default_grid():
    assert np.isfinite(MODEL.harmonic_dipole(0.5e18, 71))


def test_harmonic_dipole_is_steady():
    d1 = SFA("Ar", LAM, flat=4, last=1).harmonic_dipole(1.5e18, [17, 21, 31])
    d2 = SFA("Ar", LAM, flat=4, last=2).harmonic_dipole(1.5e18, [17, 21, 31])
    np.testing.assert_allclose(d1, d2, rtol=1e-6)


def test_harmonic_dipole_paths_at_the_analytic_slopes():
    I = np.linspace(0.8e18, 2.4e18, 64)
    d = MODEL.harmonic_dipole(I, 21)
    alpha = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(len(I), I[1] - I[0]))
    F = np.abs(np.fft.fftshift(np.fft.fft(d * np.hanning(len(I)))))
    for path in Analytic("Ar", LAM).quantum_paths(I.mean(), 21).values():
        expected = path.phase_slope
        near = np.abs(alpha - expected) < 8e-18
        assert F[near].max() > 0.3 * F.max()
