import numpy as np
import pytest
from scipy.constants import c, e, h, hbar
from scipy.optimize import brentq

from hhgsfa import SFA, Analytic, SaddlePoint, _kernels, saddle

LAM, I0 = 1030e-9, 1.5e18


def ip_up(I, lam=LAM):
    model = SaddlePoint("Ar", lam)
    return model.ionization_potential * e, model.ponderomotive_energy(I) * e


def test_matches_sfa():
    """Error within 0.2 at 1 µm, and falling as 1/λ."""
    rms = []
    for lam, I in ((LAM, I0), (2 * LAM, I0 / 4)):
        ip, up = ip_up(I, lam)
        q = np.arange(1, 4 * (ip + up) / (h * c / lam), 2)
        q = q[q * h * c / lam >= ip + up]
        o = SaddlePoint("Ar", lam).quantum_paths(I, q)
        keep = np.isfinite(o.d)
        err = np.abs(o.d - SFA("Ar", lam).harmonic_dipole(I, q))[keep] / (np.abs(o.short.d) + np.abs(o.long.d))[keep]
        rms.append(np.sqrt(np.mean(err**2)))
        if lam == LAM:
            assert keep.sum() >= 10 and err.max() < 0.2
    assert rms[1] < 0.6 * rms[0]


def test_group_delay():
    q, T = np.linspace(25, 47, 2201), LAM / c
    Omega = 2 * np.pi * c / LAM * q
    for p in SaddlePoint("Ar", LAM).quantum_paths(I0, q).values():
        phi = Omega * p.t_rec - p.S / hbar
        np.testing.assert_allclose(np.gradient(phi, Omega)[1:-1], p.t_rec[1:-1], rtol=0, atol=1e-6 * T)
        delay = np.gradient(np.unwrap(np.angle(p.d)), Omega)
        np.testing.assert_allclose(delay[1:-1], p.t_rec.real[1:-1], rtol=0, atol=0.01 * T)


def classical_times(ke):
    """Guo et al., J. Phys. B 51, 034006 (2018), Eqs. (1)-(2), shifted by π/2."""

    def back(ti):
        f = lambda th: np.sin(th + np.pi / 2) - np.sin(ti + np.pi / 2) - (th - ti) * np.cos(ti + np.pi / 2)
        return brentq(f, ti + 1e-3, 2 * np.pi)

    def gain(ti):
        return 2 * (np.cos(back(ti) + np.pi / 2) - np.cos(ti + np.pi / 2)) ** 2

    born = np.linspace(1e-3, np.pi / 2 - 1e-2, 2000)
    top = born[np.argmax([gain(x) for x in born])]
    short = brentq(lambda x: gain(x) - ke, top, born[-1])
    long = brentq(lambda x: gain(x) - ke, born[0], top)
    return {"short": (short, back(short)), "long": (long, back(long))}


def test_classical_limit():
    classical = classical_times(1.5)
    for lam in (LAM, 2 * LAM, 4 * LAM, 8 * LAM):
        ip, up = ip_up(1e18, lam)
        w = 2 * np.pi * c / lam
        for name, p in SaddlePoint("Ar", lam).quantum_paths(1e18, (ip + 1.5 * up) / (hbar * w)).items():
            gap = np.abs(np.array([p.t_ion.real, p.t_rec.real]) * w - classical[name]) / (2 * np.pi)
            assert gap.max() < 0.05 * ip / up


@pytest.mark.parametrize("q", [27, 37, 47])
def test_phase_slopes_follow_analytic(q):
    dI = 0.005 * I0
    analytic = Analytic("Ar", LAM).quantum_paths(I0, q)
    for name, p in SaddlePoint("Ar", LAM).quantum_paths([I0 - dI, I0 + dI], q).items():
        slope = np.angle(p.d[1] / p.d[0]) / (2 * dI)
        assert abs(slope - analytic[name].phase_slope) < 8e-18


def test_nan():
    q = np.arange(9, 81, 2)
    ip, _ = ip_up(I0)
    above = q * h * c / LAM > ip
    Omega = 2 * np.pi * c / LAM * q
    finite = {}
    for margin in (3, 6):
        with pytest.warns(UserWarning, match="below the ionization potential"):
            o = SaddlePoint("Ar", LAM, margin=margin).quantum_paths(I0, q)
        for p in o.values():
            assert all(np.isnan(x[~above]).all() for x in p)
        finite[margin] = np.isfinite(o.short.d)
        assert (finite[margin] == np.isfinite(o.long.d)).all()
        assert finite[margin][above].tolist() == sorted(finite[margin][above].tolist(), reverse=True)
        phi_short, phi_long = (Omega * p.t_rec - p.S / hbar for p in o.values())
        assert (np.abs(phi_long - phi_short)[finite[margin]] >= margin).all()
    assert finite[3].sum() > finite[6].sum() > 0


@pytest.mark.filterwarnings("error")
def test_stops_at_the_cutoff():
    """At Up = 11600 photons a step of the walk could jump over the cutoff."""
    lam, I = 8 * LAM, 3e18
    ip, up = ip_up(I, lam)
    x = np.linspace(2.5, 3.5, 2001)
    o = SaddlePoint("Ar", lam).quantum_paths(I, (ip + x * up) / (h * c / lam))
    finite = np.isfinite(o.d)
    assert 3.15 < x[finite].max() < 3.17 + 0.32 * ip / up
    assert finite.tolist() == sorted(finite.tolist(), reverse=True)


def test_birth_integral_ends_in_its_valley(monkeypatch):
    model, q = SaddlePoint("Kr", 400e-9), np.arange(5, 40, 2)
    d = model.harmonic_dipole(2e19, q)
    monkeypatch.setattr(saddle, "_LINE", np.linspace(-8, 8, 129))
    np.testing.assert_allclose(model.harmonic_dipole(2e19, q), d, rtol=1e-3)


def test_numba_matches_numpy(monkeypatch):
    if _kernels.njit is None:
        pytest.skip("numba not installed")
    model, q = SaddlePoint("Ar", LAM), np.linspace(15, 61, 101)
    d_numba = model.harmonic_dipole([1e18, I0], q)
    monkeypatch.setattr(_kernels, "njit", None)
    np.testing.assert_allclose(model.harmonic_dipole([1e18, I0], q), d_numba, rtol=1e-12)


@pytest.mark.filterwarnings("error")
def test_zero_and_low_intensities():
    d = SaddlePoint("Ar", LAM).harmonic_dipole([0.0, 1e14, 1e18], 21)
    assert np.isnan(d[0]) and np.isfinite(d[2])


@pytest.mark.parametrize("chunk", [saddle._CHUNK, 50])
def test_intensities_together_as_apart(chunk, monkeypatch):
    monkeypatch.setattr(saddle, "_CHUNK", chunk)
    model, I, q = SaddlePoint("Ar", LAM), np.geomspace(2e17, 3e19, 30), np.arange(15, 61, 2)
    np.testing.assert_allclose(model.harmonic_dipole(I, q), [model.harmonic_dipole(x, q) for x in I], rtol=1e-9)
