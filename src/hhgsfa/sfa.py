"""Strong-field approximation integrated in time, and spectra of a dipole."""

import logging
import warnings

import numpy as np
from numpy.fft import rfft, rfftfreq
from numpy.typing import ArrayLike
from scipy.constants import c as C_0, e as E_CHARGE, epsilon_0 as EPS_0, hbar as HBAR
from scipy.integrate import cumulative_trapezoid

from .model import AU_EFIELD, AU_TIME, HARTREE_EV, IP_AU, Model

try:
    from numba import njit, prange
except ImportError:
    njit = None

logger = logging.getLogger(__name__)


def _integrand(dintA, dintAsq, A_birth, A_emit, E_birth, tau, inv_tau, Ip, kappa2):
    p = dintA * inv_tau
    S = Ip * tau + 0.5 * (dintAsq - dintA * p)
    a, b = p - A_birth, p - A_emit
    x = (a * a + kappa2) * (b * b + kappa2)
    return a * b / (x * x * x) * E_birth, S


def _dipole_numpy(A, intA, intAsq, E, tau, inv_tau, weight, Ip, kappa2, D):
    k = np.arange(1, len(tau) + 1)
    chunk = max(1, 2**20 // len(tau))
    for i0 in range(0, len(A), chunk):
        i = np.arange(i0, min(i0 + chunk, len(A)))[:, None]
        j = i - k
        born = j >= 0
        j = np.where(born, j, 0)
        g, S = _integrand(intA[i] - intA[j], intAsq[i] - intAsq[j], A[j], A[i], born * E[j], tau, inv_tau, Ip, kappa2)
        D[i[:, 0]] = -2 * np.imag((g * np.exp(-1j * S)) @ weight)


if njit is not None:
    _integrand_nb = njit(cache=True)(_integrand)

    @njit(parallel=True, cache=True)
    def _dipole_numba(A, intA, intAsq, E, tau, inv_tau, weight, Ip, kappa2, D):
        for i in prange(len(A)):
            acc = 0.0
            for k in range(min(len(tau), i)):
                j = i - k - 1
                g, S = _integrand_nb(
                    intA[i] - intA[j], intAsq[i] - intAsq[j], A[j], A[i], E[j], tau[k], inv_tau[k], Ip, kappa2
                )
                acc += g * (np.cos(S) * weight[k].imag - np.sin(S) * weight[k].real)
            D[i] = -2 * acc


class SFA(Model):
    """Strong-field approximation [1], integrated in time.

    Parameters
    ----------
    gas : {"He", "Ne", "Ar", "Kr", "Xe"}
    wavelength : float
        Driver wavelength [m].
    first_return : bool, default True
        Keep only the short and long paths of the first return.
    points_per_cycle : int, optional
        Time steps per cycle in `harmonic_dipole`. Default: twice what resolves the cutoff, at least 128.
    ramp : float, default 2
        Field ramp in `harmonic_dipole` [cycles].
    flat : float, optional
        Constant field in `harmonic_dipole` [cycles]. Default: 3, or 20 for every return.
    last : int, default 1
        Cycles over which `harmonic_dipole` is taken.

    References
    ----------
    .. [1] M. Lewenstein et al., Phys. Rev. A 49, 2117 (1994).
    """

    def __init__(
        self,
        gas: str,
        wavelength: float,
        first_return: bool = True,
        points_per_cycle: int | None = None,
        ramp: float = 2,
        flat: float | None = None,
        last: int = 1,
    ):
        super().__init__(gas, wavelength)
        self.first_return = first_return
        self.points_per_cycle = points_per_cycle
        self.ramp = ramp
        self.flat = (3 if first_return else 20) if flat is None else flat
        self.last = last

    def dipole(self, t: np.ndarray, E: np.ndarray) -> np.ndarray:
        """Dipole D(t) [a.u.] driven by any real field.

        Parameters
        ----------
        t : ndarray
            Uniform time grid [s].
        E : ndarray
            Field on t [V/m].
        """
        if not np.allclose(np.diff(t), t[1] - t[0], rtol=1e-6, atol=0):
            raise ValueError("t must be a uniform grid")
        t_au, E_au = t / AU_TIME, E / AU_EFIELD
        dt, T0 = t_au[1] - t_au[0], self.wavelength / C_0 / AU_TIME
        Ip = IP_AU[self.gas]
        kappa2 = 2 * Ip
        cutoff = Ip + 3.17 * np.abs(E_au).max() ** 2 * T0**2 / (16 * np.pi**2)
        if np.pi / dt < cutoff:
            warnings.warn(
                f"t is too coarse to resolve the cutoff ({cutoff * HARTREE_EV:.0f} eV), "
                f"use at least {int(np.ceil(cutoff * T0 / np.pi))} points per cycle",
                stacklevel=2,
            )

        def integral(f, df):
            return cumulative_trapezoid(f, dx=dt, initial=0) - dt**2 / 12 * (df - df[0])

        A = -integral(E_au, np.gradient(E_au, dt, edge_order=2))
        intA = integral(A, -E_au)
        intAsq = integral(A**2, -2 * A * E_au)

        W = int(np.ceil(1.05 * T0 / dt)) if self.first_return else len(t)
        tau = np.arange(1, W + 1) * dt
        weight = (np.pi / (0.5j * tau)) ** 1.5 * dt * 128 / np.pi**2 * kappa2**2.5
        if self.first_return:
            weight *= np.sin(np.pi / 2 * np.clip((1.05 - tau / T0) / 0.1, 0, 1)) ** 2

        D = np.zeros(len(t))
        logger.debug("SFA dipole on %d points, %d births each, %s", len(t), W, "numba" if njit is not None else "numpy")
        kernel = _dipole_numba if njit is not None else _dipole_numpy
        kernel(A, intA, intAsq, E_au, tau, 1 / tau, weight, Ip, kappa2, D)
        return D

    def harmonic_dipole(self, I: ArrayLike, q: ArrayLike) -> np.ndarray:
        """Harmonic dipole d_q [a.u.] in a constant field.

        Parameters
        ----------
        I : array_like
            Intensity [W/m²].
        q : array_like
            Harmonic orders.

        Returns
        -------
        ndarray
            Complex, shape I.shape + q.shape.
        """
        I, q = np.asarray(I, dtype=float), np.asarray(q, dtype=float)
        T0 = self.wavelength / C_0
        omega0 = 2 * np.pi / T0
        d = np.empty(I.shape + q.shape, dtype=complex)
        for k, intensity in np.ndenumerate(I):
            n = self.points_per_cycle or max(128, 2 * int(np.ceil(2 * self.cutoff_order(intensity))))
            t = np.arange(round((self.ramp + self.flat) * n)) * (T0 / n)
            envelope = np.sin(np.pi / 2 * np.clip(t / (self.ramp * T0), 0, 1)) ** 2
            D = self.dipole(t, np.sqrt(2 * intensity / (C_0 * EPS_0)) * envelope * np.cos(omega0 * t))
            w = slice(len(t) - self.last * n, None)
            d[k] = harmonic(t[w], D[w], q, self.wavelength) * np.sqrt(2 * np.pi) / (self.last * T0)
        return d


def spectrum(t: np.ndarray, D: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spectrum (2π)^(−1/2)·∫D(t)·exp(iωt)·dt, by FFT.

    Parameters
    ----------
    t : ndarray
        Uniform time grid [s].
    D : ndarray
        Dipole on t.

    Returns
    -------
    eV : ndarray
        Photon energy [eV].
    S : ndarray
        Complex spectrum.
    """
    omega = 2 * np.pi * rfftfreq(len(t), d=t[1] - t[0])
    S = np.conj(rfft(D)) * np.exp(1j * omega * t[0]) * (t[1] - t[0]) / np.sqrt(2 * np.pi)
    return HBAR * omega / E_CHARGE, S


def harmonic(t: np.ndarray, D: np.ndarray, q: ArrayLike, wavelength: float) -> complex | np.ndarray:
    """Spectrum of a dipole exactly at the harmonics qω.

    Parameters
    ----------
    t : ndarray
        Uniform time grid [s].
    D : ndarray
        Dipole on t, along the last axis.
    q : array_like
        Harmonic orders.
    wavelength : float
        Driver wavelength [m].

    Returns
    -------
    complex or ndarray
        Shape D.shape[:-1] + q.shape.
    """
    q, dt = np.asarray(q), t[1] - t[0]
    eV_q, eV_max = q.max() * HBAR * 2 * np.pi * C_0 / wavelength / E_CHARGE, np.pi * HBAR / dt / E_CHARGE
    if eV_q >= eV_max:
        raise ValueError(f"H{q.max()} ({eV_q:.1f} eV) is above the Nyquist energy of t ({eV_max:.1f} eV)")
    phase = np.exp(2j * np.pi * C_0 / wavelength * q.reshape(-1, 1) * t)
    return np.einsum("...t,qt->...q", D, phase).reshape(np.shape(D)[:-1] + q.shape) * dt / np.sqrt(2 * np.pi)
