"""Analytic dipole phase of each quantum path."""

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.constants import c as C_0, e as E_CHARGE, fine_structure as ALPHA_FS, hbar as HBAR, m_e as M_E

from .model import PATHS, Model, QuantumPaths, _check_paths, _grid

# (c_a, c_b, c_up)
_COEFFICIENTS = {
    "short": (0.0, 1.4 / 3.17, 3.17),
    "long": (1.0, -1.2 / 3.17, 3.17),
    "short2": (1.0, 1.0 / 1.54, 1.54),
    "long2": (1.4, -1.0 / 1.54, 1.54),
    "short3": (1.4, 1.10 / 2.40, 2.40),
    "long3": (2.0, -1.10 / 2.40, 2.40),
}


class AnalyticPath(NamedTuple):
    """One path of `Analytic.quantum_paths`.

    Attributes
    ----------
    d : ndarray
        Dipole of the path [arb. u.].
    phase : ndarray
        φ_j [rad], NaN below the cutoff intensity.
    phase_slope : ndarray
        ∂φ_j/∂I [rad m²/W], NaN below the cutoff intensity.
    """

    d: np.ndarray
    phase: np.ndarray
    phase_slope: np.ndarray


class Analytic(Model):
    """Analytic dipole phase φ_j(I) = a_j·I + b_j/I·(qω − Ip/ℏ)² of each path [1, 2].

    d_q = I^(q_eff/2)·Σ_j w_j·exp(iφ_j), each phase frozen below its cutoff intensity. Arbitrary units.

    Parameters
    ----------
    gas : {"He", "Ne", "Ar", "Kr", "Xe"}
    wavelength : float
        Driver wavelength [m].
    paths : tuple of {"short", "long", "short2", "long2", "short3", "long3"}, default ("short", "long")
        Paths computed and summed, of the returns 1 to 3.
    weights : dict of str to float, optional
        Amplitude w_j of each path, default 1.
    q_eff : float, default 4
        Yield exponent, ``|d|² ∝ I^q_eff``.

    References
    ----------
    .. [1] C. Guo et al., J. Phys. B 51, 034006 (2018).
    .. [2] H. Wikmark et al., PNAS 116, 4779 (2019).
    """

    def __init__(
        self,
        gas: str,
        wavelength: float,
        paths: tuple[str, ...] = ("short", "long"),
        weights: dict[str, float] | None = None,
        q_eff: float = 4,
    ):
        super().__init__(gas, wavelength)
        self.paths = _check_paths(paths, PATHS)
        self.weights = dict(weights or {})
        if self.weights:
            _check_paths(self.weights, PATHS)
        self.q_eff = q_eff

    def harmonic_dipole(self, I: ArrayLike, q: ArrayLike) -> np.ndarray:
        """Harmonic dipole d_q [arb. u.], the sum of the paths.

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
        self._below_threshold(q)
        return self._paths(I, q).d

    def quantum_paths(self, I: ArrayLike, q: ArrayLike) -> QuantumPaths:
        """`AnalyticPath` of each path.

        Parameters
        ----------
        I : array_like
            Intensity [W/m²].
        q : array_like
            Harmonic orders.

        Returns
        -------
        QuantumPaths
            Arrays of shape I.shape + q.shape.
        """
        self._below_threshold(q)
        return self._paths(I, q)

    def cutoff_intensity(self, q: ArrayLike, path: str = "short") -> np.ndarray:
        """Intensity [W/m²] at which q is the cutoff of `path`, NaN below threshold."""
        return self._coefficients(np.asarray(q, dtype=float), _check_paths(path, PATHS)[0])[2]

    def _coefficients(self, q, path):
        c_a, c_b, c_up = _COEFFICIENTS[path]
        excess = (q * self.photon_energy - self.ionization_potential) * E_CHARGE
        a = -c_a / (2 * np.pi) * ALPHA_FS * self.wavelength**3 / (M_E * C_0**3)
        b = c_b / 2 * C_0 * M_E / (ALPHA_FS * self.wavelength) * (excess / HBAR) ** 2
        up = self.ponderomotive_energy(1.0) * E_CHARGE
        return a, b, np.where(excess > 0, excess / (c_up * up), np.nan)

    def _paths(self, I, q):
        I, q = _grid(I, q)
        out = QuantumPaths()
        for path in self.paths:
            a, b, I_cut = self._coefficients(q, path)
            with np.errstate(invalid="ignore"):
                above = np.where(I >= I_cut, I, np.nan)
                frozen = np.maximum(I, I_cut)
            d = self.weights.get(path, 1.0) * I ** (self.q_eff / 2) * np.exp(1j * (a * frozen + b / frozen))
            out[path] = AnalyticPath(d, a * above + b / above, a - b / above**2)
        return out
