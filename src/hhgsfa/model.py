"""Base class of the models."""

import warnings

import numpy as np
from numpy.typing import ArrayLike
from scipy.constants import (
    c as C_0,
    e as E_CHARGE,
    epsilon_0 as EPS_0,
    h as H,
    m_e as M_E,
    physical_constants as _pc,
)

AU_TIME = _pc["atomic unit of time"][0]
AU_EFIELD = _pc["atomic unit of electric field"][0]
HARTREE_EV = _pc["Hartree energy in eV"][0]

IP_AU: dict[str, float] = {
    "He": 0.9036,
    "Ne": 0.7926,
    "Ar": 0.5792,
    "Kr": 0.5145,
    "Xe": 0.4459,
}

PATHS = ("short", "long", "short2", "long2", "short3", "long3")


class QuantumPaths(dict):
    """Results by path name, also as attributes; `d` is their sum."""

    def __getattr__(self, name):
        """Return a path."""
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"no path {name!r}, only {', '.join(self)}") from None

    def __dir__(self):
        """List attributes and paths."""
        return [*super().__dir__(), *self]

    @property
    def d(self) -> np.ndarray:
        """Sum of the path dipoles."""
        return sum(path.d for path in self.values())


class Model:
    """Base of `SFA`, `SaddlePoint` and `Analytic`.

    Parameters
    ----------
    gas : {"He", "Ne", "Ar", "Kr", "Xe"}
    wavelength : float
        Driver wavelength [m].
    """

    def __init__(self, gas: str, wavelength: float):
        if gas not in IP_AU:
            raise ValueError(f"unknown gas {gas!r}, choose one of {', '.join(IP_AU)}")
        self.gas, self.wavelength = gas, float(wavelength)

    def __repr__(self):
        """Return the constructor call."""
        options = "".join(f", {k}={v!r}" for k, v in vars(self).items() if k not in ("gas", "wavelength"))
        return f"{type(self).__name__}({self.gas!r}, {self.wavelength!r}{options})"

    @property
    def ionization_potential(self) -> float:
        """Ip [eV]."""
        return IP_AU[self.gas] * HARTREE_EV

    @property
    def photon_energy(self) -> float:
        """ħω [eV]."""
        return H * C_0 / self.wavelength / E_CHARGE

    def ponderomotive_energy(self, I: ArrayLike) -> np.ndarray:
        """Up [eV] at intensity I [W/m²]."""
        omega = 2 * np.pi * C_0 / self.wavelength
        return E_CHARGE * np.asarray(I, dtype=float) / (2 * EPS_0 * C_0 * M_E * omega**2)

    def cutoff_energy(self, I: ArrayLike) -> np.ndarray:
        """Ip + 3.17 Up [eV] at intensity I [W/m²]."""
        return self.ionization_potential + 3.17 * self.ponderomotive_energy(I)

    def cutoff_order(self, I: ArrayLike) -> np.ndarray:
        """Harmonic order of Ip + 3.17 Up at intensity I [W/m²]."""
        return self.cutoff_energy(I) / self.photon_energy

    def cutoff_intensity(self, q: ArrayLike) -> np.ndarray:
        """Intensity [W/m²] at which q is the cutoff, NaN below threshold."""
        excess = np.asarray(q, dtype=float) * self.photon_energy - self.ionization_potential
        return np.where(excess > 0, excess / (3.17 * self.ponderomotive_energy(1.0)), np.nan)

    def harmonic_dipole(self, I: ArrayLike, q: ArrayLike) -> np.ndarray:
        """Harmonic dipole d_q, the sum of the paths.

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
        paths = self._paths(I, q)
        self._below_threshold(q)
        return paths.d

    def quantum_paths(self, I: ArrayLike, q: ArrayLike) -> QuantumPaths:
        """Harmonic dipole of each path.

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
        paths = self._paths(I, q)
        self._below_threshold(q)
        return paths

    def _paths(self, I, q):
        raise NotImplementedError(
            f"{type(self).__name__} computes every path at once and cannot separate them, SaddlePoint and Analytic can"
        )

    def _below_threshold(self, q, stacklevel=3):
        below = np.asarray(q) * self.photon_energy <= self.ionization_potential
        if below.any():
            warnings.warn(
                f"orders up to {self.ionization_potential / self.photon_energy:.1f} are below the ionization potential "
                f"of {self.gas} at {self.wavelength * 1e9:.0f} nm, their dipole is NaN",
                stacklevel=stacklevel,
            )


def _check_paths(paths, allowed):
    paths = (paths,) if isinstance(paths, str) else tuple(paths)
    unknown = [p for p in paths if p not in allowed]
    if unknown or not paths:
        raise ValueError(f"paths {unknown} not among {', '.join(allowed)}" if unknown else "no path given")
    return paths


def _grid(I, q):
    I, q = np.asarray(I, dtype=float), np.asarray(q, dtype=float)
    return I.reshape(I.shape + (1,) * q.ndim), q
