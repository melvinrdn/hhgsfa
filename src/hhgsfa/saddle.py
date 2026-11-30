"""Strong-field approximation by the saddle-point method."""

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.constants import c as C_0, epsilon_0 as EPS_0, hbar as HBAR
from scipy.integrate import trapezoid
from scipy.optimize import brentq

from .model import AU_EFIELD, AU_TIME, IP_AU, Model, QuantumPaths, _check_paths, _grid
from .sfa import _integrand

try:
    from numba import njit, prange

    from .sfa import _integrand_nb
except ImportError:
    njit = None


class QuantumOrbit(NamedTuple):
    """One path of `SaddlePoint.quantum_paths`.

    Attributes
    ----------
    d : ndarray
        Dipole of the path [a.u.].
    t_ion, t_rec : ndarray
        Complex ionization and recombination times [s].
    S : ndarray
        Complex action [J s].
    """

    d: np.ndarray
    t_ion: np.ndarray
    t_rec: np.ndarray
    S: np.ndarray


def _field_integrals(tr, ti, E0, w):
    A0 = E0 / w
    s_i, c_i, s_r, c_r = np.sin(w * ti), np.cos(w * ti), np.sin(w * tr), np.cos(w * tr)
    return (
        -A0 * s_i,
        -A0 * s_r,
        A0 / w * (c_r - c_i),
        A0**2 * ((tr - ti) / 2 - (s_r * c_r - s_i * c_i) / (2 * w)),
        E0 * c_i,
        E0 * c_r,
    )


def _newton(tr, ti, k, kappa, E0, w):
    """Solve p − A(t_i) = iκ and p − A(t_r) = −k for (t_r, t_i), NaN where Newton fails."""
    for _ in range(50):
        A_i, A_r, intA, _, E_i, E_r = _field_integrals(tr, ti, E0, w)
        tau = tr - ti
        a, b = intA / tau - A_i, intA / tau - A_r
        j11, j12, j21, j22 = -b / tau, a / tau + E_i, E_r - b / tau, a / tau
        f1, f2 = a - 1j * kappa, b + k
        det = j11 * j22 - j12 * j21
        dtr, dti = (j22 * f1 - j12 * f2) / det, (j11 * f2 - j21 * f1) / det
        tr, ti = tr - dtr, ti - dti
        done = np.abs(dtr) + np.abs(dti) < 1e-12 / w
        if np.all(done | np.isnan(dtr)):
            break
    return np.where(done, tr, np.nan), np.where(done, ti, np.nan)


def _classical_orbits(ke):
    """Phases ωt_r, ωt_i of the classical short and long orbits returning with ke·Up."""

    def back(ti):
        return brentq(lambda th: np.cos(th) - np.cos(ti) + (th - ti) * np.sin(ti), ti + 1e-3, 2 * np.pi)

    def excess(ti):
        return 2 * (np.sin(back(ti)) - np.sin(ti)) ** 2 - ke

    ti = np.array([brentq(excess, 0.3134, np.pi / 2 - 0.01), brentq(excess, 1e-3, 0.3134)])
    return np.array([back(x) for x in ti]), ti


def _action(tr, ti, E0, w, Ip):
    _, _, intA, intAsq, _, _ = _field_integrals(tr, ti, E0, w)
    return Ip * (tr - ti) + 0.5 * (intAsq - intA * intA / (tr - ti))


def _orbit(tr, ti, E0, w, Ip):
    A_i, A_r, intA, intAsq, E_i, _ = _field_integrals(tr, ti, E0, w)
    tau = tr - ti
    g, S = _integrand(intA, intAsq, A_i, A_r, E_i, tau, 1 / tau, Ip, 2 * Ip)
    return (np.pi / (0.5j * tau)) ** 1.5 * 128 / np.pi**2 * (2 * Ip) ** 2.5 * g, S


def _line_numpy(tr, ti, u, E0, w, Ip, S, x):
    g, S_line = _orbit(tr[:, None], ti[:, None] + (x - 0.5j) * u[:, None], E0[:, None], w, Ip)
    return g * np.exp(-1j * (S_line - S[:, None]))


if njit is not None:
    _field_integrals_nb = njit(cache=True, error_model="numpy")(_field_integrals)

    @njit(cache=True, error_model="numpy")
    def _orbit_nb(tr, ti, E0, w, Ip):
        A_i, A_r, intA, intAsq, E_i, _ = _field_integrals_nb(tr, ti, E0, w)
        tau = tr - ti
        g, S = _integrand_nb(intA, intAsq, A_i, A_r, E_i, tau, 1 / tau, Ip, 2 * Ip)
        return (np.pi / (0.5j * tau)) ** 1.5 * 128 / np.pi**2 * (2 * Ip) ** 2.5 * g, S

    @njit(parallel=True, cache=True, error_model="numpy")
    def _line_numba(tr, ti, u, E0, w, Ip, S, x):
        f = np.empty((len(tr), len(x)), np.complex128)
        for n in prange(len(tr)):
            for m in range(len(x)):
                g, S_line = _orbit_nb(tr[n], ti[n] + (x[m] - 0.5j) * u[n], E0[n], w, Ip)
                f[n, m] = g * np.exp(-1j * (S_line - S[n]))
        return f


_STEP = 0.05


def _saddle_phases(K, G, scale, margin):
    """Phases ωt_r, ωt_i of both paths at K = k/A0 and G = κ/A0, followed along K from the classical orbits."""
    K_ref = np.sqrt(3) / 2
    Ip = G**2 / 2

    def gap(z, K):
        phase = (K**2 / 2 + Ip) * z[0] - _action(*z, 1, 1, Ip)
        return np.abs(phase[1] - phase[0]) * scale

    z = np.array(_classical_orbits(1.5), dtype=complex)[..., None, None] + 0 * G
    for s in np.linspace(0, 1, 11)[1:]:
        z = np.array(_newton(*z, K_ref, s * G, 1, 1))

    def walk(end):
        # going up, steps of at most a quarter of the distance to the cutoff, gap ∝ (K_c − K)^1.5
        up = end > K_ref
        grid, zs, gaps, dz = [K_ref], [z], [np.full(G.shape, np.inf)], 0
        while grid[-1] != end:
            h = _STEP
            if up and len(grid) > 2 and np.isfinite(gaps[-1]).any():
                h = np.clip(np.nanmin(0.375 * gaps[-1] * (grid[-1] - grid[-2]) / (gaps[-2] - gaps[-1])), 1e-6, h)
            K_now = min(grid[-1] + h, end) if up else max(grid[-1] - h, end)
            z_new = np.array(_newton(*(zs[-1] + dz * (K_now - grid[-1])), K_now, G, 1, 1))
            dz = (z_new - zs[-1]) / (K_now - grid[-1])
            g = gap(z_new, K_now) if up else np.full(G.shape, np.inf)
            lost = np.isnan(z_new).any(axis=(0, 1)) | (g < margin) | (g > gaps[-1])
            z_new[..., lost], g[lost] = np.nan, np.nan
            grid.append(K_now)
            zs.append(z_new)
            gaps.append(g)
        return np.array(grid), np.concatenate(zs, axis=-1), np.concatenate(gaps, axis=-1)

    (K_down, z_down, gap_down), (K_up, z_up, gap_up) = (
        walk(K_ref + sign * max(np.nanmax(sign * (K - K_ref), initial=0), _STEP)) for sign in (-1, 1)
    )
    grid = np.concatenate([K_down[::-1], K_up[1:]])
    z_grid = np.concatenate([z_down[..., ::-1], z_up[..., 1:]], axis=-1)
    gap_grid = np.concatenate([gap_down[..., ::-1], gap_up[..., 1:]], axis=-1)

    found = np.isfinite(K)
    K = np.where(found, K, K_ref)
    above = K >= K_ref
    base = np.where(above, np.searchsorted(grid, K, "right") - 1, np.searchsorted(grid, K))
    prev = np.where(above, base - 1, base + 1)
    z_base, z_prev = (np.take_along_axis(z_grid, j[None, None], axis=-1) for j in (base, prev))
    z = np.array(_newton(*(z_base + (z_base - z_prev) * ((K - grid[base]) / (grid[base] - grid[prev]))), K, G, 1, 1))
    g = gap(z, K)
    beyond = (g < margin) | (g > np.take_along_axis(gap_grid, base, axis=-1) * (1 + 1e-9))
    z[..., ~found | np.isnan(z).any(axis=(0, 1)) | (above & beyond)] = np.nan
    return z


_LINE = np.linspace(-5, 5, 81)


def _valley(f):
    """Points of each row around its central maximum, up to where it rises again."""
    j = np.arange(f.shape[1])
    top = np.argmax(np.where(np.abs(_LINE) <= 1, f, -1), axis=1)[:, None]
    rise = np.diff(f, axis=1) > 0
    right = np.cumsum(np.pad(rise, ((0, 0), (1, 0))) & (j > top), axis=1) == 0
    left = np.cumsum((np.pad(~rise, ((0, 0), (0, 1))) & (j < top))[:, ::-1], axis=1)[:, ::-1] == 0
    return right & left


def _burst(tr, ti, Omega, E0, w, Ip):
    """Amplitude and action of each orbit: Gaussian in t_rec, numerical along the steepest descent in t_ion."""
    out = np.empty((2, len(tr)), dtype=complex)
    chunk = max(1, 2**20 // len(_LINE))
    for n in range(0, len(tr), chunk):
        tr_, ti_, Omega_, E0_ = (x[n : n + chunk] for x in (tr, ti, Omega, E0))
        A_i, A_r, intA, _, E_i, E_r = _field_integrals(tr_, ti_, E0_, w)
        tau = tr_ - ti_
        a, b = intA / tau - A_i, intA / tau - A_r
        S_rr = b * E_r - b * b / tau
        S_ii = -a * a / tau - a * E_i
        det = S_rr * S_ii - (a * b / tau) ** 2
        u = np.exp(-1j * (np.pi / 4 + np.angle(S_ii) / 2))
        u = np.where(u.real < 0, -u, u) / np.sqrt(np.abs(S_ii))
        S = _action(tr_, ti_, E0_, w, Ip)
        f = (_line_numba if njit is not None else _line_numpy)(tr_, ti_, u, E0_, w, Ip, S, _LINE)
        f[~_valley(np.abs(f))] = 0
        F = trapezoid(f, _LINE) * u
        out[:, n : n + chunk] = 1j * F * np.sqrt(2 * np.pi * S_ii / (1j * det)) * np.exp(1j * (Omega_ * tr_ - S)), S
    return out


class SaddlePoint(Model):
    """Strong-field approximation by the saddle-point method [1], path by path.

    Within about 20 % of `SFA` on the plateau at 1 µm. NaN below threshold and near the cutoff.

    Parameters
    ----------
    gas : {"He", "Ne", "Ar", "Kr", "Xe"}
    wavelength : float
        Driver wavelength [m].
    paths : tuple of {"short", "long"}, default ("short", "long")
        Paths computed and summed.
    margin : float, default 3
        Smallest phase difference between the paths [rad] kept near the cutoff.

    References
    ----------
    .. [1] M. Lewenstein et al., Phys. Rev. A 49, 2117 (1994).
    """

    def __init__(self, gas: str, wavelength: float, paths: tuple[str, ...] = ("short", "long"), margin: float = 3):
        super().__init__(gas, wavelength)
        self.paths = _check_paths(paths, ("short", "long"))
        self.margin = margin

    def harmonic_dipole(self, I: ArrayLike, q: ArrayLike) -> np.ndarray:
        """Harmonic dipole d_q [a.u.], the sum of the paths.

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
        return self._orbits(I, q).d

    def quantum_paths(self, I: ArrayLike, q: ArrayLike) -> QuantumPaths:
        """`QuantumOrbit` of each path.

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
        return self._orbits(I, q)

    def _orbits(self, I, q):
        I, q = _grid(I, q)
        w = 2 * np.pi * C_0 * AU_TIME / self.wavelength
        Ip = IP_AU[self.gas]
        E0 = np.sqrt(2 * I.reshape(-1, 1) / (C_0 * EPS_0)) / AU_EFIELD
        Omega = q.reshape(1, -1) * w
        A0 = E0 / w
        with np.errstate(invalid="ignore", divide="ignore"):
            K = np.sqrt(2 * (Omega - Ip)) / A0
            tr, ti = _saddle_phases(K, np.sqrt(2 * Ip) / A0, A0**2 / w, self.margin) / w
        found = np.isfinite(tr) & np.isfinite(ti)
        Omega, E0 = (np.broadcast_to(x, tr.shape)[found] for x in (Omega, E0))
        a, S = np.full((2,) + tr.shape, np.nan + 0j)
        a[found], S[found] = _burst(tr[found], ti[found], Omega, E0, w, Ip)
        shape = (2,) + np.broadcast_shapes(I.shape, q.shape)
        d, t_ion, t_rec, S = (x.reshape(shape) for x in (w / np.pi * a, ti * AU_TIME, tr * AU_TIME, S * HBAR))
        orbits = {
            "short": QuantumOrbit(d[0], t_ion[0], t_rec[0], S[0]),
            "long": QuantumOrbit(d[1], t_ion[1], t_rec[1], S[1]),
        }
        return QuantumPaths({name: orbits[name] for name in self.paths})
