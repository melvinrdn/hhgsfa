"""Numerical kernels, in one module so that numba's cache is rebuilt when any of them changes."""

import numpy as np

try:
    from numba import njit, prange
except ImportError:
    njit = None


def _integrand(dintA, dintAsq, A_birth, A_emit, E_birth, tau, inv_tau, Ip, kappa2):
    p = dintA * inv_tau
    S = Ip * tau + 0.5 * (dintAsq - dintA * p)
    a, b = p - A_birth, p - A_emit
    x = (a * a + kappa2) * (b * b + kappa2)
    return a * b / (x * x * x) * E_birth, S


def _dipole_numpy(A, intA, intAsq, E, tau, inv_tau, weight, Ip, kappa2, D, start):
    k = np.arange(1, len(tau) + 1)
    chunk = max(1, 2**20 // len(tau))
    for i0 in range(start, len(A), chunk):
        i = np.arange(i0, min(i0 + chunk, len(A)))[:, None]
        j = i - k
        born = j >= 0
        j = np.where(born, j, 0)
        g, S = _integrand(intA[i] - intA[j], intAsq[i] - intAsq[j], A[j], A[i], born * E[j], tau, inv_tau, Ip, kappa2)
        D[i[:, 0]] = -2 * np.imag((g * np.exp(-1j * S)) @ weight)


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


def _orbit(tr, ti, E0, w, Ip):
    A_i, A_r, intA, intAsq, E_i, _ = _field_integrals(tr, ti, E0, w)
    tau = tr - ti
    g, S = _integrand(intA, intAsq, A_i, A_r, E_i, tau, 1 / tau, Ip, 2 * Ip)
    return (np.pi / (0.5j * tau)) ** 1.5 * 128 / np.pi**2 * (2 * Ip) ** 2.5 * g, S


def _line_numpy(tr, ti, u, E0, w, Ip, S, x):
    g, S_line = _orbit(tr[:, None], ti[:, None] + (x - 0.5j) * u[:, None], E0[:, None], w, Ip)
    return g * np.exp(-1j * (S_line - S[:, None]))


if njit is not None:
    _integrand_nb = njit(cache=True)(_integrand)
    _field_integrals_nb = njit(cache=True, error_model="numpy")(_field_integrals)

    @njit(parallel=True, cache=True)
    def _dipole_numba(A, intA, intAsq, E, tau, inv_tau, weight, Ip, kappa2, D, start):
        for i in prange(start, len(A)):
            acc = 0.0
            for k in range(min(len(tau), i)):
                j = i - k - 1
                g, S = _integrand_nb(
                    intA[i] - intA[j], intAsq[i] - intAsq[j], A[j], A[i], E[j], tau[k], inv_tau[k], Ip, kappa2
                )
                acc += g * (np.cos(S) * weight[k].imag - np.sin(S) * weight[k].real)
            D[i] = -2 * acc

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
