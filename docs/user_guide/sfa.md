# SFA

Strong-field approximation [1], integrated in time.

- `dipole(t, E)` gives $D(t)$ for any field on a uniform grid. `spectrum(t, D)` gives its spectrum by FFT, and
  `harmonic(t, D, q, wavelength)` its value exactly at $q\omega$.
- `harmonic_dipole(I, q)` gives $d_q$ in a constant field.

$$
D(t) = 2\,\mathrm{Re}\left\{ i \int_0^{\infty} \mathrm{d}\tau
\left(\frac{\pi}{i\tau/2}\right)^{3/2}
d^*\big(p_s - A(t)\big)\, d\big(p_s - A(t-\tau)\big)\, E(t-\tau)\, e^{-iS(t,\tau)} \right\}
$$

- `first_return=False` keeps every return.
- The time grid must resolve the cutoff; a warning says how many points per cycle.
- With numba, threads are set by `numba.set_num_threads` or `NUMBA_NUM_THREADS`.

Spectrum of a 100 fs pulse at 1.5 × 10¹⁴ W/cm², and the cutoff.

```{eval-rst}
.. plot::

   import matplotlib.pyplot as plt
   import numpy as np
   from scipy.constants import c, epsilon_0

   from hhgsfa import SFA, harmonic, spectrum

   wavelength, I0 = 1030e-9, 1.5e18
   T = wavelength / c
   t = np.arange(-220e-15, 220e-15, T / 128)
   E = np.sqrt(2 * I0 / (c * epsilon_0)) * np.exp(-2 * np.log(2) * (t / 100e-15) ** 2) * np.cos(2 * np.pi * t / T)

   sfa = SFA("Ar", wavelength)
   D = sfa.dipole(t, E)
   eV, S = spectrum(t, D)
   q = np.arange(15, 60, 2)
   H = harmonic(t, D, q, wavelength)

   order = eV / sfa.photon_energy
   P = np.abs(S) ** 2
   top = P[order > 9].max()
   fig, ax = plt.subplots()
   ax.semilogy(order, P, lw=0.6, color="0.5", label="spectrum")
   ax.semilogy(q, np.abs(H) ** 2, "o", ms=3, label="harmonic")
   ax.axvline(sfa.cutoff_order(I0), ls="--", color="k")
   ax.set(xlim=(9, 65), ylim=(1e-5 * top, 5 * top), xlabel="harmonic order", ylabel="intensity [arb. u.]")
   ax.legend(loc="lower left")
   fig.tight_layout()
```

With 10 % of second harmonic.

```{eval-rst}
.. plot::
   :filename-prefix: sfa-two-color

   import matplotlib.pyplot as plt
   import numpy as np
   from scipy.constants import c, epsilon_0

   from hhgsfa import SFA, harmonic

   wavelength, I0 = 1030e-9, 1.5e18
   T = wavelength / c
   w = 2 * np.pi / T
   sfa = SFA("Ar", wavelength)
   t = np.arange(-220e-15, 220e-15, T / 256)  # the higher peak field needs more points per cycle
   envelope = np.sqrt(2 * I0 / (c * epsilon_0)) * np.exp(-2 * np.log(2) * (t / 100e-15) ** 2)
   q = np.arange(11, 41)

   fig, ax = plt.subplots()
   for E, label, style in (
       (envelope * np.cos(w * t), "1030 nm", dict(marker="o", ms=6, color="0.7")),
       (envelope * (np.cos(w * t) + np.sqrt(0.1) * np.cos(2 * w * t)), "1030 nm + 515 nm", dict(marker="o", ms=3)),
   ):
       H = harmonic(t, sfa.dipole(t, E), q, wavelength)
       ax.semilogy(q, np.abs(H) ** 2, ls="none", label=label, **style)
   top = (np.abs(H) ** 2).max()
   ax.set(ylim=(1e-4 * top, 3 * top), xlabel="harmonic order", ylabel="intensity [arb. u.]")
   ax.legend(loc="lower left")
   fig.tight_layout()
```

## References

1. M. Lewenstein et al., Phys. Rev. A **49**, 2117 (1994).
