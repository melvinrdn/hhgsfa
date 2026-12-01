# Quickstart

SI units, energies in eV, intensities in W/m² (`1.5e18` is 1.5 × 10¹⁴ W/cm²). Time convention $e^{-i\omega t}$.
Dipoles are complex: plot `np.abs(d) ** 2` or `np.angle(d)`.

## One harmonic against intensity

`SFA` and `SaddlePoint` give $d$ in atomic units, `Analytic` in arbitrary units, so each curve is normalized.

```{eval-rst}
.. plot::
   :filename-prefix: quickstart-intensity

   import matplotlib.pyplot as plt
   import numpy as np
   from hhgsfa import SFA, Analytic, SaddlePoint

   I = np.linspace(0.8e18, 2.4e18, 200)
   for model in (SFA("Ar", 1030e-9), SaddlePoint("Ar", 1030e-9), Analytic("Ar", 1030e-9)):
       d = model.harmonic_dipole(I, 21)
       plt.semilogy(I, np.abs(d) ** 2 / np.max(np.abs(d) ** 2), label=type(model).__name__)
   plt.xlabel("intensity [W/m²]")
   plt.ylabel("|d|², normalized")
   plt.legend()
   plt.tight_layout()
```

## Harmonic spectrum at one intensity

```{eval-rst}
.. plot::
   :filename-prefix: quickstart-harmonics

   import matplotlib.pyplot as plt
   import numpy as np
   from hhgsfa import SFA

   q = np.arange(11, 60, 2)
   d = SFA("Ar", 1030e-9).harmonic_dipole(1.5e18, q)
   plt.semilogy(q, np.abs(d) ** 2, "o")
   plt.xlabel("harmonic order")
   plt.ylabel("|d|² [a.u.]")
   plt.tight_layout()
```

With arrays for both, `harmonic_dipole(I, q)` has shape `I.shape + q.shape`: row `i` is the spectrum at `I[i]`.

## Spectrum of a pulse

`SFA` only. The field is given on a uniform time grid.

```{eval-rst}
.. plot::
   :filename-prefix: quickstart-pulse

   import matplotlib.pyplot as plt
   import numpy as np
   from scipy.constants import c, epsilon_0
   from hhgsfa import SFA, spectrum

   wavelength, I0, fwhm = 1030e-9, 1.5e18, 100e-15
   t = np.arange(-2.2 * fwhm, 2.2 * fwhm, wavelength / c / 128)  # uniform, 128 points per cycle
   E0 = np.sqrt(2 * I0 / (c * epsilon_0))  # peak field [V/m]
   E = E0 * np.exp(-2 * np.log(2) * (t / fwhm) ** 2) * np.cos(2 * np.pi * c / wavelength * t)
   model = SFA("Ar", wavelength)
   D = model.dipole(t, E)
   eV, S = spectrum(t, D)
   q = eV / model.photon_energy
   keep = (q > 9) & (q < 65)
   plt.semilogy(q[keep], np.abs(S[keep]) ** 2)
   plt.xlabel("harmonic order")
   plt.ylabel("|S|²")
   plt.tight_layout()
```

## Short and long paths

```{eval-rst}
.. plot::
   :filename-prefix: quickstart-paths

   import matplotlib.pyplot as plt
   import numpy as np
   from hhgsfa import SaddlePoint

   I = np.linspace(0.8e18, 2.4e18, 200)
   paths = SaddlePoint("Ar", 1030e-9).quantum_paths(I, 21)
   plt.semilogy(I, np.abs(paths.short.d) ** 2, label="short")
   plt.semilogy(I, np.abs(paths.long.d) ** 2, label="long")
   plt.xlabel("intensity [W/m²]")
   plt.ylabel("|d|² [a.u.]")
   plt.legend()
   plt.tight_layout()
```
