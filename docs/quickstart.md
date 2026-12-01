# Quickstart

```bash
pip install hhgsfa
pip install "hhgsfa[numba]"  # parallel
```

SI units, energies in eV, intensities in W/m² (`1.5e18` is 1.5 × 10¹⁴ W/cm²). Time convention $e^{-i\omega t}$. Dipoles are complex: plot `np.abs(d) ** 2` or `np.angle(d)`.

One harmonic against intensity:

```python
import matplotlib.pyplot as plt
import numpy as np
from hhgsfa import SFA

model = SFA("Ar", 1030e-9)  # or SaddlePoint, or Analytic: same calls
I = np.linspace(0.8e18, 2.4e18, 200)
d = model.harmonic_dipole(I, 21)
plt.semilogy(I, np.abs(d) ** 2)
```

Harmonic spectrum at one intensity:

```python
q = np.arange(11, 60, 2)
d = model.harmonic_dipole(1.5e18, q)
plt.semilogy(q, np.abs(d) ** 2, "o")
```

`model.harmonic_dipole(I, q)` gives both at once, with shape `(len(I), len(q))`: row `i` is the spectrum at `I[i]`.

Spectrum of a pulse, with `SFA` only:

```python
from scipy.constants import c, epsilon_0
from hhgsfa import spectrum

wavelength, I0, fwhm = 1030e-9, 1.5e18, 30e-15
t = np.arange(-3 * fwhm, 3 * fwhm, wavelength / c / 256)  # uniform, 256 points per cycle
E0 = np.sqrt(2 * I0 / (c * epsilon_0))  # peak field [V/m]
E = E0 * np.exp(-2 * np.log(2) * (t / fwhm) ** 2) * np.cos(2 * np.pi * c / wavelength * t)
D = SFA("Ar", wavelength).dipole(t, E)
eV, S = spectrum(t, D)
plt.semilogy(eV, np.abs(S) ** 2)
```

Short and long paths:

```python
from hhgsfa import SaddlePoint

paths = SaddlePoint("Ar", 1030e-9).quantum_paths(I, 21)
plt.semilogy(I, np.abs(paths.short.d) ** 2, I, np.abs(paths.long.d) ** 2)
```

The three models side by side:

```{eval-rst}
.. plot::

   import matplotlib.pyplot as plt
   import numpy as np

   from hhgsfa import SFA, Analytic, SaddlePoint

   I = np.linspace(0.8e18, 2.4e18, 200)

   fig, ax = plt.subplots()
   for model in (SFA("Ar", 1030e-9), SaddlePoint("Ar", 1030e-9), Analytic("Ar", 1030e-9)):
       d = model.harmonic_dipole(I, 21)
       ax.semilogy(I / 1e18, np.abs(d) / np.abs(d).max(), label=type(model).__name__)
   ax.set(xlabel="intensity [1e14 W/cm²]", ylabel="|d|, normalized", title="H21")
   ax.legend()
   fig.tight_layout()
```
