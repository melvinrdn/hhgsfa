# hhgsfa

[![CI](https://github.com/melvinrdn/hhgsfa/actions/workflows/ci.yml/badge.svg)](https://github.com/melvinrdn/hhgsfa/actions/workflows/ci.yml)
[![Docs](https://github.com/melvinrdn/hhgsfa/actions/workflows/docs.yml/badge.svg)](https://melvinrdn.github.io/hhgsfa)

High-order harmonic generation in the strong-field approximation, with three models: integration in time (`SFA`),
saddle points (`SaddlePoint`) and the analytic dipole phase (`Analytic`).

**Documentation:** https://melvinrdn.github.io/hhgsfa

## Install

```bash
pip install hhgsfa
pip install "hhgsfa[numba]"  # parallel
```

## Examples

SI units, intensities in W/m² (`1.5e18` is 1.5 × 10¹⁴ W/cm²). Dipoles are complex: plot `np.abs(d) ** 2` or `np.angle(d)`.

One harmonic against intensity:

```python
import matplotlib.pyplot as plt
import numpy as np
from hhgsfa import SFA

model = SFA("Ar", 1030e-9)  # or SaddlePoint, or Analytic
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
```

Short and long paths:

```python
from hhgsfa import SaddlePoint

paths = SaddlePoint("Ar", 1030e-9).quantum_paths(I, 21)
plt.semilogy(I, np.abs(paths.short.d) ** 2, I, np.abs(paths.long.d) ** 2)
```

## Citation


```bibtex
@software{hhgsfa,
  author  = {Redon, Melvin},
  title   = {hhgsfa: high-order harmonic generation in the strong-field approximation},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/melvinrdn/hhgsfa},
}
```

## License

MIT
