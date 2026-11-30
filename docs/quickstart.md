# Quickstart

```bash
pip install hhgsfa
pip install "hhgsfa[numba]"  # parallel
```

SI units, energies in eV, intensities in W/m² (`1.5e18` is 1.5 × 10¹⁴ W/cm²). Time convention $e^{-i\omega t}$.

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
