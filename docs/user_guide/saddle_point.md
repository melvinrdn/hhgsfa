# Saddle point

The SFA by the saddle-point method [1], path by path. Within about 20 % of `SFA` from $I_p + U_p$ to the cutoff at
1 µm, worse below. NaN below threshold and within `margin` of the cutoff.

```python
paths = SaddlePoint("Ar", 1030e-9).quantum_paths(I, q)
paths.d  # as SFA.harmonic_dipole
paths.long.d, paths.long.t_ion, paths.long.t_rec, paths.long.S
```

```{eval-rst}
.. plot::

   import matplotlib.pyplot as plt
   import numpy as np
   from scipy.constants import c

   from hhgsfa import SFA, SaddlePoint

   wavelength, I = 1030e-9, 1.5e18
   q = np.linspace(15, 55, 800)
   paths = SaddlePoint("Ar", wavelength).quantum_paths(I, q)
   odd = np.arange(21, 52, 2)
   d = SFA("Ar", wavelength).harmonic_dipole(I, odd)

   fig, ax = plt.subplots(1, 2)
   for name, path in paths.items():
       ax[0].semilogy(q, np.abs(path.d) ** 2, label=name)
       ax[1].plot(q, path.t_rec.real / (wavelength / c), label=name)
   ax[0].semilogy(q, np.abs(paths.d) ** 2, lw=0.6, color="0.5", label="short + long")
   ax[0].semilogy(odd, np.abs(d) ** 2, "o", ms=3, color="k", label="SFA")
   ax[0].set(xlabel="harmonic order", ylabel="|d|² [a.u.]")
   ax[1].set(xlabel="harmonic order", ylabel="recombination time [cycles]")
   ax[0].legend(loc="lower left", fontsize=8)
   ax[1].legend()
   fig.tight_layout()
```

## References

1. M. Lewenstein et al., Phys. Rev. A **49**, 2117 (1994).
