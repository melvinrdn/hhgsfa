# Analytic

Dipole phase of each path [1, 2], and $d_q = I^{q_\mathrm{eff}/2}\sum_j w_j e^{i\phi_j}$ in arbitrary units.

$$
\phi_j(I) = a_j\, I + \frac{b_j}{I}\left(q\omega - \frac{I_p}{\hbar}\right)^2,\quad
a_j = -c_a\frac{\alpha_\mathrm{fs}\lambda^3}{2\pi m_e c^3},\quad b_j = c_b\frac{m_e c}{2\alpha_\mathrm{fs}\lambda}
$$

| path | $c_a$ | $c_b$ | $c_{up}$ |
|---|---|---|---|
| `"short"` | 0 | 1.4 / 3.17 | 3.17 |
| `"long"` | 1 | −1.2 / 3.17 | 3.17 |
| `"short2"` | 1 | 1.0 / 1.54 | 1.54 |
| `"long2"` | 1.4 | −1.0 / 1.54 | 1.54 |
| `"short3"` | 1.4 | 1.10 / 2.40 | 2.40 |
| `"long3"` | 2 | −1.10 / 2.40 | 2.40 |

A path exists above its cutoff intensity, $q\hbar\omega = I_p + c_{up}U_p$. Below it the phase is NaN, and frozen in
$d$.

```python
model = Analytic("Ar", 1030e-9, paths=("short", "long", "long2"), weights={"long2": 0.3})
paths = model.quantum_paths(I, q)
paths.long.phase, paths.long.phase_slope
```

```{eval-rst}
.. plot::

   import matplotlib.pyplot as plt
   import numpy as np

   from hhgsfa import Analytic

   I = np.linspace(0.05e18, 3e18, 500)

   fig, ax = plt.subplots(1, 2)
   for name, path in Analytic("Ar", 1030e-9).quantum_paths(I, 21).items():
       ax[0].plot(I / 1e18, path.phase, label=name)
       ax[1].plot(I / 1e18, path.phase_slope * 1e4 / 1e-14, label=name)
   ax[0].set(xlabel="intensity [1e14 W/cm²]", ylabel="phase [rad]", title="H21")
   ax[1].set(xlabel="intensity [1e14 W/cm²]", ylabel="slope [1e-14 rad cm²/W]")
   ax[1].legend()
   fig.tight_layout()
```

## References

1. C. Guo et al., J. Phys. B **51**, 034006 (2018).
2. H. Wikmark et al., PNAS **116**, 4779 (2019).
