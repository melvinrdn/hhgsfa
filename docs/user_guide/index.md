# User guide

```python
model = SaddlePoint("Ar", 1030e-9)  # or SFA, or Analytic
d = model.harmonic_dipole(I, q)  # shape I.shape + q.shape
paths = model.quantum_paths(I, q)  # SaddlePoint and Analytic
paths.short.d
```

| | `SFA` | `SaddlePoint` | `Analytic` |
|---|---|---|---|
| method | integration in time | saddle points | closed-form phase |
| paths | together | short, long | short, long, returns 1 to 3 |
| units of d | a.u. | a.u. | arbitrary |
| any field | `dipole(t, E)` | no | no |
| speed | slowest | 3× faster at 1 µm, 15× at 2 µm | instant |

Every model also has `ionization_potential`, `photon_energy`, `ponderomotive_energy(I)`, `cutoff_energy(I)`,
`cutoff_order(I)` and `cutoff_intensity(q)`, in eV and W/m².

```{toctree}
:maxdepth: 1

sfa
saddle_point
analytic
comparison
```
