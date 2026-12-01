# User guide

`harmonic_dipole(I, q)` returns an array of shape `I.shape + q.shape`. `quantum_paths(I, q)` returns each path
separately (`paths.short.d`, `paths.long.d`), for `SaddlePoint` and `Analytic`.

| | `SFA` | `SaddlePoint` | `Analytic` |
|---|---|---|---|
| method | integration in time | saddle points | closed-form phase |
| paths | together | short, long | short, long, returns 1 to 3 |
| units of d | a.u. | a.u. | arbitrary |
| any field | `dipole(t, E)` | no | no |
| cost | grows as λ⁶ | independent of λ | instant |

Every model also has `ionization_potential`, `photon_energy`, `ponderomotive_energy(I)`, `cutoff_energy(I)`,
`cutoff_order(I)` and `cutoff_intensity(q)`, in eV and W/m².

```{toctree}
:maxdepth: 1

sfa
saddle_point
analytic
comparison
```
