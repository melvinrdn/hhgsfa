# hhgsfa

[![CI](https://github.com/melvinrdn/hhgsfa/actions/workflows/ci.yml/badge.svg)](https://github.com/melvinrdn/hhgsfa/actions/workflows/ci.yml)
[![Docs](https://github.com/melvinrdn/hhgsfa/actions/workflows/docs.yml/badge.svg)](https://melvinrdn.github.io/hhgsfa)

High-order harmonic generation by a single atom, with three models: `SFA`, `SaddlePoint` and `Analytic`.

**Documentation:** https://melvinrdn.github.io/hhgsfa

## Install

```bash
pip install hhgsfa
pip install "hhgsfa[numba]"  # parallel
```

## Example

```python
import numpy as np
from hhgsfa import SFA, Analytic, SaddlePoint

I = np.linspace(0.8e18, 2.4e18, 200)  # W/m²
q = np.arange(15, 41, 2)

d = SFA("Ar", 1030e-9).harmonic_dipole(I, q)  # same call for SaddlePoint and Analytic
paths = SaddlePoint("Ar", 1030e-9).quantum_paths(I, q)
paths.long.d, paths.long.t_rec
```

## Citation


```bibtex
@software{hhgsfa,
  author  = {Redon, Melvin},
  title   = {hhgsfa: strong-field approximation and analytic dipole phase for high-order harmonic generation},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/melvinrdn/hhgsfa},
}
```

## License

MIT
