# hhgsfa

High-order harmonic generation by a single atom, with three models called the same way.

```python
import numpy as np
from hhgsfa import SFA, Analytic, SaddlePoint

I = np.linspace(0.8e18, 2.4e18, 200)  # W/m²
for model in (SFA("Ar", 1030e-9), SaddlePoint("Ar", 1030e-9), Analytic("Ar", 1030e-9)):
    d = model.harmonic_dipole(I, 21)
```

```{toctree}
:maxdepth: 2
:hidden:

quickstart
user_guide/index
benchmark
api
development
```
