# hhgsfa

High-order harmonic generation in the strong-field approximation, with three models: integration in time (`SFA`),
saddle points (`SaddlePoint`) and the analytic dipole phase (`Analytic`).

```bash
pip install hhgsfa
pip install "hhgsfa[numba]"  # parallel
```

- [Quickstart](quickstart.md): a harmonic against intensity, a spectrum, the short and long paths
- [User guide](user_guide/index.md): each model in detail
- [Benchmark](benchmark.md): against StrongFieldApproximation.jl
- [API reference](api.md)
- [Development](development.md)

```{toctree}
:maxdepth: 2
:hidden:

quickstart
user_guide/index
benchmark
api
development
```
