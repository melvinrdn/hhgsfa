# Benchmark

Against [StrongFieldApproximation.jl](https://github.com/jagot/StrongFieldApproximation.jl) (S. Carlström), on the same
fields, in argon at 1030 nm.

- Every return: same harmonics to 2 × 10⁻⁵ at 128 points per cycle, 10⁻⁷ at 512.
- First return: about 13 % apart, hhgsfa cuts the long excursions smoothly, Julia sharply.
- hhgsfa is 10 to 20 times faster with numpy, about 100 times with numba on one core.

```{image} _static/benchmark/spectra.png
:alt: Spectra of both codes
```

```{image} _static/benchmark/intensity_scan.png
:alt: H17, H21 and H31 against the intensity
```

```{image} _static/benchmark/convergence.png
:alt: Convergence against the points per cycle
```

```{image} _static/benchmark/timing.png
:alt: Run time against the number of time points
```

## Running it

```bash
julia --project=env -e 'using Pkg;
    Pkg.add(url="https://github.com/jagot/StrongFieldApproximation.jl", rev="835080b");
    Pkg.add(["ElectricFields", "Unitful", "UnitfulAtomic", "NPZ"])'
JULIA_PROJECT=env uv run --extra numba --with matplotlib python benchmarks/sfa_jl/run.py
```

```{include} benchmark_results.md
```
