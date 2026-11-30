# Comparison

Harmonic 21 Fourier transformed along the intensity: each path is a peak at its phase slope.

```{eval-rst}
.. plot::

   import matplotlib.pyplot as plt
   import numpy as np

   from hhgsfa import SFA, Analytic, SaddlePoint

   I = np.linspace(0.8e18, 2.4e18, 256)
   unit = 1e-18
   n = 4096
   alpha = 2 * np.pi * np.fft.fftshift(np.fft.fftfreq(n, I[1] - I[0])) / unit

   fig, ax = plt.subplots()
   for model in (SFA("Ar", 1030e-9), SaddlePoint("Ar", 1030e-9), Analytic("Ar", 1030e-9)):
       d = model.harmonic_dipole(I, 21)
       F = np.abs(np.fft.fftshift(np.fft.fft(d * np.hanning(len(I)), n)))
       ax.plot(alpha, F / F.max(), label=type(model).__name__)
   for path in Analytic("Ar", 1030e-9).quantum_paths(I.mean(), 21).values():
       ax.axvline(path.phase_slope / unit, color="k", ls=":")
   ax.set(xlim=(-80, 30), xlabel="α [1e-14 rad cm²/W]", ylabel="Fourier transform along the intensity", title="H21")
   ax.legend()
   fig.tight_layout()
```
