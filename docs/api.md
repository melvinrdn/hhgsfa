# API reference

## Models

```{eval-rst}
.. autoclass:: hhgsfa.SFA
   :members: dipole, harmonic_dipole

.. autoclass:: hhgsfa.SaddlePoint

.. autoclass:: hhgsfa.Analytic
   :members: cutoff_intensity
```

## Shared by every model

```{eval-rst}
.. autoclass:: hhgsfa.Model
   :members: harmonic_dipole, quantum_paths, ionization_potential, photon_energy, ponderomotive_energy, cutoff_energy,
      cutoff_order, cutoff_intensity
```

## Results of each path

```{eval-rst}
.. autoclass:: hhgsfa.QuantumPaths

.. autoclass:: hhgsfa.QuantumOrbit

.. autoclass:: hhgsfa.AnalyticPath
```

## Spectrum of a dipole

```{eval-rst}
.. autofunction:: hhgsfa.spectrum

.. autofunction:: hhgsfa.harmonic
```
