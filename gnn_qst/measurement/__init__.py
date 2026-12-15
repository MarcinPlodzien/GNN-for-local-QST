"""Simulation and estimation of local Pauli measurements.

Submodules
----------
sampling    Measurement settings (product Pauli bases) and sampling of outcome bitstrings.
noise       State noise (depolarising) and measurement noise (readout, crosstalk,
            basis miscalibration) acting on outcome bits.
estimators  Conditional-mean estimates of one-, two- and three-body Pauli correlators,
            linear-inversion RDMs, projection onto density matrices and
            readout-error mitigation.

Typical use: ``settings = sampling.random_settings(...)``, ``bits =
sampling.sample_bitstrings(psi, L, settings, shots, rng, device)``, then
``estimate_local(bits, settings, pairs)`` and ``projected_li_rdms(...)``.
"""

from gnn_qst.measurement import estimators, noise, sampling
from gnn_qst.measurement.estimators import LocalEstimates, estimate_local, projected_li_rdms
from gnn_qst.measurement.noise import NOISE_PRESETS, DeviceNoise, NoiseModel

__all__ = [
    "estimators",
    "noise",
    "sampling",
    "LocalEstimates",
    "estimate_local",
    "projected_li_rdms",
    "NOISE_PRESETS",
    "DeviceNoise",
    "NoiseModel",
]
