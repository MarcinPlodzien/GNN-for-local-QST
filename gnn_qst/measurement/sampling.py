"""Measurement settings and sampling of outcome bitstrings.

A *setting* assigns a Pauli basis (0 = X, 1 = Y, 2 = Z) to every qubit. For
each setting the state is rotated into that product basis with the unitaries
:data:`BASIS_CHANGE` and ``shots`` bitstrings are drawn from the Born
probabilities by inverse-CDF sampling. Bit 0 corresponds to the +1 eigenvalue.

Two schemes:

* ``random``: M settings with independently uniform bases (with ``shots = 1``
  this is the randomised Pauli measurement of the classical-shadow protocol of
  Huang, Kueng and Preskill, Nat. Phys. 16, 1050 (2020)).
* ``covering``: random settings are added until, for every listed pair, all 9
  basis combinations have occurred.
"""

from __future__ import annotations

import numpy as np

from gnn_qst.measurement.noise import DeviceNoise
from gnn_qst.quantum.states import apply_1q

_H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
_SDG = np.diag([1, -1j])
#: Basis-change unitaries U_b with U_b^dag Z U_b = sigma_b, for b = X, Y, Z.
BASIS_CHANGE = np.stack([_H, _H @ _SDG, np.eye(2, dtype=complex)])


def random_settings(L: int, n_settings: int, rng: np.random.Generator) -> np.ndarray:
    """Uniformly random Pauli bases, int array of shape (n_settings, L) with values in {0, 1, 2}."""
    return rng.integers(0, 3, size=(n_settings, L), dtype=np.int8)


def covering_settings(
    L: int, pairs: np.ndarray, rng: np.random.Generator, min_settings: int = 9, max_tries: int = 10000
) -> np.ndarray:
    """Random settings, grown one at a time until every pair has seen all 9 basis combinations.

    Parameters
    ----------
    L : int
        Number of qubits.
    pairs : int array, shape (P, 2)
    rng : numpy.random.Generator
    min_settings : int
        Number of random settings to start from.
    max_tries : int
        Maximum number of settings added before giving up.

    Returns
    -------
    int8 array, shape (M, L), with M >= min_settings

    Raises
    ------
    RuntimeError
        If the pairs are not covered after ``max_tries`` additions.
    """
    settings = list(random_settings(L, min_settings, rng))
    for _ in range(max_tries):
        S = np.array(settings)
        seen = np.zeros((len(pairs), 3, 3), dtype=bool)
        for k, (i, j) in enumerate(pairs):
            seen[k, S[:, i], S[:, j]] = True
        if seen.all():
            return S
        settings.append(random_settings(L, 1, rng)[0])
    raise RuntimeError("could not cover all pair bases; increase max_tries")


def sample_bitstrings(
    psi: np.ndarray,
    L: int,
    settings: np.ndarray,
    shots: int,
    rng: np.random.Generator,
    device: DeviceNoise | None = None,
) -> np.ndarray:
    """Sample outcome bits for each setting, including device noise.

    With a device, each qubit's miscalibration unitary is applied before its
    basis change; the depolarising state noise and then the readout noise are
    applied to the sampled bits (see :class:`~gnn_qst.measurement.noise.DeviceNoise`).

    Parameters
    ----------
    psi : array, length ``2**L``, or a state object with ``sample_bits``
        Pure state vector, or e.g. a :class:`gnn_qst.quantum.mps.MPSState`.
    L : int
        Number of qubits.
    settings : int array, shape (M, L)
        Bases in {0, 1, 2}.
    shots : int
        Bitstrings per setting.
    rng : numpy.random.Generator
    device : DeviceNoise or None
        Concrete noise realisation; ``None`` means ideal measurements.

    Returns
    -------
    bits : uint8 array, shape (M, shots, L)
    """
    if not isinstance(psi, np.ndarray):  # state object, e.g. gnn_qst.quantum.mps.MPSState
        bits = psi.sample_bits(settings, shots, rng, None if device is None else device.rotations)
        if device is not None:
            bits = device.apply_state_noise(bits, rng)
            bits = device.apply_readout_noise(bits, rng)
        return bits
    M = len(settings)
    bits = np.empty((M, shots, L), dtype=np.uint8)
    shifts = (L - 1 - np.arange(L))[None, :]
    rot = device.rotations if device is not None else None
    for m, setting in enumerate(settings):
        phi = psi
        for q, b in enumerate(setting):
            U = BASIS_CHANGE[b] if rot is None else BASIS_CHANGE[b] @ rot[q]
            phi = apply_1q(phi, U, q, L)
        cdf = np.cumsum(np.abs(phi) ** 2)
        cdf /= cdf[-1]
        idx = np.searchsorted(cdf, rng.random(shots), side="right")
        idx = np.minimum(idx, 2**L - 1)
        bits[m] = ((idx[:, None] >> shifts) & 1).astype(np.uint8)
    if device is not None:
        bits = device.apply_state_noise(bits, rng)
        bits = device.apply_readout_noise(bits, rng)
    return bits


def calibrate_readout(
    device: DeviceNoise, L: int, shots: int, rng: np.random.Generator, pairs: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulated standard readout calibration.

    Prepares ``|0...0>`` and ``|1...1>`` and measures in the Z basis ``shots``
    times each, subject to the device's readout and crosstalk errors (state
    preparation is taken as ideal).

    Returns
    -------
    p01_hat : array, shape (L,)
        Fraction of 1s read on each qubit when 0 was prepared.
    p10_hat : array, shape (L,)
        Fraction of 0s read when 1 was prepared.
    xt_hat : array, shape (P,)
        Excess joint flip rate ``max(0, P(both flip) - P(i flips) P(j flips))`` of
        each pair in ``pairs`` (default ``device.pairs``), from the ``|0...0>`` runs;
        an estimate of correlated (crosstalk) errors.

    With ``shots <= 0`` all estimates are zero (no calibration available).
    """
    pairs = device.pairs if pairs is None else np.asarray(pairs).reshape(-1, 2)
    P = len(pairs)
    if shots <= 0:
        return np.zeros(L), np.zeros(L), np.zeros(P)
    zeros = device.apply_readout_noise(np.zeros((shots, L), dtype=np.uint8), rng)
    ones = device.apply_readout_noise(np.ones((shots, L), dtype=np.uint8), rng)
    p01 = zeros.mean(0)
    p10 = 1.0 - ones.mean(0)
    if P:
        i, j = pairs[:, 0], pairs[:, 1]
        joint = (zeros[:, i] & zeros[:, j]).mean(0)
        xt = np.clip(joint - p01[i] * p01[j], 0.0, None)
    else:
        xt = np.zeros(0)
    return p01, p10, xt
