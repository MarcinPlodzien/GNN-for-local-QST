"""Noise models for local Pauli measurements.

Noise is split into two groups.

State noise (part of the state that is actually present)
    * ``local_depolarizing`` p: every qubit passes through
      ``rho -> (1-p) rho + p I/2``.
    * ``global_depolarizing`` p: ``rho -> (1-p) rho + p I/2^L``.

Measurement noise (part of the apparatus, never part of the state)
    * readout bit flips with per-qubit, asymmetric probabilities
      ``p01 = P(read 1 | 0)`` and ``p10 = P(read 0 | 1)``;
    * crosstalk: on every graph edge, with probability ``crosstalk``, both
      outcome bits of the pair flip together (correlated readout error);
    * basis miscalibration: before the intended basis change, each qubit
      undergoes a small fixed unitary ``exp(-i eps n.sigma / 2)`` with a random
      axis ``n`` and angle ``eps ~ N(0, sigma)``, where ``sigma`` is drawn from
      the ``rotation_error`` range once per device.

Both depolarising channels act on product Pauli measurements in a way that can
be simulated exactly at the level of outcome bits. Local depolarising with
strength p replaces each outcome bit by a uniformly random bit with probability
p, and global depolarising replaces the whole bitstring with probability p.
This avoids density matrices of size ``2**L x 2**L``.

A :class:`NoiseModel` holds parameter *ranges*. :meth:`NoiseModel.sample_device`
draws one concrete :class:`DeviceNoise` (one device calibration), which is then
applied to every shot of one data sample. :data:`NOISE_PRESETS` collects
ready-made models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from gnn_qst.quantum.graphs import QubitGraph
from gnn_qst.quantum.paulis import PAULIS

Range = float | tuple[float, float]


def _draw(r: Range, rng: np.random.Generator, size=None):
    """Draw uniformly from ``r = (lo, hi)``, or return the constant ``r``."""
    if isinstance(r, (tuple, list)):
        return rng.uniform(r[0], r[1], size=size)
    return np.full(size, float(r)) if size is not None else float(r)


def _check_range(name: str, r: Range, upper: float | None = 1.0) -> None:
    """Raise if ``r`` (constant or (lo, hi)) is non-finite, negative, above ``upper`` or reversed."""
    vals = list(r) if isinstance(r, (tuple, list)) else [r]
    if isinstance(r, (tuple, list)) and (len(vals) != 2 or vals[0] > vals[1]):
        raise ValueError(f"{name}: range must be (lo, hi) with lo <= hi, got {r}")
    for v in vals:
        if not np.isfinite(v) or v < 0 or (upper is not None and v > upper):
            bound = f"[0, {upper}]" if upper is not None else "[0, inf)"
            raise ValueError(f"{name}: value {v} outside {bound}")


def smooth_field(graph: QubitGraph, rng: np.random.Generator, n_smooth: int) -> np.ndarray:
    """Spatially correlated numbers in (0, 1), one per qubit, shape (L,).

    Independent standard normals are averaged ``n_smooth`` times with their graph
    neighbours (each step: x_i <- (x_i + sum_neighbours x_j) / (1 + deg_i)),
    re-standardised, and mapped to (0, 1) with the normal CDF. ``n_smooth = 0``
    gives independent uniform numbers. The averaging is a lazy random walk on the
    graph, so the correlation length grows roughly as sqrt(n_smooth) graph steps.
    """
    from scipy.special import ndtr

    x = rng.normal(size=graph.L)
    if n_smooth > 0 and graph.n_pairs:
        A = np.zeros((graph.L, graph.L))
        A[graph.pairs[:, 0], graph.pairs[:, 1]] = 1
        A += A.T
        W = (A + np.eye(graph.L)) / (1 + A.sum(1))[:, None]
        for _ in range(n_smooth):
            x = W @ x
        x = (x - x.mean()) / (x.std() + 1e-12) if graph.L > 1 else x
    return ndtr(x)


def _draw_field(r: Range, u: np.ndarray) -> np.ndarray:
    """Map numbers ``u`` in (0, 1) into range ``r`` (constant ranges give constants)."""
    if isinstance(r, (tuple, list)):
        return r[0] + (r[1] - r[0]) * u
    return np.full(u.shape, float(r))


@dataclass
class NoiseModel:
    """Ranges of noise parameters; each field is a constant or a ``(lo, hi)`` range.

    Attributes
    ----------
    local_depolarizing : state noise, per-qubit depolarising strength
    global_depolarizing : state noise, global depolarising strength
    readout_p01, readout_p10 : measurement noise, per-qubit flip probabilities (drawn per qubit)
    crosstalk : measurement noise, correlated pair-flip probability per edge
    rotation_error : measurement noise, standard deviation (rad) of the basis
        miscalibration angles
    spatial_smoothing : int, 0 draws per-qubit readout errors independently; n > 0 makes
        them spatially correlated on the graph (see :func:`smooth_field`), as for drifts
        that affect neighbouring qubits alike, so that neighbours carry information
        about a qubit's readout error.

    All probabilities must lie in [0, 1] and ``rotation_error`` must be non-negative;
    a ``ValueError`` is raised otherwise.
    """

    local_depolarizing: Range = 0.0
    global_depolarizing: Range = 0.0
    readout_p01: Range = 0.0
    readout_p10: Range = 0.0
    crosstalk: Range = 0.0
    rotation_error: Range = 0.0
    spatial_smoothing: int = 0

    def __post_init__(self):
        for name in ("local_depolarizing", "global_depolarizing", "readout_p01", "readout_p10", "crosstalk"):
            _check_range(name, getattr(self, name), upper=1.0)
        _check_range("rotation_error", self.rotation_error, upper=None)
        if self.spatial_smoothing < 0:
            raise ValueError("spatial_smoothing must be >= 0")

    def sample_device(self, graph: QubitGraph, rng: np.random.Generator) -> "DeviceNoise":
        """Draw one concrete device calibration for ``graph``.

        Scalar strengths (depolarising, crosstalk, rotation-error width) are drawn
        once per device, readout flip probabilities once per qubit. Crosstalk acts
        on the edges of ``graph``.
        """
        L = graph.L
        sigma = _draw(self.rotation_error, rng)
        eps = rng.normal(0.0, sigma, size=L) if sigma > 0 else np.zeros(L)
        axes = rng.normal(size=(L, 3))
        axes /= np.linalg.norm(axes, axis=1, keepdims=True)
        rot = np.stack([_rotation(e, n) for e, n in zip(eps, axes)])
        return DeviceNoise(
            local_depolarizing=float(_draw(self.local_depolarizing, rng)),
            global_depolarizing=float(_draw(self.global_depolarizing, rng)),
            p01=_draw_field(self.readout_p01, smooth_field(graph, rng, self.spatial_smoothing)),
            p10=_draw_field(self.readout_p10, smooth_field(graph, rng, self.spatial_smoothing)),
            crosstalk=float(_draw(self.crosstalk, rng)),
            rotations=rot,
            pairs=graph.pairs.copy(),
        )

    def to_dict(self) -> dict:
        """Plain dict of all fields (for JSON metadata)."""
        return asdict(self)


def _rotation(eps: float, n: np.ndarray) -> np.ndarray:
    """Single-qubit rotation ``exp(-i eps n.sigma / 2)`` about the unit axis ``n``, shape (2, 2)."""
    ns = np.einsum("a,aij->ij", n, PAULIS[1:])
    return np.cos(eps / 2) * np.eye(2) - 1j * np.sin(eps / 2) * ns


@dataclass
class DeviceNoise:
    """One concrete realisation of a :class:`NoiseModel` for a specific graph.

    Attributes
    ----------
    local_depolarizing, global_depolarizing : float
        Depolarising strengths of the state noise.
    p01, p10 : array, shape (L,)
        Readout flip probabilities ``P(read 1 | 0)`` and ``P(read 0 | 1)``.
    crosstalk : float
        Probability of a joint flip of both bits of an edge.
    rotations : complex array, shape (L, 2, 2)
        Basis-miscalibration unitaries.
    pairs : int array, shape (P, 2)
        Edges on which crosstalk acts.
    """

    local_depolarizing: float
    global_depolarizing: float
    p01: np.ndarray
    p10: np.ndarray
    crosstalk: float
    rotations: np.ndarray
    pairs: np.ndarray

    # ------------------------------------------------------------- bit-level noise
    def apply_state_noise(self, bits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply local and global depolarising to outcome bits of shape (..., L)."""
        bits = bits.copy()
        if self.local_depolarizing > 0:
            hit = rng.random(bits.shape) < self.local_depolarizing
            bits[hit] = rng.integers(0, 2, size=hit.sum(), dtype=bits.dtype)
        if self.global_depolarizing > 0:
            hit = rng.random(bits.shape[:-1]) < self.global_depolarizing
            n = int(hit.sum())
            bits[hit] = rng.integers(0, 2, size=(n, bits.shape[-1]), dtype=bits.dtype)
        return bits

    def apply_readout_noise(self, bits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Apply asymmetric readout flips and correlated crosstalk to bits of shape (..., L)."""
        bits = bits.copy()
        u = rng.random(bits.shape)
        flip = np.where(bits == 0, u < self.p01, u < self.p10)
        bits ^= flip.astype(bits.dtype)
        if self.crosstalk > 0 and len(self.pairs):
            hit = rng.random(bits.shape[:-1] + (len(self.pairs),)) < self.crosstalk
            for k, (i, j) in enumerate(self.pairs):
                bits[..., i] ^= hit[..., k].astype(bits.dtype)
                bits[..., j] ^= hit[..., k].astype(bits.dtype)
        return bits

    # ---------------------------------------------------------- exact noisy targets
    def noisy_state_rdm3(self, rho3: np.ndarray) -> np.ndarray:
        """Three-qubit RDMs (..., 8, 8) after the state noise (see :func:`noisy_state_rdm3`)."""
        return noisy_state_rdm3(self.local_depolarizing, self.global_depolarizing, rho3)

    def noisy_state_rdms(self, rho1: np.ndarray, rho2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One- and two-qubit RDMs of the state after the depolarising state noise.

        Local depolarising of strength p scales every Pauli component of weight w
        by ``(1-p)**w``; global depolarising then mixes every marginal with the
        maximally mixed state. Measurement noise does not enter, because it is not
        part of the state.

        Parameters
        ----------
        rho1 : array, shape (..., 2, 2)
            Ideal single-qubit RDMs.
        rho2 : array, shape (..., 4, 4)
            Ideal two-qubit RDMs.

        Returns
        -------
        r1, r2 : arrays of the same shapes as ``rho1`` and ``rho2``
        """
        pl, pg = self.local_depolarizing, self.global_depolarizing
        I2, I4 = np.eye(2) / 2, np.eye(4) / 4
        r1 = (1 - pl) * rho1 + pl * I2
        # two-qubit: apply the local channel on each factor
        r2 = rho2
        if pl > 0:
            r2 = _local_depol_2q(r2, pl)
        r1 = (1 - pg) * r1 + pg * I2
        r2 = (1 - pg) * r2 + pg * I4
        return r1, r2


def noisy_state_rdm3(local_depolarizing: float, global_depolarizing: float, rho3: np.ndarray) -> np.ndarray:
    """Three-qubit RDMs (..., 8, 8) after the state noise, given ideal RDMs.

    Local depolarizing of strength p on every qubit scales each Pauli component of
    weight w by ``(1-p)**w``; global depolarizing then mixes with ``I/8``, in the same
    order as :meth:`DeviceNoise.noisy_state_rdms` (the two channels commute).
    """
    from gnn_qst.quantum.paulis import correlators_from_rho3, rho3_from_correlators

    pl, pg = local_depolarizing, global_depolarizing
    T = correlators_from_rho3(rho3)
    w = (np.arange(4) > 0).astype(int)
    weight = w[:, None, None] + w[None, :, None] + w[None, None, :]
    r3 = rho3_from_correlators(T * (1 - pl) ** weight)
    return (1 - pg) * r3 + pg * np.eye(8) / 8


def _local_depol_2q(rho2: np.ndarray, p: float) -> np.ndarray:
    """Apply ``(1-p) rho + p I/2`` on both qubits of two-qubit matrices (..., 4, 4)."""
    r = rho2.reshape(rho2.shape[:-2] + (2, 2, 2, 2))
    tr_b = np.einsum("...ijkj->...ik", r)  # rho_A
    tr_a = np.einsum("...ijil->...jl", r)  # rho_B
    I2 = np.eye(2) / 2
    out = (
        (1 - p) ** 2 * rho2
        + p * (1 - p) * np.einsum("...ik,jl->...ijkl", tr_b, I2).reshape(rho2.shape)
        + p * (1 - p) * np.einsum("ik,...jl->...ijkl", I2, tr_a).reshape(rho2.shape)
        + p**2 * np.broadcast_to(np.eye(4) / 4, rho2.shape)
    )
    return out


#: Ready-made noise models.
NOISE_PRESETS: dict[str, NoiseModel] = {
    "shot_only": NoiseModel(),
    "readout": NoiseModel(readout_p01=(0.0, 0.03), readout_p10=(0.0, 0.06)),
    "realistic": NoiseModel(
        local_depolarizing=(0.0, 0.05),
        readout_p01=(0.0, 0.03),
        readout_p10=(0.0, 0.06),
        crosstalk=(0.0, 0.01),
        rotation_error=(0.0, 0.05),
    ),
    "correlated": NoiseModel(
        local_depolarizing=(0.0, 0.05),
        readout_p01=(0.0, 0.05),
        readout_p10=(0.0, 0.10),
        crosstalk=(0.0, 0.01),
        rotation_error=(0.0, 0.05),
        spatial_smoothing=3,
    ),
    # as "correlated", but with ideal basis changes (no rotation errors)
    "paper": NoiseModel(
        local_depolarizing=(0.0, 0.05),
        readout_p01=(0.0, 0.05),
        readout_p10=(0.0, 0.10),
        crosstalk=(0.0, 0.01),
        spatial_smoothing=3,
    ),
    "harsh": NoiseModel(
        local_depolarizing=(0.0, 0.1),
        global_depolarizing=(0.0, 0.1),
        readout_p01=(0.0, 0.05),
        readout_p10=(0.0, 0.1),
        crosstalk=(0.0, 0.03),
        rotation_error=(0.0, 0.1),
    ),
}
