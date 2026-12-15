"""Dataset generation, storage and batching.

One *sample* is one experiment: a state is drawn from an ensemble, a device
calibration is drawn from the noise model, local Pauli measurements (and,
optionally, a readout-calibration run) are simulated, and the resulting
features are stored together with the exact target RDMs, two baselines and
the full measurement record.

All samples of one :class:`GraphDataset` share the same :class:`QubitGraph`,
so they can be stacked into dense arrays and batched without padding. Datasets
of different sizes L are kept as separate objects.

Usage::

    ds = generate_dataset(chain(8), get_sampler("generic"), 1000,
                          MeasurementConfig(n_settings=200, shots=50),
                          NOISE_PRESETS["readout"], seed=0)
    train, val = ds.split(0.9)
    ds.save("data.npz"); ds = GraphDataset.load("data.npz")

Target convention
-----------------
``target="state"`` (default)
    RDMs of the state that is actually present, i.e. after depolarising state
    noise. The network must remove shot noise and *measurement* errors:
    tomography in the strict sense.
``target="ideal"``
    RDMs of the noiseless state. The network must also undo decoherence; this
    is the setting of Macarone Palmieri et al., Phys. Rev. Research 6, 033248 (2024)
    (error mitigation rather than tomography).

Baselines stored per sample
---------------------------
``raw``  projected linear inversion of the measured data.
``rem``  the same after standard readout-error mitigation with a simulated
         calibration run (equal to ``raw`` if ``calibration_shots = 0``, the
         default). The network inputs never contain calibration data.

Provenance
----------
Every dataset records its full configuration and a ``dataset_id`` (hash of the
configuration), and every sample has a content fingerprint, so that overlap
between training and evaluation data can be detected.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator

import numpy as np

from gnn_qst.data.features import (
    EDGE_DIM,
    NODE_DIM,
    TRIPLE_DIM,
    edge_features,
    node_features,
    triple_features,
)
from gnn_qst.measurement.estimators import (
    estimate_local,
    estimate_triples,
    linear_inversion_rdm3,
    linear_inversion_rdms,
    project_to_physical,
    readout_mitigated,
    readout_mitigated_triples,
)
from gnn_qst.measurement.noise import NoiseModel
from gnn_qst.measurement.sampling import (
    calibrate_readout,
    covering_settings,
    random_settings,
    sample_bitstrings,
)
from gnn_qst.quantum.graphs import QubitGraph, all_triples
from gnn_qst.quantum.states import local_rdms, triple_rdms


@dataclass
class MeasurementConfig:
    """How each state is measured.

    Attributes
    ----------
    n_settings : number of product-basis settings M. For ``scheme="covering"`` this is
        a *minimum*: settings are added until every pair has seen all 9 basis
        combinations, so the realised budget varies per sample. The realised number of
        shots is stored per sample in ``GraphDataset.shots_used``.
    shots : shots per setting S (nominal total M * S)
    scheme : ``"random"`` (fixed budget, uniform random bases) or ``"covering"``
    calibration_shots : shots for each of the two readout-calibration circuits
        (|0...0> and |1...1>) used only for the optional ``rem`` reference; 0 (default)
        disables it. The network's inputs never contain calibration data.
    """

    n_settings: int = 200
    shots: int = 50
    scheme: str = "random"
    calibration_shots: int = 0

    def __post_init__(self):
        if self.n_settings < 1 or self.shots < 1:
            raise ValueError("n_settings and shots must be >= 1")
        if self.scheme not in ("random", "covering"):
            raise ValueError(f"unknown scheme {self.scheme!r}")
        if self.calibration_shots < 0:
            raise ValueError("calibration_shots must be >= 0")


#: Names of the per-sample arrays of a GraphDataset, in constructor order.
_ARRAYS = (
    "node_x",
    "edge_x",
    "rho1_target",
    "rho2_target",
    "rho1_raw",
    "rho2_raw",
    "rho1_rem",
    "rho2_rem",
    "rho1_ideal",
    "rho2_ideal",
    "shots_used",
    "triple_x",
    "rho3_target",
    "rho3_raw",
    "rho3_rem",
    "rho3_ideal",
    "settings",
    "bits_packed",
    "device_p01",
    "device_p10",
    "device_crosstalk",
    "device_depolarizing",
)

#: Per-sample shape and dtype of empty placeholders for arrays missing from a file
#: (triple data, measurement record, device parameters); used by :meth:`GraphDataset.load`.
_EMPTY_TRIPLE = {
    "triple_x": ((0, TRIPLE_DIM), np.float32),
    "rho3_target": ((0, 8, 8), np.complex64),
    "rho3_raw": ((0, 8, 8), np.complex64),
    "rho3_rem": ((0, 8, 8), np.complex64),
    "rho3_ideal": ((0, 8, 8), np.complex64),
    "settings": ((0, 0), np.int8),
    "bits_packed": ((0,), np.uint8),
    "device_p01": ((0,), np.float32),
    "device_p10": ((0,), np.float32),
    "device_crosstalk": ((), np.float32),
    "device_depolarizing": ((), np.float32),
}


@dataclass
class GraphDataset:
    """Stacked samples on one fixed graph.

    Array shapes (N samples, L qubits, P pairs, E = 2P directed edges)::

        node_x       (N, L, NODE_DIM)  float32
        edge_x       (N, E, EDGE_DIM)  float32
        rho1_target  (N, L, 2, 2)      complex64
        rho2_target  (N, P, 4, 4)      complex64
        rho1_raw     (N, L, 2, 2)      complex64   projected-LI baseline
        rho2_raw     (N, P, 4, 4)      complex64
        rho1_rem     (N, L, 2, 2)      complex64   readout-mitigated projected-LI baseline
        rho2_rem     (N, P, 4, 4)      complex64
        rho1_ideal   (N, L, 2, 2)      complex64   noiseless state (for analysis)
        rho2_ideal   (N, P, 4, 4)      complex64
        shots_used   (N,)              int64       realised number of measurement shots
        triple_x     (N, 6T, TRIPLE_DIM) float32   oriented-triple features, six orientations (T = 0 without triples)
        rho3_target  (N, T, 8, 8)      complex64   three-qubit RDMs of the triples (same four kinds)
        rho3_raw, rho3_rem, rho3_ideal (N, T, 8, 8)
        settings     (N, M, L)         int8        measured Pauli basis of every qubit (0 = x, 1 = y, 2 = z;
                                                   -1 pads samples with fewer settings)
        bits_packed  (N, B)            uint8       all outcome bits, np.packbits of the (M, S, L) array
                                                   (see :meth:`measurement_record`)
        device_p01, device_p10 (N, L)  float32     readout flip probabilities of the simulated device
        device_crosstalk, device_depolarizing (N,) float32   crosstalk and local depolarising
                                                   strength of the device

    The ``device_*`` arrays are kept for analysis only and are never network input.

    ``graph`` fixes the reconstructed pairs. ``device_graph`` (optional) is the
    coupling graph of the simulated device, on which crosstalk and spatially
    correlated readout errors act; ``None`` means it coincides with ``graph``.
    Reconstructing all pairs of a chain device, for instance, uses
    ``graph = complete(L)`` and ``device_graph = chain(L)``. ``triples`` (T, 3) lists
    the qubit triples ``a < b < c`` whose three-qubit RDMs are reconstructed (empty if none).
    ``meta`` holds the generating configuration (see :func:`generate_dataset`).
    """

    graph: QubitGraph
    node_x: np.ndarray
    edge_x: np.ndarray
    rho1_target: np.ndarray
    rho2_target: np.ndarray
    rho1_raw: np.ndarray
    rho2_raw: np.ndarray
    rho1_rem: np.ndarray
    rho2_rem: np.ndarray
    rho1_ideal: np.ndarray
    rho2_ideal: np.ndarray
    shots_used: np.ndarray
    triple_x: np.ndarray
    rho3_target: np.ndarray
    rho3_raw: np.ndarray
    rho3_rem: np.ndarray
    rho3_ideal: np.ndarray
    settings: np.ndarray
    bits_packed: np.ndarray
    device_p01: np.ndarray
    device_p10: np.ndarray
    device_crosstalk: np.ndarray
    device_depolarizing: np.ndarray
    meta: dict = field(default_factory=dict)
    device_graph: QubitGraph | None = None
    triples: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int32))

    def __len__(self) -> int:
        return self.node_x.shape[0]

    @property
    def L(self) -> int:
        """Number of qubits."""
        return self.graph.L

    def measurement_record(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Settings (M, L) and outcome bits (M, S, L) of sample ``k``, as recorded in the experiment.

        Padding rows of ``settings`` are dropped. Requires ``meta["measurement"]["shots"]``.
        """
        if self.settings.shape[1] == 0:
            raise ValueError("this dataset was written without the measurement record")
        if "measurement" not in self.meta:
            raise ValueError(
                "the shots per setting are unknown: the parts of this dataset used different "
                "measurement configurations"
            )
        settings = self.settings[k]
        settings = settings[(settings >= 0).all(axis=1)]
        M, L, S = len(settings), self.L, int(self.meta["measurement"]["shots"])
        bits = np.unpackbits(self.bits_packed[k])[: M * S * L].reshape(M, S, L)
        return settings, bits

    @property
    def message_mask(self) -> np.ndarray:
        """(E,) float32: 1 for directed edges whose pair is a device coupling, else 0.

        All ones when ``device_graph`` is ``None``.
        """
        E = 2 * self.graph.n_pairs
        if self.device_graph is None:
            return np.ones(E, np.float32)
        device = {tuple(sorted(p)) for p in self.device_graph.pairs.tolist()}
        fwd = np.array([tuple(p) in device for p in self.graph.pairs.tolist()], np.float32)
        return np.concatenate([fwd, fwd])

    @property
    def dataset_id(self) -> str:
        """Short hash identifying the configuration that generated the dataset."""
        return self.meta.get("dataset_id", "unknown")

    def subset(self, idx) -> "GraphDataset":
        """Dataset restricted to sample indices ``idx`` (a scalar index keeps the sample axis)."""
        idx = np.atleast_1d(np.asarray(idx))
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        meta = dict(self.meta)
        meta["n_samples"] = int(len(idx))
        meta["parent_id"] = self.dataset_id
        meta["dataset_id"] = _hash({"parent": self.dataset_id, "idx": idx.tolist()})
        arrays = (getattr(self, a)[idx] for a in _ARRAYS)
        return GraphDataset(
            self.graph, *arrays, meta=meta, device_graph=self.device_graph, triples=self.triples
        )

    def split(self, frac: float, seed: int = 0) -> tuple["GraphDataset", "GraphDataset"]:
        """Random split into two non-empty datasets with ``frac`` of the samples in the first."""
        if not 0 < frac < 1:
            raise ValueError("frac must lie strictly between 0 and 1")
        perm = np.random.default_rng(seed).permutation(len(self))
        k = int(round(frac * len(self)))
        if k == 0 or k == len(self):
            raise ValueError(f"split of {len(self)} samples at {frac} leaves one side empty")
        return self.subset(perm[:k]), self.subset(perm[k:])

    def fingerprints(self) -> np.ndarray:
        """Content hash of every sample (from its measured features), shape (N,) of str."""
        return np.array(
            [
                hashlib.sha1(self.node_x[k].tobytes() + self.edge_x[k].tobytes()).hexdigest()
                for k in range(len(self))
            ]
        )

    # -------------------------------------------------------------------- storage
    def save(self, path: str | Path) -> None:
        """Save as a compressed ``.npz`` file (graph and metadata included)."""
        np.savez_compressed(
            path,
            graph_L=self.graph.L,
            graph_edges=self.graph.pairs,
            graph_name=self.graph.name,
            **_device_fields(self.device_graph),
            triples=self.triples,
            meta=json.dumps(self.meta, default=str),
            **{a: getattr(self, a) for a in _ARRAYS},
        )

    @classmethod
    def load(cls, path: str | Path) -> "GraphDataset":
        """Load a dataset written by :meth:`save`; the file path is recorded in ``meta["file"]``."""
        z = np.load(path, allow_pickle=False)
        graph = QubitGraph(
            int(z["graph_L"]), tuple(map(tuple, z["graph_edges"].tolist())), str(z["graph_name"])
        )
        device = None
        if "device_L" in z:
            device = QubitGraph(
                int(z["device_L"]), tuple(map(tuple, z["device_edges"].tolist())), str(z["device_name"])
            )
        meta = json.loads(str(z["meta"]))
        meta.setdefault("file", str(path))
        n = len(z["node_x"])
        arrays = [
            z[a] if a in z else np.zeros((n,) + _EMPTY_TRIPLE[a][0], _EMPTY_TRIPLE[a][1]) for a in _ARRAYS
        ]
        triples = z["triples"] if "triples" in z else np.zeros((0, 3), np.int32)
        return cls(graph, *arrays, meta=meta, device_graph=device, triples=triples)

    # ------------------------------------------------------------------- batching
    def batches(
        self,
        batch_size: int,
        rng: np.random.Generator | None = None,
        drop_last: bool = False,
        with_targets: bool = True,
    ) -> Iterator[dict]:
        """Yield dicts with ``node_x, edge_x, triple_x`` (and the three targets if ``with_targets``)."""
        n = len(self)
        order = rng.permutation(n) if rng is not None else np.arange(n)
        for start in range(0, n, batch_size):
            idx = order[start : start + batch_size]
            if drop_last and len(idx) < batch_size:
                break
            b = {"node_x": self.node_x[idx], "edge_x": self.edge_x[idx], "triple_x": self.triple_x[idx]}
            if with_targets:
                b["rho1_target"] = self.rho1_target[idx]
                b["rho2_target"] = self.rho2_target[idx]
                b["rho3_target"] = self.rho3_target[idx]
            yield b


def check_disjoint(a: GraphDataset, b: GraphDataset) -> int:
    """Number of samples of ``b`` whose content fingerprint also occurs in ``a``."""
    return int(np.isin(b.fingerprints(), a.fingerprints()).sum())


def concatenate(datasets: list[GraphDataset]) -> GraphDataset:
    """Concatenate datasets defined on the same graph, device graph and triples.

    The per-sample arrays must have matching shapes beyond the sample axis, except
    the measurement record (``settings``, ``bits_packed``), which is padded to the
    widest part. The metadata of the parts is kept under ``meta["parts"]``; the
    measurement configuration is kept under ``meta["measurement"]`` when all parts
    share it, which :meth:`GraphDataset.measurement_record` requires.
    """
    g, dg = datasets[0].graph, datasets[0].device_graph
    if any(d.graph.edges != g.edges or d.graph.L != g.L for d in datasets):
        raise ValueError("datasets live on different graphs")
    if any(
        (d.device_graph is None) != (dg is None) or (dg is not None and d.device_graph.edges != dg.edges)
        for d in datasets
    ):
        raise ValueError("datasets come from different device graphs")
    if any(not np.array_equal(d.triples, datasets[0].triples) for d in datasets):
        raise ValueError("datasets have different triples")
    arrays = [np.concatenate(_padded([getattr(d, a) for d in datasets], a)) for a in _ARRAYS]
    parts = [d.meta for d in datasets]
    configs = [json.dumps(m.get("measurement"), sort_keys=True) for m in parts]
    meta = {
        "parts": parts,
        "n_samples": int(sum(len(d) for d in datasets)),
        "dataset_id": _hash([d.dataset_id for d in datasets]),
        "L": g.L,
        "graph": g.name,
    }
    if len(set(configs)) == 1 and parts[0].get("measurement") is not None:
        meta["measurement"] = parts[0]["measurement"]
    return GraphDataset(g, *arrays, meta=meta, device_graph=dg, triples=datasets[0].triples)


def _padded(arrays: list[np.ndarray], name: str) -> list[np.ndarray]:
    """Pad the measurement-record arrays of several datasets to a common width (other arrays unchanged)."""
    if name not in ("settings", "bits_packed"):
        return arrays
    fill = -1 if name == "settings" else 0
    width = max(x.shape[1] for x in arrays)
    out = []
    for x in arrays:
        pad = [(0, 0)] * x.ndim
        pad[1] = (0, width - x.shape[1])
        if name == "settings" and x.shape[1] == 0 and width > 0:
            raise ValueError("cannot concatenate datasets with and without a measurement record")
        out.append(np.pad(x, pad, constant_values=fill) if width > x.shape[1] else x)
    return out


def _device_fields(device: QubitGraph | None) -> dict:
    """Encode the optional device layout in arrays suitable for NPZ storage."""
    if device is None:
        return {}
    return {"device_L": device.L, "device_edges": device.pairs, "device_name": device.name}


def _hash(obj) -> str:
    """Return the short configuration identifier recorded in dataset metadata."""
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


def simulate_sample(
    psi: np.ndarray,
    graph: QubitGraph,
    measurement: MeasurementConfig,
    noise: NoiseModel,
    rng: np.random.Generator,
    target: str = "state",
    device_graph: QubitGraph | None = None,
    triples: np.ndarray | None = None,
) -> dict:
    """Simulate one experiment on state ``psi`` and return features, targets and baselines.

    ``psi`` is a state vector or a state object with the methods ``local_rdms``,
    ``triple_rdms`` and ``sample_bits`` (e.g. :class:`gnn_qst.quantum.mps.MPSState`).

    The pairs of ``graph`` and the ordered ``triples`` (T, 3) are reconstructed; the
    device noise lives on ``device_graph`` (default ``graph``). The returned dict has
    one entry per name in ``_ARRAYS`` for a single sample, except that the outcome
    bits are returned unpacked as ``"bits"`` (M, S, L).
    """
    triples = np.zeros((0, 3), np.int32) if triples is None else np.asarray(triples).reshape(-1, 3)
    L, pairs = graph.L, graph.pairs
    dense = isinstance(psi, np.ndarray)  # otherwise a state object such as gnn_qst.quantum.mps.MPSState
    rho1_id, rho2_id = local_rdms(psi, L, pairs) if dense else psi.local_rdms(pairs)
    device = noise.sample_device(graph if device_graph is None else device_graph, rng)
    if measurement.scheme == "random":
        settings = random_settings(L, measurement.n_settings, rng)
    else:
        settings = covering_settings(L, pairs, rng, min_settings=measurement.n_settings)
    bits = sample_bitstrings(psi, L, settings, measurement.shots, rng, device)
    est = estimate_local(bits, settings, pairs)
    r1, r2 = linear_inversion_rdms(est, pairs)
    rho1_raw, rho2_raw = project_to_physical(r1), project_to_physical(r2)
    te = estimate_triples(bits, settings, triples, est.node_mean)
    rho3_raw = (
        project_to_physical(linear_inversion_rdm3(te)) if len(triples) else np.zeros((0, 8, 8), complex)
    )
    rho3_id = triple_rdms(psi, L, triples) if dense else psi.triple_rdms(triples)

    p01, p10, xt = calibrate_readout(device, L, measurement.calibration_shots, rng, pairs=pairs)
    if measurement.calibration_shots > 0:
        est_m = readout_mitigated(est, p01, p10, pairs)
        m1, m2 = linear_inversion_rdms(est_m, pairs)
        rho1_rem, rho2_rem = project_to_physical(m1), project_to_physical(m2)
        te_m = readout_mitigated_triples(te, p01, p10, triples)
        rho3_rem = project_to_physical(linear_inversion_rdm3(te_m)) if len(triples) else rho3_raw
    else:
        rho1_rem, rho2_rem, rho3_rem = rho1_raw, rho2_raw, rho3_raw
    # the network sees only the measurement data, never calibration results
    nf = node_features(est, rho1_raw)
    ef = edge_features(est, rho2_raw)
    tf = triple_features(te, rho3_raw, est.total_shots)
    if target == "state":
        rho1_t, rho2_t = device.noisy_state_rdms(rho1_id, rho2_id)
        rho3_t = device.noisy_state_rdm3(rho3_id) if len(triples) else rho3_id
    elif target == "ideal":
        rho1_t, rho2_t, rho3_t = rho1_id, rho2_id, rho3_id
    else:
        raise ValueError(f"unknown target {target!r}")
    return {
        "node_x": nf,
        "edge_x": ef,
        "rho1_target": rho1_t,
        "rho2_target": rho2_t,
        "rho1_raw": rho1_raw,
        "rho2_raw": rho2_raw,
        "rho1_rem": rho1_rem,
        "rho2_rem": rho2_rem,
        "rho1_ideal": rho1_id,
        "rho2_ideal": rho2_id,
        "shots_used": est.total_shots,
        "triple_x": tf,
        "rho3_target": rho3_t,
        "rho3_raw": rho3_raw,
        "rho3_rem": rho3_rem,
        "rho3_ideal": rho3_id,
        "settings": settings.astype(np.int8),
        "bits": bits.astype(np.uint8),
        "device_p01": device.p01,
        "device_p10": device.p10,
        "device_crosstalk": device.crosstalk,
        "device_depolarizing": device.local_depolarizing,
    }


def _sampler_description(sampler) -> object:
    """Prefer a serializable mixture specification over a callable name."""
    return getattr(sampler, "spec", getattr(sampler, "__name__", str(sampler)))


def generate_dataset(
    graph: QubitGraph,
    sampler: Callable[..., np.ndarray],
    n_samples: int,
    measurement: MeasurementConfig,
    noise: NoiseModel,
    seed: int | None = None,
    target: str = "state",
    sampler_params: dict | None = None,
    meta: dict | None = None,
    progress: bool = False,
    device_graph: QubitGraph | None = None,
    triples: str | None = None,
) -> GraphDataset:
    """Generate ``n_samples`` experiments on ``graph``.

    Parameters
    ----------
    graph : qubit graph (fixes L and the reconstructed pairs); must have at least one edge
    sampler : state sampler ``sampler(g, rng, **sampler_params) -> psi`` with ``g`` the
        device graph if given, else ``graph``; e.g. from :func:`gnn_qst.quantum.ensembles.get_sampler`
    n_samples : number of experiments (>= 1)
    measurement : settings, shots, calibration
    noise : noise model (ranges); a fresh device calibration is drawn per sample
    seed : random seed (fully determines the dataset). ``None`` draws a fresh seed
        from OS entropy and records it, so that independently generated splits never
        coincide by accident.
    target : ``"state"`` or ``"ideal"`` (see module docstring)
    sampler_params : keyword arguments for the sampler
    meta : extra metadata to store
    progress : print a progress line every 10 % of the samples
    device_graph : coupling graph of the device (default ``graph``); must have the
        same number of qubits. The states are prepared on it (the sampler receives
        ``device_graph``), and crosstalk and correlated readout errors act on it;
        ``graph`` only fixes which pairs are reconstructed
    triples : also reconstruct three-qubit RDMs: ``"all"`` for all ``L choose 3`` triples
        (needs no knowledge of the device), ``"connected"`` for the triples of three
        qubits that are connected on the device graph, ``None`` for none
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    if graph.n_pairs == 0:
        raise ValueError("graph has no edges; pair RDMs and the pair loss are undefined")
    if device_graph is not None and device_graph.L != graph.L:
        raise ValueError("device_graph and graph must have the same number of qubits")
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % (2**63))
    rng = np.random.default_rng(seed)
    sampler_params = sampler_params or {}
    # states are prepared on the device: circuits and Hamiltonians use its couplings
    state_graph = graph if device_graph is None else device_graph
    if triples == "all":
        tri = all_triples(graph.L)
    elif triples == "connected":
        tri = np.unique(np.sort(state_graph.triples, axis=1), axis=0).astype(np.int32).reshape(-1, 3)
    elif triples is None:
        tri = np.zeros((0, 3), np.int32)
    else:
        raise ValueError(f"triples must be 'all', 'connected' or None, got {triples!r}")
    T = len(tri)
    L, P, E = graph.L, graph.n_pairs, 2 * graph.n_pairs

    out = {
        "node_x": np.empty((n_samples, L, NODE_DIM), np.float32),
        "edge_x": np.empty((n_samples, E, EDGE_DIM), np.float32),
        "shots_used": np.empty(n_samples, np.int64),
    }
    out["triple_x"] = np.empty((n_samples, 6 * T, TRIPLE_DIM), np.float32)
    for k in ("target", "raw", "rem", "ideal"):
        out[f"rho1_{k}"] = np.empty((n_samples, L, 2, 2), np.complex64)
        out[f"rho2_{k}"] = np.empty((n_samples, P, 4, 4), np.complex64)
        out[f"rho3_{k}"] = np.empty((n_samples, T, 8, 8), np.complex64)
    out["device_p01"] = np.empty((n_samples, L), np.float32)
    out["device_p10"] = np.empty((n_samples, L), np.float32)
    out["device_crosstalk"] = np.empty(n_samples, np.float32)
    out["device_depolarizing"] = np.empty(n_samples, np.float32)
    records = []
    for k in range(n_samples):
        psi = sampler(state_graph, rng, **sampler_params)
        row = simulate_sample(psi, graph, measurement, noise, rng, target, device_graph, tri)
        records.append((row.pop("settings"), np.packbits(row.pop("bits").reshape(-1))))
        for key, val in row.items():
            out[key][k] = val
        if progress and (k + 1) % max(1, n_samples // 10) == 0:
            print(f"  [{graph.name} L={graph.L}] {k + 1}/{n_samples}", flush=True)

    m_max = max(len(st) for st, _ in records)
    b_max = max(len(b) for _, b in records)
    out["settings"] = np.full((n_samples, m_max, L), -1, np.int8)
    out["bits_packed"] = np.zeros((n_samples, b_max), np.uint8)
    for k, (st, b) in enumerate(records):
        out["settings"][k, : len(st)] = st
        out["bits_packed"][k, : len(b)] = b

    info = {
        "graph": graph.name,
        "device_graph": None if device_graph is None else device_graph.name,
        "triples": triples,
        "n_triples": T,
        "L": graph.L,
        "n_samples": n_samples,
        "measurement": asdict(measurement),
        "noise": noise.to_dict(),
        "target": target,
        "seed": seed,
        "sampler": _sampler_description(sampler),
        "sampler_params": sampler_params,
    }
    info.update(meta or {})
    info["dataset_id"] = _hash(info)
    info["shots_used_mean"] = float(out["shots_used"].mean())
    return GraphDataset(graph, *(out[a] for a in _ARRAYS), meta=info, device_graph=device_graph, triples=tri)
