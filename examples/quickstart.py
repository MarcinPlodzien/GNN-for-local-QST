"""Black-box local tomography in a few minutes: train on small devices, test on a larger one.

The device is treated as a black box: the network sees only measurement outcomes
in random Pauli bases, with no qubit layout and no readout calibration. It
reconstructs the one-, two- and three-qubit reduced density matrices (RDMs) of
all qubits, pairs and triples.

Steps
-----
1. Simulate training data on open chains of L = 4 and 6 qubits: random
   circuit states, device noise (depolarizing, correlated readout errors,
   crosstalk) and 500 shots per state.
2. Train two networks of identical size: one with learned message weights
   (``attention``) and the control without messages (``local``).
3. Compare both with projected linear inversion on chains of L = 4 and 8; the
   network has never seen L = 8.

Usage:
    python examples/quickstart.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gnn_qst  # noqa: E402,F401  (forces JAX onto the CPU)
from gnn_qst.data import MeasurementConfig, generate_dataset  # noqa: E402
from gnn_qst.evaluation.metrics import hs2  # noqa: E402
from gnn_qst.measurement import NOISE_PRESETS  # noqa: E402
from gnn_qst.model import GNNConfig, QubitGNN, count_parameters  # noqa: E402
from gnn_qst.quantum.ensembles import get_sampler  # noqa: E402
from gnn_qst.quantum.graphs import chain, complete  # noqa: E402
from gnn_qst.training import TrainConfig, predict_all, train  # noqa: E402

N_TRAIN, N_VAL, N_TEST = 600, 100, 100
MEAS = MeasurementConfig(n_settings=50, shots=10)
NOISE = NOISE_PRESETS["paper"]
SAMPLER = get_sampler("generic")


def make(L: int, n: int, seed: int):
    """Black-box dataset on a chain device: all pairs and all triples are reconstructed."""
    return generate_dataset(
        complete(L), SAMPLER, n, MEAS, NOISE, seed=seed, device_graph=chain(L), triples="all"
    )


def main():
    t0 = time.time()
    train_sets = [make(4, N_TRAIN, 1), make(6, N_TRAIN, 2)]
    val_sets = [make(4, N_VAL, 3), make(6, N_VAL, 4)]
    test_sets = {L: make(L, N_TEST, 10 + L) for L in (4, 8)}
    print(f"data generated in {time.time() - t0:.0f}s")

    cfg = TrainConfig(epochs=20, batch_size=64, learning_rate=2e-3, weight_decay=1e-4, log_every=5)
    print(f"\n{'model':>10} {'L':>3} {'RDM':>6} {'raw HS²':>9} {'network HS²':>12}")
    for context in ("attention", "local"):
        model = QubitGNN(GNNConfig(hidden=64, n_layers=3, context=context, triples=True))
        print(f"\n== {context}: {count_parameters(model)} parameters")
        model, _ = train(model, train_sets, val_sets, cfg)
        for L, ds in test_sets.items():
            for k, pred in zip((1, 2, 3), predict_all(model, ds)):
                raw, target = getattr(ds, f"rho{k}_raw"), getattr(ds, f"rho{k}_target")
                print(
                    f"{context:>10} {L:>3} {k:>5}q {hs2(raw, target).mean():9.4f} {hs2(pred, target).mean():12.4f}"
                )
    print(f"\ntotal time {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
