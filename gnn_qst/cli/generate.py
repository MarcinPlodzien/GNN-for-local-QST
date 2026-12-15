"""Simulate randomized Pauli measurements on a device and save the dataset as ``.npz``.

Each sample is one state prepared on a simulated device of ``L`` qubits with the
given coupling layout. The device is measured in random Pauli bases with finite
shots and the chosen noise preset. The file stores the measurement record
(settings and bits), the network inputs, the true RDMs and the projected
linear-inversion baseline. By default all pairs and all triples are
reconstructed, which needs no knowledge of the layout.

Example
-------
    gnn-qst-generate --device chain --L 6 --ensemble generic \
        --n 1000 --settings 50 --shots 10 --noise paper --seed 1 \
        --out data/chain_L6_train.npz
"""

import argparse
import json
import os
import time

from gnn_qst.data import MeasurementConfig, generate_dataset
from gnn_qst.measurement import NOISE_PRESETS
from gnn_qst.quantum.ensembles import ENSEMBLES, get_sampler
from gnn_qst.quantum.graphs import complete, make_graph


def main(argv: list[str] | None = None) -> None:
    """Simulate a seeded device and write measurement records, features and targets."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="chain", help="device layout: chain | ring | ladder | complete")
    p.add_argument("--L", type=int, required=True, help="number of qubits")
    p.add_argument(
        "--pairs",
        default="all",
        choices=["all", "device"],
        help="reconstruct all pairs (default) or only the device couplings",
    )
    p.add_argument(
        "--triples",
        default="all",
        choices=["all", "connected", "none"],
        help="three-qubit RDMs: all triples (default), connected triples of the device, or none",
    )
    p.add_argument("--ensemble", default="generic", help=f"state ensemble, one of {sorted(ENSEMBLES)}")
    p.add_argument("--ensemble-params", default="{}", help="JSON dict, e.g. '{\"max_depth\": 6}'")
    p.add_argument("--n", type=int, default=1000, help="number of samples")
    p.add_argument("--settings", type=int, default=50, help="measurement settings per state")
    p.add_argument("--shots", type=int, default=10, help="shots per setting")
    p.add_argument("--scheme", default="random", choices=["random", "covering"])
    p.add_argument("--noise", default="paper", help=f"one of {sorted(NOISE_PRESETS)}")
    p.add_argument("--target", default="state", choices=["state", "ideal"])
    p.add_argument(
        "--seed",
        type=int,
        required=True,
        help="random seed; use different seeds for training, validation and test data",
    )
    p.add_argument(
        "--reference-calibration-shots",
        type=int,
        default=0,
        help="shots per readout-calibration circuit for the optional readout-mitigated "
        "reference baseline (never a network input); 0 disables it",
    )
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)

    device = make_graph(a.device, a.L)
    graph = complete(a.L) if a.pairs == "all" else device
    params = json.loads(a.ensemble_params)
    params = {k: tuple(v) if isinstance(v, list) else v for k, v in params.items()}
    t0 = time.time()
    ds = generate_dataset(
        graph,
        get_sampler(a.ensemble),
        a.n,
        MeasurementConfig(a.settings, a.shots, a.scheme, a.reference_calibration_shots),
        NOISE_PRESETS[a.noise],
        seed=a.seed,
        target=a.target,
        sampler_params=params,
        meta={"ensemble": a.ensemble, "noise_preset": a.noise, "layout": a.device},
        progress=True,
        device_graph=device,
        triples=None if a.triples == "none" else a.triples,
    )
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    ds.save(a.out)
    print(
        f"saved {len(ds)} samples to {a.out} in {time.time() - t0:.0f}s "
        f"(id {ds.dataset_id}, {graph.n_pairs} pairs, {len(ds.triples)} triples)"
    )


if __name__ == "__main__":
    main()
