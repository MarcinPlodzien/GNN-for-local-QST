"""Final experiment of Paper 1: black-box, hardware-agnostic local tomography with triples.

The method receives only measurement bit strings in random known Pauli bases: no
qubit layout and no readout calibration. It reconstructs the single-qubit RDMs of
all qubits, the two-qubit RDMs of all pairs and the three-qubit RDMs of all triples.

Training: a mixture of model-agnostic states, half random brickwork circuits
(``generic``) and half ground states of disordered transverse-field Ising and XXZ
models (``tfim``, ``xxz``), prepared on devices with three layouts (open chain,
ring, two-leg ladder) of L = 4, 6, 8 qubits. Noise preset ``paper``: local
depolarizing, asymmetric spatially correlated readout errors and crosstalk; ideal
basis changes.

Test: a seen layout (chain, L = 8, 12, 16) and an unseen layout (square lattice
3x3, 3x4, 4x4), with four families: generic states, mixed-field Ising quench
states, mixed-field Ising ground states (both with the Hamiltonian on the device
couplings) and one-axis-twisting states.

Variants (identical architecture and parameter count): ``attention`` and
``sparse`` (learned message weights, i.e. connectivity inferred from the data),
``graph`` (uniform weights over all qubits) and ``local`` (no messages, control).
Baselines: projected linear inversion (``raw``) and a shrinkage estimator fitted on
the training data. The learned message weights and the mutual information of the
raw pair RDMs are recorded against the device distance.

Phases, each resumable (existing files are reused):
    data   generate datasets in worker processes (NumPy only)
    train  train every variant and seed, save checkpoints
    eval   load each test set once, evaluate all models, write results

Usage:
    python -u experiments/final.py            # full run
    python -u experiments/final.py --quick    # small smoke test
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402

import gnn_qst  # noqa: E402,F401  (CPU only)
from gnn_qst.data import GraphDataset, MeasurementConfig, generate_dataset  # noqa: E402
from gnn_qst.measurement import NOISE_PRESETS  # noqa: E402
from gnn_qst.quantum.ensembles import get_sampler, mixture  # noqa: E402
from gnn_qst.quantum.graphs import chain, complete, ladder, ring, square_lattice  # noqa: E402

MEAS = MeasurementConfig(n_settings=50, shots=10, scheme="random", calibration_shots=0)
NOISE = "paper"
TRAIN_MIX = {"generic": 0.5, "tfim": 0.25, "xxz": 0.25}
TRAIN_LAYOUTS = ("chain", "ring", "ladder")
TRAIN_L = (4, 6, 8)
TEST_DEVICES = (("chain", 8), ("chain", 12), ("chain", 16), ("square", 9), ("square", 12), ("square", 16))
TEST_FAMILIES = ("generic", "ising_quench", "mfim", "oat")
VARIANTS = ("attention", "sparse", "graph", "local")
SQUARE = {9: (3, 3), 12: (3, 4), 16: (4, 4)}


def device_graph(layout: str, L: int):
    """Coupling graph of a simulated device."""
    if layout == "chain":
        return chain(L)
    if layout == "ring":
        return ring(L)
    if layout == "ladder":
        return ladder(L // 2)
    if layout == "square":
        return square_lattice(*SQUARE[L])
    raise ValueError(layout)


def _sampler(family: str):
    """Select the training mixture or one named evaluation family."""
    return mixture(TRAIN_MIX) if family == "train_mix" else get_sampler(family)


def _job(spec):
    """Generate (or reuse) one dataset file. Runs in a worker process (NumPy only)."""
    name, layout, L, family, n, seed, out = spec
    path = Path(out) / "data" / f"{name}.npz"
    if path.exists():
        return str(path)
    t0 = time.time()
    ds = generate_dataset(
        complete(L),
        _sampler(family),
        n,
        MEAS,
        NOISE_PRESETS[NOISE],
        seed=seed,
        device_graph=device_graph(layout, L),
        triples="all",
        meta={"family": family, "layout": layout, "noise_preset": NOISE, "split": name.split("_")[0]},
    )
    ds.save(path)
    print(f"  {name}: {n} samples in {time.time() - t0:.0f}s", flush=True)
    return str(path)


def build_data(out, n_train, n_val, n_test, n_test16, workers):
    """Generate or reuse deterministic splits before starting JAX training."""
    (out / "data").mkdir(parents=True, exist_ok=True)
    specs, seed = [], 20_000
    for layout in TRAIN_LAYOUTS:
        for L in TRAIN_L:
            specs.append((f"train_{layout}_L{L}", layout, L, "train_mix", n_train, seed, str(out)))
            seed += 1
            specs.append((f"val_{layout}_L{L}", layout, L, "train_mix", n_val, seed, str(out)))
            seed += 1
    for layout, L in TEST_DEVICES:
        for fam in TEST_FAMILIES:
            n = n_test16 if L == 16 else n_test
            specs.append((f"test_{layout}_L{L}_{fam}", layout, L, fam, n, seed, str(out)))
            seed += 1
    specs.sort(key=lambda s: -s[2])  # largest systems first, for load balance
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        paths = list(ex.map(_job, specs))
    print(f"data ready in {time.time() - t0:.0f}s ({len(paths)} files)", flush=True)
    return {Path(p).stem: p for p in paths}


def device_distance(ds: GraphDataset) -> np.ndarray:
    """Shortest-path distance on the device graph for every reconstructed pair, shape (P,)."""
    g = ds.device_graph.to_networkx()
    d = dict(nx.all_pairs_shortest_path_length(g))
    return np.array([d[i][j] for i, j in ds.graph.pairs.tolist()])


def _entropy(rho):
    """Compute von Neumann entropy from the spectrum of each local state."""
    w = np.clip(np.linalg.eigvalsh(np.asarray(rho, np.complex128)), 1e-12, None)
    return -np.sum(w * np.log2(w), axis=-1)


def mutual_information(rho2):
    """Quantum mutual information I(i:j) of every pair, shape (N, P)."""
    from gnn_qst.quantum.paulis import partial_trace_2q

    return _entropy(partial_trace_2q(rho2, 0)) + _entropy(partial_trace_2q(rho2, 1)) - _entropy(rho2)


def by_distance(values, dist):
    """Mean of ``values`` (N, P) for every device distance."""
    return {int(k): float(values[:, dist == k].mean()) for k in np.unique(dist)}


def main():
    """Run the requested experiment with its own dataset and checkpoint directory."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--phase", default="all", choices=["all", "data", "train", "eval"])
    a = ap.parse_args()
    out = ROOT / "runs" / ("final_quick" if a.quick else "final")
    if a.quick:
        n_train, n_val, n_test, n_test16, a.seeds, a.epochs = 40, 10, 8, 4, 1, 1
    else:
        n_train, n_val, n_test, n_test16 = 1000, 100, 150, 100
    out.mkdir(parents=True, exist_ok=True)
    files = build_data(out, n_train, n_val, n_test, n_test16, a.workers)
    if a.phase == "data":
        return

    # JAX is imported only now, after the worker pool has finished
    from gnn_qst.evaluation.baselines import fit_shrinkage, shrink
    from gnn_qst.evaluation.metrics import fidelity, hs2
    from gnn_qst.model import GNNConfig, QubitGNN, count_parameters
    from gnn_qst.training import TrainConfig, load_model, predict_all, save_model, train

    tr = [GraphDataset.load(files[f"train_{lay}_L{L}"]) for lay in TRAIN_LAYOUTS for L in TRAIN_L]
    va = [GraphDataset.load(files[f"val_{lay}_L{L}"]) for lay in TRAIN_LAYOUTS for L in TRAIN_L]
    lam = {
        k: fit_shrinkage([getattr(d, f"rho{k}_raw") for d in tr], [getattr(d, f"rho{k}_target") for d in tr])
        for k in (1, 2, 3)
    }
    print(f"shrinkage weights: {lam}", flush=True)

    cfg = TrainConfig(epochs=a.epochs, batch_size=64, learning_rate=2e-3, weight_decay=1e-4, log_every=5)
    tags = [f"{v}_s{s}" for s in range(a.seeds) for v in VARIANTS]
    if a.phase in ("all", "train"):
        for tag in tags:
            ck = out / "models" / tag
            if (ck / "model.eqx").exists():
                continue
            variant, seed = tag.rsplit("_s", 1)
            model = QubitGNN(GNNConfig(hidden=64, n_layers=3, seed=int(seed), context=variant, triples=True))
            print(f"\n== {tag}: {count_parameters(model)} parameters", flush=True)
            cfg.seed = int(seed)
            model, hist = train(model, tr, va, cfg)
            save_model(
                ck,
                model,
                {
                    "train": cfg.to_dict(),
                    "best_epoch": hist.best_epoch,
                    "train_ids": [d.dataset_id for d in tr],
                    "val_ids": [d.dataset_id for d in va],
                },
            )
            (ck / "history.json").write_text(
                json.dumps(
                    {
                        "train_loss": hist.train_loss,
                        "val_loss": hist.val_loss,
                        "seconds": hist.seconds,
                        "best_epoch": hist.best_epoch,
                    }
                )
            )
    del tr, va
    if a.phase == "train":
        return

    models = {tag: load_model(out / "models" / tag)[0] for tag in tags}
    results = {"shrinkage": lam, "tests": {}}
    per_state = {}
    for layout, L in TEST_DEVICES:
        for fam in TEST_FAMILIES:
            key = f"{layout}_L{L}_{fam}"
            ds = GraphDataset.load(files[f"test_{key}"])
            dist = device_distance(ds)
            res = {"n": len(ds), "L": L, "layout": layout, "family": fam, "methods": {}}
            targets = {1: ds.rho1_target, 2: ds.rho2_target, 3: ds.rho3_target}

            def record(name, r1, r2, r3):
                out_m = {}
                for k, r in ((1, r1), (2, r2), (3, r3)):
                    e = hs2(r, targets[k])
                    out_m[f"hs2_{k}"] = float(e.mean())
                    out_m[f"fid_{k}"] = float(fidelity(r, targets[k]).mean())
                    per_state[f"{key}|{name}|hs2_{k}"] = e.mean(axis=-1)
                e2 = hs2(r2, targets[2])
                out_m["hs2_2_by_distance"] = by_distance(e2, dist)
                res["methods"][name] = out_m

            record("raw", ds.rho1_raw, ds.rho2_raw, ds.rho3_raw)
            record(
                "shrink",
                shrink(ds.rho1_raw, lam[1]),
                shrink(ds.rho2_raw, lam[2]),
                shrink(ds.rho3_raw, lam[3]),
            )
            res["mi_by_distance"] = {
                "target": by_distance(
                    mutual_information(ds.rho2_target), dist
                ),
                "raw": by_distance(mutual_information(ds.rho2_raw[:30]), dist),
            }
            bs = 16 if L >= 16 else 64
            for tag, model in models.items():
                r1, r2, r3 = predict_all(model, ds, batch_size=bs)
                record(tag, r1, r2, r3)
                if tag.split("_s")[0] in ("attention", "sparse") and tag.endswith("_s0"):
                    res.setdefault("weights_by_distance", {})[tag] = learned_weights(model, ds, dist)
            results["tests"][key] = res
            print(
                f"{key}: raw {res['methods']['raw']['hs2_2']:.4f} | "
                + " ".join(f"{t} {res['methods'][t]['hs2_2']:.4f}" for t in tags),
                flush=True,
            )
            (out / "results.json").write_text(json.dumps(results, indent=1))
            np.savez_compressed(out / "per_state_errors.npz", **per_state)
            del ds
    write_summary(results, tags, out / "summary.md")
    print(
        f"\nwrote {out / 'results.json'}, {out / 'per_state_errors.npz'} and {out / 'summary.md'}", flush=True
    )


def learned_weights(model, ds, dist, n_states=30):
    """Mean last-layer message weight (over heads and states) per device distance of the pair."""
    import jax
    import jax.numpy as jnp

    from gnn_qst.data.features import oriented_triple_nodes

    g = ds.graph
    s, r = jnp.asarray(g.senders), jnp.asarray(g.receivers)
    mask = jnp.asarray(ds.message_mask)
    tn = jnp.asarray(oriented_triple_nodes(ds.triples))
    f = jax.jit(jax.vmap(lambda nx_, ex, tx: model.message_weights(nx_, ex, s, r, mask, tx, tn)[-1].mean(-1)))
    n = min(n_states, len(ds))
    w = np.concatenate(
        [
            np.asarray(
                f(
                    jnp.asarray(ds.node_x[i : i + 5]),
                    jnp.asarray(ds.edge_x[i : i + 5]),
                    jnp.asarray(ds.triple_x[i : i + 5]),
                )
            )
            for i in range(0, n, 5)
        ]
    ).mean(0)  # (2P,)
    P = len(dist)
    w_pair = 0.5 * (w[:P] + w[P:])
    return {int(k): float(w_pair[dist == k].mean()) for k in np.unique(dist)}


def write_summary(results, tags, path):
    """Tables of mean errors (mean ± std over seeds) for qubits, pairs and triples."""
    variants = list(dict.fromkeys(t.split("_s")[0] for t in tags))
    lines = [
        "# Final experiment: black-box local tomography",
        "",
        "HS² to the true RDMs, mean over test states; networks: mean ± std over seeds.",
        f"Shrinkage weights (fitted on training data): {results['shrinkage']}",
        "",
    ]
    for k, name in (
        (1, "Single-qubit RDMs"),
        (2, "Two-qubit RDMs (all pairs)"),
        (3, "Three-qubit RDMs (all triples)"),
    ):
        lines += [
            f"## {name}",
            "",
            "| test | raw | shrink | " + " | ".join(variants) + " |",
            "|---|---|---|" + "---|" * len(variants),
        ]
        for key, res in results["tests"].items():
            m = res["methods"]
            cells = []
            for v in variants:
                vals = np.array([m[t][f"hs2_{k}"] for t in tags if t.startswith(v + "_s")])
                cells.append(
                    f"{vals.mean():.4f} ± {vals.std():.4f}" if len(vals) > 1 else f"{vals.mean():.4f}"
                )
            lines.append(
                f"| {key} | {m['raw'][f'hs2_{k}']:.4f} | {m['shrink'][f'hs2_{k}']:.4f} | "
                + " | ".join(cells)
                + " |"
            )
        lines.append("")
    lines += ["## Learned message weight and mutual information versus device distance (seed 0)", ""]
    for key, res in results["tests"].items():
        if res["L"] in (8, 12):
            mi = res["mi_by_distance"]
            lines.append(
                f"- {key}: MI target "
                + ", ".join(f"d={d}: {x:.3f}" for d, x in mi["target"].items())
                + "; MI raw "
                + ", ".join(f"d={d}: {x:.3f}" for d, x in mi["raw"].items())
            )
            for tag, w in res.get("weights_by_distance", {}).items():
                lines.append(f"  - {tag}: " + ", ".join(f"d={d}: {x:.3f}" for d, x in w.items()))
    Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
