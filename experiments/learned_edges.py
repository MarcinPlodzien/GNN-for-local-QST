"""Fixed versus learned message graphs on a chain device (Option E).

Every pair of qubits is reconstructed (``graph = complete(L)``), while the device
noise (crosstalk, spatially correlated readout errors) acts on the couplings of
an open chain (``device_graph = chain(L)``). Five variants of the same network,
with identical layers and parameter counts, differ only in how messages are
aggregated:

  device     mean over the chain couplings (the fixed device graph)
  graph      mean over all other qubits
  attention  learned attention weights over all other qubits
  sparse     learned attention restricted to the top_m highest-scoring qubits
  local      no messages (capacity-matched control)

States are prepared on the chain: training circuits use its couplings, and the
test Hamiltonians are chain Hamiltonians. Training on the generic ensemble at
L = 4, 6, 8; tests on generic states, mixed-field Ising quench states, mixed-field
Ising ground states across the phase diagram, and OAT states, including sizes
beyond the training range. OAT states have all-to-all correlations, so they are
the case in which a fixed chain graph is expected to be too restrictive. Pair errors are reported for all
pairs and separately for chain neighbours and for distant pairs. The mean
message weight as a function of the chain distance |i - j| shows which qubits
the learned variants listen to.

Usage:
    python -u experiments/learned_edges.py            # full run (CPU)
    python -u experiments/learned_edges.py --quick    # small smoke test
Outputs go to runs/learned_edges_chain/ (or --out; datasets, checkpoints, results.json, summary.md).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import gnn_qst  # noqa: E402,F401  (CPU only)
from gnn_qst.data import GraphDataset, MeasurementConfig, generate_dataset  # noqa: E402
from gnn_qst.measurement import NOISE_PRESETS  # noqa: E402
from gnn_qst.quantum.ensembles import get_sampler  # noqa: E402
from gnn_qst.quantum.graphs import chain, complete  # noqa: E402

OUT = ROOT / "runs" / "learned_edges"
MEAS = MeasurementConfig(n_settings=50, shots=10, scheme="random", calibration_shots=500)
NOISE = "correlated"
TRAIN_L = (4, 6, 8)
TEST_L = (6, 8, 12)
TEST_ENSEMBLES = ("generic", "ising_quench", "mfim", "oat")
VARIANTS = ("device", "graph", "attention", "sparse", "local")


def _job(spec):
    """Generate (or reuse) one dataset file. Runs in a worker process (NumPy only)."""
    name, L, ens, n, seed, out = spec
    path = Path(out) / "data" / f"{name}.npz"
    if path.exists():
        return str(path)
    ds = generate_dataset(
        complete(L),
        get_sampler(ens),
        n,
        MEAS,
        NOISE_PRESETS[NOISE],
        seed=seed,
        device_graph=chain(L),
        meta={"ensemble": ens, "noise_preset": NOISE, "split": name.split("_")[0]},
    )
    ds.save(path)
    return str(path)


def build_data(out, n_train, n_val, n_test, workers):
    """Generate or reuse deterministic splits before starting JAX training."""
    (out / "data").mkdir(parents=True, exist_ok=True)
    specs, seed = [], 5000
    for L in TRAIN_L:
        specs.append((f"train_generic_L{L}", L, "generic", n_train, seed, str(out)))
        seed += 1
        specs.append((f"val_generic_L{L}", L, "generic", n_val, seed, str(out)))
        seed += 1
    for ens in TEST_ENSEMBLES:
        for L in TEST_L:
            specs.append((f"test_{ens}_L{L}", L, ens, n_test, seed, str(out)))
            seed += 1
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        paths = list(ex.map(_job, specs))
    print(f"data ready in {time.time() - t0:.0f}s ({len(paths)} files)", flush=True)
    return {Path(p).stem: p for p in paths}


def pair_errors(rho2, ds):
    """Mean pair HS² over all pairs, chain neighbours and distant pairs (|i - j| > 1)."""
    from gnn_qst.evaluation.metrics import hs2

    err = hs2(rho2, ds.rho2_target)  # (N, P)
    dist = np.abs(ds.graph.pairs[:, 1] - ds.graph.pairs[:, 0])
    return {
        "all": float(err.mean()),
        "near": float(err[:, dist == 1].mean()),
        "far": float(err[:, dist > 1].mean()),
    }


def weights_by_distance(model, ds, n_states=50):
    """Mean last-layer message weight (averaged over heads and states) per chain distance."""
    import jax
    import jax.numpy as jnp

    g = ds.graph
    s, r = jnp.asarray(g.senders), jnp.asarray(g.receivers)
    mask = jnp.asarray(ds.message_mask)
    f = jax.jit(jax.vmap(lambda nx, ex: model.message_weights(nx, ex, s, r, mask)[-1].mean(-1)))
    n = min(n_states, len(ds))
    w = np.asarray(f(jnp.asarray(ds.node_x[:n]), jnp.asarray(ds.edge_x[:n]))).mean(0)  # (E,)
    dist = np.abs(g.senders - g.receivers)
    return {int(d): float(w[dist == d].mean()) for d in np.unique(dist)}


def main():
    """Run the requested experiment with its own dataset and checkpoint directory."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--top-m", type=int, default=2)
    ap.add_argument("--out", default=None, help="output directory (default runs/learned_edges_chain)")
    a = ap.parse_args()
    out = (
        Path(a.out)
        if a.out
        else ROOT / "runs" / ("learned_edges_quick" if a.quick else "learned_edges_chain")
    )
    if a.quick:
        n_train, n_val, n_test, a.seeds, a.epochs = 120, 30, 20, 1, 2
    else:
        n_train, n_val, n_test = 2000, 200, 150
    out.mkdir(parents=True, exist_ok=True)
    files = build_data(out, n_train, n_val, n_test, a.workers)

    # JAX is imported only now, after the worker pool has finished
    from gnn_qst.model import GNNConfig, QubitGNN, count_parameters
    from gnn_qst.training import TrainConfig, predict, save_model, train

    load = lambda k: GraphDataset.load(files[k])  # noqa: E731
    tr = [load(f"train_generic_L{L}") for L in TRAIN_L]
    va = [load(f"val_generic_L{L}") for L in TRAIN_L]
    tests = {(e, L): load(f"test_{e}_L{L}") for e in TEST_ENSEMBLES for L in TEST_L}

    results = {"baselines": {}, "runs": []}
    for (ens, L), ds in tests.items():
        results["baselines"][f"{ens}_L{L}"] = {
            "raw": pair_errors(ds.rho2_raw, ds),
            "rem": pair_errors(ds.rho2_rem, ds),
        }

    cfg = TrainConfig(epochs=a.epochs, batch_size=64, learning_rate=2e-3, weight_decay=1e-4, log_every=5)
    for seed in range(a.seeds):
        for variant in VARIANTS:
            model = QubitGNN(GNNConfig(hidden=64, n_layers=3, seed=seed, context=variant, top_m=a.top_m))
            tag = f"{variant}_s{seed}"
            print(f"\n== {tag}: {count_parameters(model)} parameters", flush=True)
            cfg.seed = seed
            model, hist = train(model, tr, va, cfg)
            save_model(
                out / "models" / tag,
                model,
                {
                    "train": cfg.to_dict(),
                    "best_epoch": hist.best_epoch,
                    "train_ids": [d.dataset_id for d in tr],
                },
            )
            run = {
                "variant": variant,
                "seed": seed,
                "best_epoch": hist.best_epoch,
                "seconds": hist.seconds,
                "n_params": count_parameters(model),
                "tests": {},
                "weights": {},
            }
            for (ens, L), ds in tests.items():
                _, p2 = predict(model, ds)
                run["tests"][f"{ens}_L{L}"] = pair_errors(p2, ds)
                if variant in ("attention", "sparse") and L == 8:
                    run["weights"][ens] = weights_by_distance(model, ds)
                e = run["tests"][f"{ens}_L{L}"]
                print(
                    f"   {ens:13s} L={L:2d}  all {e['all']:.4f}  near {e['near']:.4f}  far {e['far']:.4f}",
                    flush=True,
                )
            results["runs"].append(run)
            (out / "results.json").write_text(json.dumps(results, indent=1))
    write_summary(results, out / "summary.md", a.top_m)
    print(f"\nwrote {out / 'results.json'} and {out / 'summary.md'}", flush=True)


def write_summary(results, path, top_m):
    """Tables of pair HS² (mean ± std over seeds) and of message weight versus chain distance."""
    keys = list(results["baselines"])
    variants = list(dict.fromkeys(r["variant"] for r in results["runs"]))

    def cell(key, part, variant):
        v = np.array([r["tests"][key][part] for r in results["runs"] if r["variant"] == variant])
        return f"{v.mean():.4f} ± {v.std():.4f}" if len(v) > 1 else f"{v.mean():.4f}"

    lines = [
        "# Fixed versus learned message graphs",
        "",
        "All pairs reconstructed on a chain device; pair HS² to the true state (mean over test "
        "states; ± std over training seeds). raw = projected LI, rem = readout-mitigated projected LI. "
        f"sparse keeps top_m = {top_m} senders per qubit.",
        "",
    ]
    for part, title in (
        ("all", "All pairs"),
        ("near", "Chain neighbours"),
        ("far", "Distant pairs, |i − j| > 1"),
    ):
        lines += [
            f"## {title}",
            "",
            "| test | raw | rem | " + " | ".join(variants) + " |",
            "|---|---|---|" + "---|" * len(variants),
        ]
        for k in keys:
            b = results["baselines"][k]
            lines.append(
                f"| {k} | {b['raw'][part]:.4f} | {b['rem'][part]:.4f} | "
                + " | ".join(cell(k, part, v) for v in variants)
                + " |"
            )
        lines.append("")
    lines += [
        "## Mean last-layer message weight versus chain distance (L = 8, seed 0)",
        "",
        "Uniform weighting over the 7 other qubits gives 0.143.",
        "",
    ]
    for r in results["runs"]:
        if r["weights"] and r["seed"] == 0:
            for ens, w in r["weights"].items():
                lines.append(
                    f"- {r['variant']}, {ens}: " + ", ".join(f"d={d}: {x:.3f}" for d, x in w.items())
                )
    Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
