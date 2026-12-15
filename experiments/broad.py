"""Graph networks trained on a broader state ensemble, tested on the test sets of ``experiments/final.py``.

The final experiment shows that message passing helps on states that resemble the
training ensemble and hurts on states whose correlations follow another pattern
(one-axis twisting; Ising ground states in a longitudinal field on chains). This
experiment asks whether a broader, still model-agnostic training ensemble removes
that failure. Two families are added to the training mixture:

* ``longrange``: random circuits with gates on uniformly random qubit pairs, whose
  correlations do not decay with the distance on the device;
* ``tfim_mixed``: disordered Ising ground states with a random longitudinal field.

One-axis-twisting states remain absent from training. The mixed-field Ising
ground states of the test set are clean (no disorder) and on larger devices, but
are no longer outside the training families, which the paper states.

Everything else (devices, noise, measurement budget, architecture, optimiser,
epochs, test sets) is identical to ``experiments/final.py``, whose test files are
reused, so errors can be compared state by state.

Usage:
    python -u experiments/broad.py --phase data [--workers 6]
    python -u experiments/broad.py --phase train --tags attention_s0 local_s0 ...
    python -u experiments/broad.py --phase eval
Writes runs/broad/{data,models}/, results.json, per_state_errors.npz and summary.md.
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
from final import (  # noqa: E402
    MEAS,
    NOISE,
    TEST_DEVICES,
    TEST_FAMILIES,
    TRAIN_L,
    TRAIN_LAYOUTS,
    device_graph,
)

import gnn_qst  # noqa: E402,F401  (CPU only)
from gnn_qst.data import GraphDataset, generate_dataset  # noqa: E402
from gnn_qst.measurement import NOISE_PRESETS  # noqa: E402
from gnn_qst.quantum.ensembles import mixture  # noqa: E402
from gnn_qst.quantum.graphs import complete  # noqa: E402

BROAD_MIX = {"generic": 0.35, "longrange": 0.15, "tfim": 0.125, "tfim_mixed": 0.125, "xxz": 0.25}
VARIANTS = ("attention", "local")
OUT = ROOT / "runs" / "broad"
FINAL_DATA = ROOT / "runs" / "final" / "data"


def _job(spec):
    """Generate (or reuse) one training or validation file. Runs in a worker process."""
    name, layout, L, n, seed = spec
    path = OUT / "data" / f"{name}.npz"
    if path.exists():
        return str(path)
    t0 = time.time()
    ds = generate_dataset(
        complete(L), mixture(BROAD_MIX), n, MEAS, NOISE_PRESETS[NOISE], seed=seed,
        device_graph=device_graph(layout, L), triples="all",
        meta={"family": "broad_mix", "layout": layout, "noise_preset": NOISE, "split": name.split("_")[0]},
    )
    ds.save(path)
    print(f"  {name}: {n} samples in {time.time() - t0:.0f}s", flush=True)
    return str(path)


def build_data(workers, n_train=1000, n_val=100):
    """Training and validation sets of the broad mixture (seeds disjoint from the final experiment)."""
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    specs, seed = [], 30_000
    for layout in TRAIN_LAYOUTS:
        for L in TRAIN_L:
            specs.append((f"train_{layout}_L{L}", layout, L, n_train, seed))
            specs.append((f"val_{layout}_L{L}", layout, L, n_val, seed + 1))
            seed += 2
    specs.sort(key=lambda s: -s[2])
    with ProcessPoolExecutor(workers) as ex:
        list(ex.map(_job, specs))


def main():
    """Run one phase of the experiment."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=["data", "train", "eval"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tags", nargs="*", default=[f"{v}_s{s}" for s in range(3) for v in VARIANTS])
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    if a.phase == "data":
        build_data(a.workers)
        return

    # JAX only from here on
    from gnn_qst.evaluation.metrics import hs2
    from gnn_qst.model import GNNConfig, QubitGNN, count_parameters
    from gnn_qst.training import TrainConfig, load_model, predict_all, save_model, train

    if a.phase == "train":
        tr = [GraphDataset.load(OUT / "data" / f"train_{lay}_L{L}.npz") for lay in TRAIN_LAYOUTS for L in TRAIN_L]
        va = [GraphDataset.load(OUT / "data" / f"val_{lay}_L{L}.npz") for lay in TRAIN_LAYOUTS for L in TRAIN_L]
        cfg = TrainConfig(epochs=a.epochs, batch_size=64, learning_rate=2e-3, weight_decay=1e-4, log_every=5)
        for tag in a.tags:
            ck = OUT / "models" / tag
            if (ck / "model.eqx").exists():
                continue
            variant, seed = tag.rsplit("_s", 1)
            model = QubitGNN(GNNConfig(hidden=64, n_layers=3, seed=int(seed), context=variant, triples=True))
            print(f"\n== {tag}: {count_parameters(model)} parameters", flush=True)
            cfg.seed = int(seed)
            model, hist = train(model, tr, va, cfg)
            save_model(ck, model, {"train": cfg.to_dict(), "best_epoch": hist.best_epoch, "mix": BROAD_MIX,
                                   "train_ids": [d.dataset_id for d in tr], "val_ids": [d.dataset_id for d in va]})
            (ck / "history.json").write_text(json.dumps({"train_loss": hist.train_loss, "val_loss": hist.val_loss,
                                                         "seconds": hist.seconds, "best_epoch": hist.best_epoch}))
        return

    tags = sorted(p.name for p in (OUT / "models").iterdir() if (p / "model.eqx").exists())
    models = {t: load_model(OUT / "models" / t)[0] for t in tags}
    results, per_state = {"mix": BROAD_MIX, "tests": {}}, {}
    for layout, L in TEST_DEVICES:
        for fam in TEST_FAMILIES:
            key = f"{layout}_L{L}_{fam}"
            ds = GraphDataset.load(FINAL_DATA / f"test_{key}.npz")
            targets = {1: ds.rho1_target, 2: ds.rho2_target, 3: ds.rho3_target}
            res = {"n": len(ds), "L": L, "layout": layout, "family": fam, "methods": {}}

            def record(name, preds):
                res["methods"][name] = {}
                for k, r in zip((1, 2, 3), preds):
                    e = hs2(r, targets[k]).mean(axis=-1)
                    res["methods"][name][f"hs2_{k}"] = float(e.mean())
                    per_state[f"{key}|{name}|hs2_{k}"] = e

            record("raw", (ds.rho1_raw, ds.rho2_raw, ds.rho3_raw))
            for tag, model in models.items():
                record(tag, predict_all(model, ds, batch_size=16 if L >= 16 else 64))
            results["tests"][key] = res
            print(f"{key}: raw {res['methods']['raw']['hs2_2']:.4f} | "
                  + " ".join(f"{t} {res['methods'][t]['hs2_2']:.4f}" for t in tags), flush=True)
            (OUT / "results.json").write_text(json.dumps(results, indent=1))
            np.savez_compressed(OUT / "per_state_errors.npz", **per_state)
    write_summary(results, tags)


def write_summary(results, tags):
    """Tables of mean errors (mean ± std over seeds) next to the final experiment's attention and local networks."""
    final = json.loads((ROOT / "runs" / "final" / "results.json").read_text())["tests"]
    variants = list(dict.fromkeys(t.split("_s")[0] for t in tags))

    def ms(methods, v, k):
        x = np.array([methods[t][f"hs2_{k}"] for t in methods if t.startswith(v + "_s")])
        return f"{x.mean():.4f} ± {x.std():.4f}"

    lines = ["# Broad training ensemble", "", f"Mixture: {BROAD_MIX}", "",
             "HS² to the true RDMs; networks mean ± std over seeds. 'final' = trained on the final experiment's mix.", ""]
    for k in (1, 2, 3):
        lines += [f"## {k}-qubit RDMs", "",
                  "| test | raw | " + " | ".join(f"{v} (final)" for v in variants) + " | "
                  + " | ".join(f"{v} (broad)" for v in variants) + " |",
                  "|---|---|" + "---|" * (2 * len(variants))]
        for key, res in results["tests"].items():
            row = [key, f"{res['methods']['raw'][f'hs2_{k}']:.4f}"]
            row += [ms(final[key]["methods"], v, k) for v in variants]
            row += [ms(res["methods"], v, k) for v in variants]
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines))
    print(f"wrote {OUT / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
