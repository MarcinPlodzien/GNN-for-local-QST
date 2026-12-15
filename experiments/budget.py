"""Measurement-budget study: number of random bases versus shots per basis.

The total number of shots is N = M * N_s, with M random Pauli settings (bases)
and N_s shots per setting. Two questions are studied with one network trained
on a mixture of budgets:

    scaling     N_s = 10 fixed, M = 10, 25, 50, 100, 200 (N = 100 ... 2000)
    trade-off   N = 500 fixed, (M, N_s) = (500, 1), (100, 5), (50, 10), (25, 20), (10, 50)

Training: the state mixture and noise of ``experiments/final.py`` (random circuits
and disordered TFIM/XXZ ground states; preset ``paper``; no calibration), on chain
and ring devices of L = 4, 6, 8 qubits, every budget of both grids. Variants:
``attention`` and the parameter-matched ``local`` control. Test: chains of
L = 12 with generic states and mixed-field Ising ground states at every budget.
All pairs and all triples are reconstructed. Baselines: projected linear
inversion and the shrinkage estimator fitted on the training data of each budget.

Usage:
    python -u experiments/budget.py            # full run
    python -u experiments/budget.py --quick    # small smoke test
Outputs go to runs/budget/ (datasets, models, results.json).
"""

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


import gnn_qst  # noqa: E402,F401  (CPU only)
from gnn_qst.data import GraphDataset, MeasurementConfig, generate_dataset  # noqa: E402
from gnn_qst.measurement import NOISE_PRESETS  # noqa: E402
from gnn_qst.quantum.ensembles import get_sampler, mixture  # noqa: E402
from gnn_qst.quantum.graphs import chain, complete, ring  # noqa: E402

NOISE = "paper"
TRAIN_MIX = {"generic": 0.5, "tfim": 0.25, "xxz": 0.25}
SCALING = [(10, 10), (25, 10), (50, 10), (100, 10), (200, 10)]
TRADEOFF = [(500, 1), (100, 5), (50, 10), (25, 20), (10, 50)]
BUDGETS = sorted(set(SCALING + TRADEOFF))
TRAIN_LAYOUTS = {"chain": chain, "ring": ring}
TRAIN_L = (4, 6, 8)
TEST_L = 12
TEST_FAMILIES = ("generic", "mfim")
VARIANTS = ("attention", "local")


def _job(spec):
    """Generate (or reuse) one dataset file. Runs in a worker process (NumPy only)."""
    name, layout, L, family, M, S, n, seed, out = spec
    path = Path(out) / "data" / f"{name}.npz"
    if path.exists():
        return str(path)
    sampler = mixture(TRAIN_MIX) if family == "train_mix" else get_sampler(family)
    ds = generate_dataset(
        complete(L), sampler, n, MeasurementConfig(n_settings=M, shots=S), NOISE_PRESETS[NOISE], seed=seed,
        device_graph=TRAIN_LAYOUTS[layout](L), triples="all",
        meta={"family": family, "layout": layout, "budget": [M, S], "split": name.split("_")[0]},
    )
    ds.save(path)
    return str(path)


def build_data(out, n_train, n_val, n_test, workers):
    (out / "data").mkdir(parents=True, exist_ok=True)
    specs, seed = [], 40_000
    for M, S in BUDGETS:
        for layout in TRAIN_LAYOUTS:
            for L in TRAIN_L:
                specs.append((f"train_{layout}_L{L}_M{M}_S{S}", layout, L, "train_mix", M, S, n_train, seed, str(out)))
                specs.append((f"val_{layout}_L{L}_M{M}_S{S}", layout, L, "train_mix", M, S, n_val, seed + 1, str(out)))
                seed += 2
        for fam in TEST_FAMILIES:
            specs.append((f"test_chain_L{TEST_L}_{fam}_M{M}_S{S}", "chain", TEST_L, fam, M, S, n_test, seed, str(out)))
            seed += 1
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        paths = list(ex.map(_job, specs))
    print(f"data ready in {time.time() - t0:.0f}s ({len(paths)} files)", flush=True)
    return {Path(p).stem: p for p in paths}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    out = ROOT / "runs" / ("budget_quick" if a.quick else "budget")
    n_train, n_val, n_test = (20, 5, 6) if a.quick else (200, 30, 100)
    if a.quick:
        a.epochs = 1
    out.mkdir(parents=True, exist_ok=True)
    files = build_data(out, n_train, n_val, n_test, a.workers)

    # JAX is imported only now, after the worker pool has finished
    from gnn_qst.evaluation.baselines import fit_shrinkage, shrink
    from gnn_qst.evaluation.metrics import hs2
    from gnn_qst.model import GNNConfig, QubitGNN
    from gnn_qst.training import TrainConfig, load_model, predict_all, save_model, train

    tr = [GraphDataset.load(files[f"train_{lay}_L{L}_M{M}_S{S}"]) for M, S in BUDGETS for lay in TRAIN_LAYOUTS
          for L in TRAIN_L]
    va = [GraphDataset.load(files[f"val_{lay}_L{L}_M{M}_S{S}"]) for M, S in BUDGETS for lay in TRAIN_LAYOUTS
          for L in TRAIN_L]
    lam = {}
    for M, S in BUDGETS:
        sel = [d for d in tr if d.meta["budget"] == [M, S]]
        lam[f"M{M}_S{S}"] = {k: fit_shrinkage([getattr(d, f"rho{k}_raw") for d in sel],
                                              [getattr(d, f"rho{k}_target") for d in sel]) for k in (1, 2, 3)}
    cfg = TrainConfig(epochs=a.epochs, batch_size=64, learning_rate=2e-3, weight_decay=1e-4, log_every=5)
    for variant in VARIANTS:
        ck = out / "models" / variant
        if (ck / "model.eqx").exists():
            continue
        print(f"\n== {variant}", flush=True)
        model, hist = train(QubitGNN(GNNConfig(context=variant, triples=True)), tr, va, cfg)
        save_model(ck, model, {"train": cfg.to_dict(), "best_epoch": hist.best_epoch})
    del tr, va

    models = {v: load_model(out / "models" / v)[0] for v in VARIANTS}
    results = {"shrinkage": lam, "scaling": SCALING, "tradeoff": TRADEOFF, "tests": {}}
    for M, S in BUDGETS:
        for fam in TEST_FAMILIES:
            key = f"{fam}_M{M}_S{S}"
            ds = GraphDataset.load(files[f"test_chain_L{TEST_L}_{fam}_M{M}_S{S}"])
            row = {"M": M, "S": S, "N": M * S, "family": fam, "methods": {}}
            tgt = {k: getattr(ds, f"rho{k}_target") for k in (1, 2, 3)}
            raw = {k: getattr(ds, f"rho{k}_raw") for k in (1, 2, 3)}
            row["methods"]["raw"] = {f"hs2_{k}": float(hs2(raw[k], tgt[k]).mean()) for k in (1, 2, 3)}
            row["methods"]["shrink"] = {f"hs2_{k}": float(hs2(shrink(raw[k], lam[f"M{M}_S{S}"][k]), tgt[k]).mean())
                                        for k in (1, 2, 3)}
            for v, model in models.items():
                pred = predict_all(model, ds, batch_size=32)
                row["methods"][v] = {f"hs2_{k}": float(hs2(p, tgt[k]).mean()) for k, p in zip((1, 2, 3), pred)}
            results["tests"][key] = row
            print(key, {m: round(r["hs2_2"], 4) for m, r in row["methods"].items()}, flush=True)
            (out / "results.json").write_text(json.dumps(results, indent=1))
    print(f"wrote {out / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
