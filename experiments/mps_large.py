"""Test the trained graph networks on chains beyond state-vector sizes, with MPS test states.

The networks of ``experiments/final.py`` (trained on devices of at most eight
qubits) are applied to chains of 16 and 32 qubits. The test states are the four
families of the final experiment prepared as matrix-product states
(:mod:`gnn_qst.quantum.mps`); devices, noise and measurement budget are those of
the final experiment, and data, features, targets and baselines come from the same
pipeline (:func:`gnn_qst.data.generate_dataset` accepts MPS states). The 16-qubit
chain overlaps the state-vector test of the final experiment and checks consistency.

Every chunk of states is generated, evaluated and discarded in one worker process,
so the large triple features are never stored. Each worker saves a compact record
(settings, outcome bits, device parameters and true RDMs) for reproduction.

Usage:
    python -u experiments/mps_large.py [--sizes 16 32] [--n 60] [--workers 4]
Writes runs/mps_large/{records/, results.json, per_state_errors.npz, summary.md}.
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

FAMILIES = ("generic", "ising_quench", "mfim", "oat")
TAGS = [f"{v}_s{s}" for s in range(3) for v in ("attention", "local")]
OUT = ROOT / "runs" / "mps_large"
CHUNK = 5


def _chunk(spec):
    """Generate, evaluate and record one chunk of states. Runs in a fresh worker process."""
    L, fam, k, n, seed = spec
    import gnn_qst  # noqa: F401  (CPU only)
    from gnn_qst.data import MeasurementConfig, generate_dataset
    from gnn_qst.evaluation.baselines import shrink
    from gnn_qst.evaluation.metrics import hs2
    from gnn_qst.measurement import NOISE_PRESETS
    from gnn_qst.quantum.graphs import chain, complete
    from gnn_qst.quantum.mps import MPS_ENSEMBLES
    from gnn_qst.training import load_model, predict_all

    t0 = time.time()
    dev = chain(L)
    ds = generate_dataset(complete(L), MPS_ENSEMBLES[fam], n, MeasurementConfig(n_settings=50, shots=10),
                          NOISE_PRESETS["paper"], seed=seed, device_graph=dev, triples="all",
                          meta={"family": fam, "layout": "chain", "states": "mps"})
    t_data = time.time() - t0
    lam = {int(a): b for a, b in json.loads((ROOT / "runs" / "final" / "results.json").read_text())["shrinkage"].items()}
    dist = np.abs(ds.graph.pairs[:, 0] - ds.graph.pairs[:, 1])
    targets = {1: ds.rho1_target, 2: ds.rho2_target, 3: ds.rho3_target}
    errs = {}

    def record(name, preds):
        for kk, r in zip((1, 2, 3), preds):
            e = hs2(r, targets[kk])  # (n, objects)
            errs[f"{name}|hs2_{kk}"] = e.mean(axis=-1)
            if kk == 2:
                errs[f"{name}|hs2_2_by_distance"] = np.stack([e[:, dist == d].mean(axis=-1) for d in range(1, L)], 1)

    raw = (ds.rho1_raw, ds.rho2_raw, ds.rho3_raw)
    record("raw", raw)
    record("shrink", tuple(shrink(r, lam[kk]) for kk, r in zip((1, 2, 3), raw)))
    for tag in TAGS:
        model, _ = load_model(ROOT / "runs" / "final" / "models" / tag)
        record(tag, predict_all(model, ds, batch_size=CHUNK))
    np.savez_compressed(OUT / "records" / f"chain_L{L}_{fam}_{k:02d}.npz", settings=ds.settings,
                        bits_packed=ds.bits_packed, device_p01=ds.device_p01, device_p10=ds.device_p10,
                        device_crosstalk=ds.device_crosstalk, device_depolarizing=ds.device_depolarizing,
                        rho1_target=ds.rho1_target, rho2_target=ds.rho2_target, rho3_target=ds.rho3_target,
                        seed=seed)
    print(f"  chain_L{L}_{fam} chunk {k}: {n} states, data {t_data:.0f}s, total {time.time() - t0:.0f}s", flush=True)
    return L, fam, errs


def main():
    """Run all chunks in parallel and aggregate."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--n", type=int, default=60, help="states per size and family")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    (OUT / "records").mkdir(parents=True, exist_ok=True)
    specs, seed = [], 70_000
    for L in a.sizes:
        for fam in FAMILIES:
            for k in range(a.n // CHUNK):
                specs.append((L, fam, k, CHUNK, seed))
                seed += 1
    specs.sort(key=lambda s: -s[0])
    collected = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for L, fam, errs in ex.map(_chunk, specs):
            bucket = collected.setdefault(f"chain_L{L}_{fam}", {})
            for key, v in errs.items():
                bucket.setdefault(key, []).append(v)
    per_state, results = {}, {"tests": {}}
    for test, bucket in collected.items():
        L, fam = int(test.split("_L")[1].split("_")[0]), test.split("_", 2)[2]
        res = {"L": L, "family": fam, "layout": "chain", "methods": {}}
        for key, chunks in bucket.items():
            v = np.concatenate(chunks)
            per_state[f"{test}|{key}"] = v
            name, metric = key.split("|")
            m = res["methods"].setdefault(name, {})
            if metric == "hs2_2_by_distance":
                m[metric] = {str(d + 1): float(np.nanmean(v[:, d])) for d in range(v.shape[1])}
            else:
                m[metric] = float(np.nanmean(v))
        res["n"] = len(per_state[f"{test}|raw|hs2_1"])
        results["tests"][test] = res
    (OUT / "results.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(OUT / "per_state_errors.npz", **per_state)
    write_summary(results)


def write_summary(results):
    """Tables of mean errors; networks as mean ± std over seeds."""
    lines = ["# Trained networks on MPS chains", "", "HS² to the true RDMs; networks mean ± std over 3 seeds.", ""]
    for k in (1, 2, 3):
        lines += [f"## {k}-qubit RDMs", "", "| test | n | raw | shrink | attention | local |", "|---|---|---|---|---|---|"]
        for test, res in sorted(results["tests"].items()):
            m = res["methods"]
            cells = []
            for v in ("attention", "local"):
                x = np.array([m[t][f"hs2_{k}"] for t in m if t.startswith(v + "_s")])
                cells.append(f"{x.mean():.4f} ± {x.std():.4f}")
            lines.append(f"| {test} | {res['n']} | {m['raw'][f'hs2_{k}']:.4f} | {m['shrink'][f'hs2_{k}']:.4f} | "
                         + " | ".join(cells) + " |")
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines))
    print(f"wrote {OUT / 'summary.md'}", flush=True)


if __name__ == "__main__":
    main()
