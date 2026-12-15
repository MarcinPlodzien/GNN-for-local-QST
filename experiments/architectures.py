"""Comparison with a structure-free architecture: a flat perceptron on the whole device.

Uses the data of ``experiments/final.py`` (run it first). A :class:`FlatMLP`
receives all node and oriented-edge features of an 8-qubit device as one vector
and outputs corrections to all raw one- and two-qubit Cholesky vectors. Because
its input size fixes the number of qubits, it is trained only on the 8-qubit
training devices of the final experiment (chain, ring and ladder layouts) and
tested on the 8-qubit chain test sets of every state family, where the graph
networks of the final experiment are evaluated on identical states. It cannot be
applied to the larger or differently sized test devices at all.

Usage:
    python -u experiments/architectures.py [--final-dir runs/final] [--seeds 3]
Writes runs/final/architectures.json with mean HS² of one- and two-qubit RDMs for
the flat perceptron (per seed) next to the stored values of the graph networks.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gnn_qst  # noqa: E402,F401  (CPU only)
from gnn_qst.data import GraphDataset  # noqa: E402

LAYOUTS = ("chain", "ring", "ladder")
FAMILIES = ("generic", "ising_quench", "mfim", "oat")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final-dir", type=Path, default=ROOT / "runs" / "final")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--matched-gnn", action="store_true",
                    help="instead of the perceptron, train the graph networks on the same eight-qubit data only")
    a = ap.parse_args()

    from gnn_qst.evaluation.metrics import hs2
    from gnn_qst.model import count_parameters
    from gnn_qst.model.flat import FlatConfig, FlatMLP
    from gnn_qst.training import TrainConfig, predict_all, train

    data = a.final_dir / "data"
    tr = [GraphDataset.load(data / f"train_{lay}_L8.npz") for lay in LAYOUTS]
    va = [GraphDataset.load(data / f"val_{lay}_L8.npz") for lay in LAYOUTS]
    tests = {fam: GraphDataset.load(data / f"test_chain_L8_{fam}.npz") for fam in FAMILIES}
    final = json.loads((a.final_dir / "results.json").read_text()) if (a.final_dir / "results.json").exists() else None

    cfg = TrainConfig(epochs=a.epochs, batch_size=64, learning_rate=2e-3, weight_decay=1e-4, log_every=5)
    if a.matched_gnn:
        matched_gnn(a, cfg, tr, va, tests)
        return
    out = {"flat": {}, "n_params": None, "graph_networks": {}}
    for seed in range(a.seeds):
        model = FlatMLP(FlatConfig(n_qubits=8, n_edges=56, hidden=a.hidden, depth=3, seed=seed))
        out["n_params"] = count_parameters(model)
        print(f"\n== flat MLP seed {seed}: {out['n_params']} parameters", flush=True)
        cfg.seed = seed
        model, hist = train(model, tr, va, cfg)
        for fam, ds in tests.items():
            p1, p2, _ = predict_all(model, ds)
            out["flat"].setdefault(fam, []).append(
                {"hs2_1": float(hs2(p1, ds.rho1_target).mean()), "hs2_2": float(hs2(p2, ds.rho2_target).mean()),
                 "best_epoch": hist.best_epoch})
            print(f"   {fam:13s} 1q {out['flat'][fam][-1]['hs2_1']:.4f}  2q {out['flat'][fam][-1]['hs2_2']:.4f}",
                  flush=True)
    if final is not None:
        for fam in FAMILIES:
            m = final["tests"][f"chain_L8_{fam}"]["methods"]
            out["graph_networks"][fam] = {name: {k: m[name][k] for k in ("hs2_1", "hs2_2")} for name in m}
    (a.final_dir / "architectures.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {a.final_dir / 'architectures.json'}", flush=True)


def matched_gnn(a, cfg, tr, va, tests):
    """Graph networks (attention, local) trained on exactly the perceptron's training data (eight qubits only)."""
    from gnn_qst.evaluation.metrics import hs2
    from gnn_qst.model import GNNConfig, QubitGNN, count_parameters
    from gnn_qst.training import predict_all, train

    out = {}
    for seed in range(a.seeds):
        for variant in ("attention", "local"):
            model = QubitGNN(GNNConfig(hidden=64, n_layers=3, seed=seed, context=variant, triples=True))
            print(f"\n== {variant} seed {seed} on eight-qubit data: {count_parameters(model)} parameters", flush=True)
            cfg.seed = seed
            model, hist = train(model, tr, va, cfg)
            for fam, ds in tests.items():
                p1, p2, p3 = predict_all(model, ds)
                rec = {f"hs2_{k}": float(hs2(p, getattr(ds, f"rho{k}_target")).mean())
                       for k, p in zip((1, 2, 3), (p1, p2, p3))}
                rec["best_epoch"] = hist.best_epoch
                out.setdefault(variant, {}).setdefault(fam, []).append(rec)
                print(f"   {fam:13s} 2q {rec['hs2_2']:.4f}", flush=True)
    path = a.final_dir / "architectures_matched_gnn.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
