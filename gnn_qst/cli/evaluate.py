"""Evaluate a trained checkpoint against the projected-linear-inversion baseline on test datasets.

Prints mean squared Hilbert-Schmidt errors and fidelities of the single-qubit,
pair and (if the model reconstructs them) triple RDMs, for the raw baseline and
the network, one row per dataset.

Example
-------
    gnn-qst-evaluate --model runs/attention \
        --test data/chain_L8_test.npz data/chain_L12_test.npz --out runs/attention/eval.json
"""

import argparse
import json
import os

from gnn_qst.data import GraphDataset
from gnn_qst.evaluation.metrics import fidelity, hs2
from gnn_qst.training import load_model, predict_all


def evaluate(model, ds: GraphDataset, batch_size: int) -> dict:
    """Mean HS² and fidelity per kind of RDM for the raw baseline and the network."""
    pred = predict_all(model, ds, batch_size=batch_size)
    row = {"file": ds.meta.get("file"), "L": ds.L, "n": len(ds)}
    for k, p in zip((1, 2, 3), pred):
        target, raw = getattr(ds, f"rho{k}_target"), getattr(ds, f"rho{k}_raw")
        if target.shape[1] == 0 or p.shape[1] == 0:
            continue
        row[f"raw_hs2_{k}"] = float(hs2(raw, target).mean())
        row[f"gnn_hs2_{k}"] = float(hs2(p, target).mean())
        row[f"raw_fid_{k}"] = float(fidelity(raw, target).mean())
        row[f"gnn_fid_{k}"] = float(fidelity(p, target).mean())
    return row


def main(argv: list[str] | None = None) -> None:
    """Load a checkpoint once and report each test dataset's marginal errors."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="checkpoint directory")
    p.add_argument("--test", nargs="+", required=True, help="test dataset files")
    p.add_argument("--batch", type=int, default=32, help="prediction batch size (lower for large L)")
    p.add_argument("--out", default=None, help="optional .json file for the results")
    a = p.parse_args(argv)

    model, _ = load_model(a.model)
    rows = []
    for f in a.test:
        row = evaluate(model, GraphDataset.load(f), a.batch)
        rows.append(row)
        cells = "  ".join(
            f"{k}: raw {row[f'raw_hs2_{k}']:.4f} gnn {row[f'gnn_hs2_{k}']:.4f}"
            for k in (1, 2, 3)
            if f"raw_hs2_{k}" in row
        )
        print(f"{os.path.basename(f)} (L={row['L']}, n={row['n']})  HS²  {cells}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as fh:
            json.dump(rows, fh, indent=1)
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
