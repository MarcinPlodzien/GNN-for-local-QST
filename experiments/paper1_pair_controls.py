"""Recompute pair controls, connectivity scores and overlap errors on held-out records."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from final import by_distance, mutual_information
from gnn_qst.quantum.paulis import PAULIS, PAULIS2, partial_trace_2q


def distances(ds):
    from scipy.sparse.csgraph import shortest_path

    L = int(ds["graph_L"])
    adj = np.zeros((L, L))
    i, j = ds["device_edges"].T
    adj[i, j] = adj[j, i] = 1
    i, j = ds["graph_edges"].T
    return shortest_path(adj, directed=False, unweighted=True)[i, j].astype(int)


def connected(singles, pairs, edges):
    spin = np.einsum("...ij,aji->...a", singles, PAULIS[1:]).real
    corr = np.einsum("...ij,abji->...ab", pairs, PAULIS2[1:, 1:]).real
    i, j = edges.T
    return corr - spin[:, i, :, None] * spin[:, j, None, :]


def overlap(singles, pairs, edges):
    i, j = edges.T
    return (
        (
            abs(partial_trace_2q(pairs, 0) - singles[:, i]) ** 2
            + abs(partial_trace_2q(pairs, 1) - singles[:, j]) ** 2
        )
        .sum(axis=(-2, -1))
        .mean()
    )


def interval(diff):
    rng = np.random.default_rng(20261214)
    draws = rng.integers(len(diff), size=(10000, len(diff)))
    return np.quantile(diff[draws].mean(1), [0.025, 0.975]).tolist()


def auc(scores, coupled):
    npos = int(coupled.sum())
    ranks = rankdata(scores)
    return (ranks[coupled].sum() - npos * (npos + 1) / 2) / (npos * (~coupled).sum())


def edge_scores(ds, mi, model):
    import jax
    import jax.numpy as jnp
    from gnn_qst.data.features import oriented_triple_nodes

    edges = ds["graph_edges"]
    i, j = edges.T
    s, r = jnp.asarray(np.r_[i, j]), jnp.asarray(np.r_[j, i])
    tn = jnp.asarray(oriented_triple_nodes(ds["triples"]))
    x, e, t = (ds[key][:30] for key in ("node_x", "edge_x", "triple_x"))
    predict = jax.jit(jax.vmap(lambda a, b, c: model.message_weights(a, b, s, r, None, c, tn)[-1].mean(-1)))
    w = np.concatenate([predict(x[k : k + 5], e[k : k + 5], t[k : k + 5]) for k in range(0, len(x), 5)])
    coupled = distances(ds) == 1
    values = {"attention": (w[:, : len(edges)] + w[:, len(edges) :]) / 2, "mi": mi}
    return {
        name: {
            "per_state": float(np.mean([auc(v, coupled) for v in rows])),
            "pooled": float(auc(rows.mean(0), coupled)),
        }
        for name, rows in values.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=ROOT / "runs/final")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from gnn_qst.data import GraphDataset
    from gnn_qst.training import load_model, predict_all

    models = {
        f"{m}_s{k}": load_model(args.run / "models" / f"{m}_s{k}")[0]
        for m in ("attention", "local")
        for k in range(3)
    }
    results = {}
    with np.load(args.run / "per_state_errors.npz") as errors:
        for path in sorted((args.run / "data").glob("test_*.npz")):
            key = path.stem.removeprefix("test_")
            with np.load(path) as ds:
                d = distances(ds)
                edges = ds["graph_edges"]
                i, j = edges.T
                sr, pr = ds["rho1_raw"], ds["rho2_raw"]
                st, pt = ds["rho1_target"], ds["rho2_target"]
                product = np.einsum("npac,npbd->npabcd", sr[:, i], sr[:, j]).reshape(pt.shape)
                sq = (abs(product - pt) ** 2).sum(axis=(-2, -1))
                att, local = (
                    np.mean([errors[f"{key}|{m}_s{k}|hs2_2"] for k in range(3)], axis=0)
                    for m in ("attention", "local")
                )
                mi = mutual_information(pr[:30])
                row = {
                    "product": float(sq.mean()),
                    "product_by_distance": by_distance(sq, d),
                    "product_minus_attention_ci": interval(sq.mean(1) - att),
                    "local_minus_attention_ci": interval(local - att),
                    "mi_raw_by_distance": by_distance(mi, d),
                    "mi_target_by_distance": by_distance(mutual_information(pt), d),
                }
                if key in ("chain_L12_generic", "square_L12_generic"):
                    row["edge_auc"] = edge_scores(ds, mi, models["attention_s0"])
            if key.startswith("chain_L16_") or key == "square_L16_ising_quench":
                data = GraphDataset.load(path)
                ctrue = connected(st, pt, edges)
                row["connected"] = {}
                row["overlap"] = {}

                def measure(name, s, p):
                    err = ((connected(s, p, edges) - ctrue) ** 2).mean(axis=(-2, -1))
                    row["connected"][name] = by_distance(err, d)
                    row["overlap"][name] = float(overlap(s, p, edges))

                measure("raw", sr, pr)
                measure("product", sr, product)
                for name, model in models.items():
                    s, p, _ = predict_all(model, data, batch_size=10)
                    measure(name, s, p)
                del data
            results[key] = row
            print(key, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
