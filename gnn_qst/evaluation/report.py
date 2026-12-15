"""Comparison of the GNN with the stored baselines on one or several datasets.

Three reconstructions of the single-qubit and pair RDMs are compared with the
targets using :func:`gnn_qst.evaluation.metrics.summarize`:

* ``raw``: projected linear inversion of the measured data;
* ``rem``: the same after readout-error mitigation (equal to ``raw`` for datasets
  generated without a calibration run);
* ``gnn``: the network prediction.

:func:`compare_on_dataset` evaluates them on one dataset.
:func:`size_transfer_table` does this for a list of datasets, for example of
increasing L, and returns flat rows with provenance columns, ready for
:func:`format_table` or :func:`save_rows` (CSV or JSON).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

from gnn_qst.data.dataset import GraphDataset
from gnn_qst.evaluation.metrics import summarize
from gnn_qst.model.gnn import QubitGNN
from gnn_qst.training.trainer import predict

#: Reconstructions compared in every report row.
METHODS = ("raw", "rem", "gnn")


def _provenance(ds: GraphDataset, model_id: str | None) -> dict:
    """Return the provenance columns of a result row (dataset, model, ensemble, noise, measurement)."""
    m = ds.meta
    meas = m.get("measurement", {})
    return {
        "dataset_id": ds.dataset_id,
        "file": m.get("file", ""),
        "model_id": model_id or "",
        "ensemble": json.dumps(m.get("sampler", ""))
        if not isinstance(m.get("sampler"), str)
        else m.get("sampler"),
        "noise": m.get("noise_preset", json.dumps(m.get("noise", {}))),
        "target": m.get("target", ""),
        "settings": meas.get("n_settings", ""),
        "shots_per_setting": meas.get("shots", ""),
        "scheme": meas.get("scheme", ""),
        "calibration_shots": meas.get("calibration_shots", 0),
        "shots_used_mean": float(ds.shots_used.mean()),
        "seed": m.get("seed", ""),
    }


def compare_on_dataset(model: QubitGNN, ds: GraphDataset) -> dict:
    """Metrics of the baselines and of the network on one dataset.

    Parameters
    ----------
    model : QubitGNN
        Trained network.
    ds : GraphDataset
        Dataset with targets and stored baselines.

    Returns
    -------
    dict
        Keys ``graph`` (graph name), ``L``, ``n_samples`` and, for each of
        ``raw``, ``rem`` and ``gnn``, the dict returned by
        :func:`~gnn_qst.evaluation.metrics.summarize`.
    """
    p1, p2 = predict(model, ds)
    pairs = ds.graph.pairs
    return {
        "graph": ds.graph.name,
        "L": ds.L,
        "n_samples": len(ds),
        "raw": summarize(ds.rho1_raw, ds.rho2_raw, ds.rho1_target, ds.rho2_target, pairs),
        "rem": summarize(ds.rho1_rem, ds.rho2_rem, ds.rho1_target, ds.rho2_target, pairs),
        "gnn": summarize(p1, p2, ds.rho1_target, ds.rho2_target, pairs),
    }


def size_transfer_table(
    model: QubitGNN, datasets: list[GraphDataset], model_id: str | None = None
) -> list[dict]:
    """One flat comparison row per dataset.

    Parameters
    ----------
    model : QubitGNN
        Trained network.
    datasets : list of GraphDataset
        Datasets to evaluate, e.g. of increasing size L.
    model_id : str, optional
        Identifier stored in the ``model_id`` column.

    Returns
    -------
    list of dict
        Each row holds ``graph``, ``L``, ``n``, the provenance columns, and for every
        method and metric the keys ``<method>_<metric>`` (mean over samples) and
        ``<method>_<metric>_std``.
    """
    rows = []
    for ds in datasets:
        res = compare_on_dataset(model, ds)
        row = {"graph": res["graph"], "L": res["L"], "n": res["n_samples"], **_provenance(ds, model_id)}
        for method in METHODS:
            for k, (m, s) in res[method].items():
                row[f"{method}_{k}"] = m
                row[f"{method}_{k}_std"] = s
        rows.append(row)
    return rows


def format_table(rows: list[dict], metrics=("pair_hs2", "pair_fid"), methods=METHODS) -> str:
    """Plain-text table of baselines and network for selected metrics.

    Parameters
    ----------
    rows : list of dict
        Rows from :func:`size_transfer_table`.
    metrics : tuple of str, optional
        Metric names, e.g. ``"pair_hs2"``.
    methods : tuple of str, optional
        Methods, a subset of :data:`METHODS`.

    Returns
    -------
    str
        One line per row with the mean of every (metric, method) column.
    """
    head = f"{'graph':>10} {'L':>3} " + " ".join(f"{m + ' ' + k:>14}" for m in metrics for k in methods)
    lines = [head, "-" * len(head)]
    for r in rows:
        cells = " ".join(f"{r[f'{k}_{m}']:14.5f}" for m in metrics for k in methods)
        lines.append(f"{r['graph']:>10} {r['L']:>3} {cells}")
    return "\n".join(lines)


def save_rows(rows: list[dict], path: str | Path) -> None:
    """Save rows as JSON if ``path`` ends in ``.json``, otherwise as CSV.

    Parameters
    ----------
    rows : list of dict
        Rows with identical keys; the CSV header is taken from the first row.
    path : str or Path
        Output file.
    """
    path = Path(path)
    if path.suffix == ".json":
        path.write_text(json.dumps(rows, indent=2))
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
