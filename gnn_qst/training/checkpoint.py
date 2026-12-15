"""Saving and loading trained models.

A checkpoint is a directory containing

* ``model.eqx``: the weights, written with ``equinox.tree_serialise_leaves``;
* ``config.json``: ``{"gnn": <GNNConfig fields>, "extra": <metadata>}``, where the
  :class:`~gnn_qst.model.gnn.GNNConfig` rebuilds the network skeleton and
  ``extra`` holds any JSON-serialisable metadata (training settings, data
  description).

Usage::

    save_model("runs/model_a", model, extra={"train": train_config.to_dict()})
    model, extra = load_model("runs/model_a")
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import equinox as eqx

from gnn_qst.model.gnn import GNNConfig, QubitGNN


def save_model(path: str | Path, model: QubitGNN, extra: dict | None = None) -> Path:
    """Write ``model`` and optional metadata to the checkpoint directory ``path``.

    Both files are first written to a temporary sibling directory and the
    checkpoint is re-loaded from there as a check. Only then is each file moved
    into ``path`` with an atomic rename, so a failed write or check leaves a
    previous checkpoint untouched. Other files already in ``path`` are kept.

    Parameters
    ----------
    path : str or Path
        Checkpoint directory; created, together with its parents, if missing.
    model : QubitGNN
        Model to save.
    extra : dict, optional
        JSON-serialisable metadata; values that are not serialisable are stored
        as their ``str``.

    Returns
    -------
    Path
        The checkpoint directory.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=".ckpt_", dir=path.parent))
    try:
        eqx.tree_serialise_leaves(tmp / "model.eqx", model)
        with open(tmp / "config.json", "w") as f:
            json.dump({"gnn": model.config.to_dict(), "extra": extra or {}}, f, indent=2, default=str)
        load_model(tmp)  # check that the files load before moving them into place
        path.mkdir(exist_ok=True)
        for name in ("model.eqx", "config.json"):
            os.replace(tmp / name, path / name)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return path


def load_model(path: str | Path) -> tuple[QubitGNN, dict]:
    """Rebuild a model from the checkpoint directory ``path``.

    Parameters
    ----------
    path : str or Path
        Directory written by :func:`save_model`.

    Returns
    -------
    model : QubitGNN
        Network with the stored configuration and weights.
    extra : dict
        The stored metadata (empty if none).
    """
    path = Path(path)
    with open(path / "config.json") as f:
        cfg = json.load(f)
    skeleton = QubitGNN(GNNConfig(**cfg["gnn"]))
    model = eqx.tree_deserialise_leaves(path / "model.eqx", skeleton)
    return model, cfg.get("extra", {})
