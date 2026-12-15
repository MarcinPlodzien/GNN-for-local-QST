"""Comparison with the full-state attention denoiser of Macarone Palmieri et al. (2024) at four qubits.

The full-state network (``gnn_qst.model.fullstate``) needs the full density
matrix, so the comparison is made at L = 4, a size included in the training of
the graph networks of ``experiments/final.py``. Data are generated as in the
final experiment (state mixture, noise preset ``paper``, 50 random settings x 10
shots, no calibration, all pairs and all triples), with the full state recorded
for every sample. For each sample the full-state input is the Cholesky vector of
the projected linear-inversion estimate of the full state, computed from the
stored measurement record, and the target is the full state after local
depolarizing. The trained full-state network is evaluated through the one-, two-
and three-qubit marginals of its output, on the same test states and data as the
graph networks of the final experiment.

Usage:
    python -u experiments/fullstate.py [--seeds 3] [--quick] [--li-only] [--residual]
Writes runs/fullstate/results.json.
"""

import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import gnn_qst  # noqa: E402,F401  (CPU only)
from gnn_qst.data import MeasurementConfig, generate_dataset  # noqa: E402
from gnn_qst.data.features import chol_params  # noqa: E402
from gnn_qst.measurement import NOISE_PRESETS  # noqa: E402
from gnn_qst.measurement.estimators import project_to_physical  # noqa: E402
from gnn_qst.quantum.ensembles import get_sampler, mixture  # noqa: E402
from gnn_qst.quantum.graphs import chain, complete, ladder, ring  # noqa: E402
from gnn_qst.quantum.paulis import PAULIS  # noqa: E402

L = 4
MEAS = MeasurementConfig(n_settings=50, shots=10)
NOISE = "paper"
TRAIN_MIX = {"generic": 0.5, "tfim": 0.25, "xxz": 0.25}
LAYOUTS = {"chain": chain, "ring": ring, "ladder": lambda n: ladder(n // 2)}
FAMILIES = ("generic", "ising_quench", "mfim", "oat")
STRINGS = list(product(range(4), repeat=L))  # Pauli strings, 0 = identity, 1..3 = x, y, z


class RecordingSampler:
    """Wrap a state sampler and keep every state it returns."""

    def __init__(self, base):
        self.base, self.states = base, []
        self.spec = getattr(base, "spec", getattr(base, "__name__", "sampler"))

    def __call__(self, graph, rng, **kw):
        psi = self.base(graph, rng, **kw)
        self.states.append(psi)
        return psi


def make(layout, family, n, seed):
    """Dataset on an L = 4 device together with the list of its states."""
    rec = RecordingSampler(mixture(TRAIN_MIX) if family == "train_mix" else get_sampler(family))
    ds = generate_dataset(complete(L), rec, n, MEAS, NOISE_PRESETS[NOISE], seed=seed,
                          device_graph=LAYOUTS[layout](L), triples="all")
    return ds, np.array(rec.states)


def full_li(settings, bits):
    """Projected linear-inversion estimate of the full state from one measurement record."""
    s = 1.0 - 2.0 * bits.astype(np.float64)  # (M, S, L) outcomes
    rho = np.zeros((2**L, 2**L), complex)
    for P in STRINGS:
        support = [q for q in range(L) if P[q] > 0]
        op = PAULIS[P[0]]
        for q in range(1, L):
            op = np.kron(op, PAULIS[P[q]])
        if not support:
            rho += op
            continue
        match = np.all(settings[:, support] == np.array([P[q] - 1 for q in support]), axis=1)
        if match.any():
            rho += np.prod(s[match][:, :, support], axis=-1).mean() * op
    return project_to_physical(rho / 2**L)


def depolarized(psi, gamma):
    """Full state |psi><psi| after local depolarizing of strength gamma on every qubit."""
    rho = np.outer(psi, psi.conj())
    for q in range(L):
        t = rho.reshape((2,) * (2 * L))
        red = np.trace(t, axis1=q, axis2=L + q)
        full = np.moveaxis(np.einsum("...,ij->...ij", red, np.eye(2) / 2), [2 * L - 2, 2 * L - 1], [q, L + q])
        rho = ((1 - gamma) * t + gamma * full).reshape(2**L, 2**L)
    return rho


def marginal(rho, keep):
    """Reduced density matrices of the qubits in ``keep`` (sorted) for full states (N, 2^L, 2^L)."""
    n = rho.shape[0]
    t = rho.reshape((n,) + (2,) * (2 * L))
    rest = [q for q in range(L) if q not in keep]
    perm = [0] + [1 + q for q in keep] + [1 + q for q in rest] + [1 + L + q for q in keep] + [1 + L + q for q in rest]
    d, r = 2 ** len(keep), 2 ** len(rest)
    return np.einsum("niaja->nij", np.transpose(t, perm).reshape(n, d, r, d, r))


def vectors(ds, states):
    """Raw and target full-state Cholesky vectors of every sample."""
    raw, tgt = [], []
    for k in range(len(ds)):
        settings, bits = ds.measurement_record(k)
        raw.append(chol_params(full_li(settings, bits)))
        tgt.append(chol_params(depolarized(states[k], float(ds.device_depolarizing[k]))))
    return np.array(raw, np.float32), np.array(tgt, np.float32)


def full_li_marginals(tests, out):
    """Errors of the marginals of the projected full-state linear inversion, next to local linear inversion.

    The test sets are the ones of the full comparison (same seeds), so the numbers
    refer to the same states and measurement records. Writes ``full_li.json``.
    """
    from gnn_qst.evaluation.metrics import hs2

    res = {}
    for fam, (ds, _) in tests.items():
        rho = np.array([full_li(*ds.measurement_record(k)) for k in range(len(ds))])
        marg = {1: np.stack([marginal(rho, [q]) for q in range(L)], axis=1),
                2: np.stack([marginal(rho, list(p)) for p in complete(L).pairs], axis=1),
                3: np.stack([marginal(rho, list(t)) for t in ds.triples], axis=1)}
        res[fam] = {f"{src}_hs2_{k}": float(hs2(r, getattr(ds, f"rho{k}_target")).mean())
                    for k in (1, 2, 3)
                    for src, r in (("full_li", marg[k]), ("local_li", getattr(ds, f"rho{k}_raw")))}
        print(fam, {k: round(v, 4) for k, v in res[fam].items()}, flush=True)
    (out / "full_li.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out / 'full_li.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--final-dir", type=Path, default=ROOT / "runs" / "final")
    ap.add_argument("--residual", action="store_true",
                    help="residual full-state network trained with the HS loss of the graph networks (not the reference)")
    ap.add_argument("--li-only", action="store_true",
                    help="only evaluate the marginals of the projected full-state linear inversion (no training)")
    a = ap.parse_args()
    out = ROOT / "runs" / ("fullstate_quick" if a.quick else "fullstate")
    out.mkdir(parents=True, exist_ok=True)
    n_train, n_val, n_test = (60, 20, 10) if a.quick else (1000, 100, 150)
    if a.quick:
        a.epochs, a.seeds = 3, 1

    t0 = time.time()
    seed = 60_000
    train, val, tests = [], [], {}
    for lay in LAYOUTS:
        train.append(make(lay, "train_mix", n_train, seed))
        val.append(make(lay, "train_mix", n_val, seed + 1))
        seed += 2
    for fam in FAMILIES:
        tests[fam] = make("chain", fam, n_test, seed)
        seed += 1
    if a.li_only:
        full_li_marginals(tests, out)
        return
    xtr, ytr = map(np.concatenate, zip(*(vectors(ds, st) for ds, st in train)))
    xva, yva = map(np.concatenate, zip(*(vectors(ds, st) for ds, st in val)))
    print(f"data ready in {time.time() - t0:.0f}s: {len(xtr)} training, {len(xva)} validation states", flush=True)

    # JAX only from here on
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import optax

    from gnn_qst.evaluation.metrics import hs2
    from gnn_qst.model.fullstate import (
        FullStateAttention,
        FullStateConfig,
        fullstate_hs_loss,
        fullstate_loss,
        fullstate_rho,
    )
    from gnn_qst.model.physical import params_to_rho

    if a.residual:
        def loss_fn(model, x, y):
            return fullstate_hs_loss(model, x, params_to_rho(y, 2**L))
    else:
        loss_fn = fullstate_loss
    from gnn_qst.training import load_model, predict_all

    pairs = complete(L).pairs
    triples = tests["generic"][0].triples
    results = {"fullstate": {fam: [] for fam in FAMILIES}, "graph_networks": {}, "baselines": {}}
    for seed in range(a.seeds):
        model = FullStateAttention(FullStateConfig(n_qubits=L, seed=seed, residual=a.residual))
        n_params = sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
        opt = optax.adamw(1e-3, weight_decay=1e-4)
        state = opt.init(eqx.filter(model, eqx.is_array))

        @eqx.filter_jit
        def step(model, state, x, y):
            loss, g = eqx.filter_value_and_grad(loss_fn)(model, x, y)
            upd, state = opt.update(g, state, eqx.filter(model, eqx.is_array))
            return eqx.apply_updates(model, upd), state, loss

        val_loss = eqx.filter_jit(loss_fn)
        rng = np.random.default_rng(seed)
        best, best_model = np.inf, model
        for epoch in range(a.epochs):
            order = rng.permutation(len(xtr))
            for i in range(0, len(order), 64):
                idx = order[i:i + 64]
                model, state, _ = step(model, state, jnp.asarray(xtr[idx]), jnp.asarray(ytr[idx]))
            v = float(val_loss(model, jnp.asarray(xva), jnp.asarray(yva)))
            if v < best:
                best, best_model = v, model
            if epoch % 20 == 0:
                print(f"  seed {seed} epoch {epoch} val {v:.4f}", flush=True)
        print(f"== full-state seed {seed}: {n_params} parameters, best val {best:.4f}", flush=True)
        for fam, (ds, st) in tests.items():
            x, _ = vectors(ds, st)
            rho = np.asarray(fullstate_rho(best_model, jnp.asarray(x)))
            r1 = np.stack([marginal(rho, [q]) for q in range(L)], axis=1)
            r2 = np.stack([marginal(rho, list(p)) for p in pairs], axis=1)
            r3 = np.stack([marginal(rho, list(t)) for t in triples], axis=1)
            results["fullstate"][fam].append({f"hs2_{k}": float(hs2(r, getattr(ds, f"rho{k}_target")).mean())
                                              for k, r in ((1, r1), (2, r2), (3, r3))})
    for fam, (ds, _) in tests.items():
        results["baselines"][fam] = {f"raw_hs2_{k}": float(hs2(getattr(ds, f"rho{k}_raw"),
                                                               getattr(ds, f"rho{k}_target")).mean())
                                     for k in (1, 2, 3)}
        models_dir = a.final_dir / "models"
        if models_dir.exists():
            for ck in sorted(models_dir.iterdir()):
                if not (ck / "model.eqx").exists():
                    continue
                model, _ = load_model(ck)
                preds = predict_all(model, ds)
                results["graph_networks"].setdefault(fam, {})[ck.name] = {
                    f"hs2_{k}": float(hs2(p, getattr(ds, f"rho{k}_target")).mean()) for k, p in zip((1, 2, 3), preds)}
        print(fam, "raw", results["baselines"][fam], "full-state",
              [r["hs2_2"] for r in results["fullstate"][fam]], flush=True)
    name = "results_residual.json" if a.residual else "results.json"
    (out / name).write_text(json.dumps(results, indent=1))
    print(f"wrote {out / name}", flush=True)


if __name__ == "__main__":
    main()
