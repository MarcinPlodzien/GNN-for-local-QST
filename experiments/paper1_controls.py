"""Controls for paper 1: readout-mitigated linear inversion, shot-noise-only tests and a
semidefinite-programming (SDP) baseline.

Parts (run in this order; each writes into ``runs/controls/``):

``rem``   Readout-mitigated projected linear inversion on the stored test records of
          ``runs/final`` (chains of 8 and 16 qubits, 4x4 square lattice). The flip
          probabilities are the exact ones of the simulated device (perfect calibration),
          which makes this the strongest version of standard readout-error mitigation.
          Crosstalk is not inverted. Network errors on the same data are read from
          ``runs/final/results.json``.
``gen``   Test data with shot noise only (noise preset ``shot_only``) on the 16-qubit chain and
          4x4 lattice, drawn with the
          seeds of the main tests. The first state of every file coincides with the first
          main test state; the later states differ, because the noise draws consume the
          random-number stream differently.
``eval``  The trained attention and local networks of ``runs/final`` on the
          shot-noise-only tests.
``sdp``   On the 8-qubit chain tests: the set of positive, unit-trace one-, two- and
          three-qubit density matrices that are mutually compatible (every pair is the
          marginal of its triples, every qubit the marginal of its pairs) and closest in
          the summed squared Hilbert-Schmidt distance to the unprojected linear-inversion
          estimates. The positivity and marginal-compatibility constraints are those of
          Wang et al., arXiv:2501.18546, who use them to bound energies. Solved with
          CVXPY and Clarabel, from raw and from readout-mitigated estimates.

CPU only. Usage: python experiments/paper1_controls.py {rem,gen,eval,sdp} [--workers N]
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gnn_qst.data import GraphDataset, MeasurementConfig, generate_dataset  # noqa: E402
from gnn_qst.evaluation.metrics import hs2  # noqa: E402
from gnn_qst.measurement import NOISE_PRESETS  # noqa: E402
from gnn_qst.measurement.estimators import (  # noqa: E402
    estimate_local,
    estimate_triples,
    linear_inversion_rdm3,
    linear_inversion_rdms,
    project_to_physical,
    readout_mitigated,
    readout_mitigated_triples,
)
from gnn_qst.quantum.ensembles import get_sampler  # noqa: E402
from gnn_qst.quantum.graphs import chain, complete, square_lattice  # noqa: E402

FINAL = ROOT / "runs" / "final"
OUT = ROOT / "runs" / "controls"
FAMILIES = ("generic", "ising_quench", "mfim", "oat")
REM_TESTS = [f"{lay}_L{L}_{f}" for lay, L in (("chain", 8), ("chain", 16), ("square", 16)) for f in FAMILIES]
SHOT_TESTS = [f"{lay}_L16_{f}" for lay in ("chain", "square") for f in FAMILIES]
SDP_TESTS = [f"chain_L8_{f}" for f in FAMILIES]
TAGS = [f"{v}_s{s}" for v in ("attention", "local") for s in range(3)]


def li_estimates(ds: GraphDataset, k: int, mitigate: bool):
    """Unprojected linear-inversion estimates (rho1, rho2, rho3) of sample k."""
    settings, bits = ds.measurement_record(k)
    pairs, triples = ds.graph.pairs, ds.triples
    est = estimate_local(bits, settings, pairs)
    te = estimate_triples(bits, settings, triples, est.node_mean)
    if mitigate:
        p01, p10 = ds.device_p01[k].astype(float), ds.device_p10[k].astype(float)
        est = readout_mitigated(est, p01, p10, pairs)
        te = readout_mitigated_triples(te, p01, p10, triples)
    r1, r2 = linear_inversion_rdms(est, pairs)
    return r1, r2, linear_inversion_rdm3(te)


def errors(ds, r1, r2, r3):
    return {
        f"hs2_{k}": float(hs2(r, t).mean())
        for k, r, t in ((1, r1, ds.rho1_target), (2, r2, ds.rho2_target), (3, r3, ds.rho3_target))
    }


# ------------------------------------------------------------------ part rem
def _rem_job(key):
    ds = GraphDataset.load(FINAL / "data" / f"test_{key}.npz")
    raw, rem = [[], [], []], [[], [], []]
    for k in range(len(ds)):
        for store, mit in ((raw, False), (rem, True)):
            for lst, r in zip(store, li_estimates(ds, k, mit)):
                lst.append(project_to_physical(r))
    raw = [np.stack(x) for x in raw]
    rem = [np.stack(x) for x in rem]
    check = float(np.abs(raw[1] - ds.rho2_raw).max())  # reproduces the stored raw estimates
    return key, {"raw": errors(ds, *raw), "rem": errors(ds, *rem), "max_dev_raw_vs_stored": check}


def part_rem(workers):
    final = json.loads((FINAL / "results.json").read_text())["tests"]
    out = {}
    with ProcessPoolExecutor(workers) as ex:
        for key, res in ex.map(_rem_job, REM_TESTS):
            for tag in TAGS:
                res[tag] = {k: final[key]["methods"][tag][k] for k in ("hs2_1", "hs2_2", "hs2_3")}
            out[key] = res
            print(key, "raw", round(res["raw"]["hs2_2"], 4), "rem", round(res["rem"]["hs2_2"], 4),
                  "dev", res["max_dev_raw_vs_stored"], flush=True)
    (OUT / "rem.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------ part gen
def _gen_job(key):
    path = OUT / "data" / f"shot_only_{key}.npz"
    if path.exists():
        return key
    ref = GraphDataset.load(FINAL / "data" / f"test_{key}.npz")
    meta = ref.meta
    layout, L, fam = meta["layout"], ref.L, meta["family"]
    dev = chain(L) if layout == "chain" else square_lattice(4, 4)
    m = meta["measurement"]
    ds = generate_dataset(
        complete(L), get_sampler(fam), len(ref),
        MeasurementConfig(n_settings=m["n_settings"], shots=m["shots"], scheme=m["scheme"]),
        NOISE_PRESETS["shot_only"], seed=meta["seed"], device_graph=dev, triples="all",
        meta={"family": fam, "layout": layout, "noise_preset": "shot_only", "split": "test"},
    )
    ds.save(path)
    return key


def part_gen(workers):
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for key in ex.map(_gen_job, SHOT_TESTS):
            print("generated", key, flush=True)


# ------------------------------------------------------------------ part eval
def part_eval(workers):
    from gnn_qst.training import load_model, predict_all

    models = {tag: load_model(FINAL / "models" / tag)[0] for tag in TAGS}
    out = {}
    for key in SHOT_TESTS:
        ds = GraphDataset.load(OUT / "data" / f"shot_only_{key}.npz")
        res = {"raw": errors(ds, ds.rho1_raw, ds.rho2_raw, ds.rho3_raw)}
        for tag, model in models.items():
            res[tag] = errors(ds, *predict_all(model, ds, batch_size=16))
        out[key] = res
        print(key, " ".join(f"{t} {res[t]['hs2_2']:.4f}" for t in res), flush=True)
        (OUT / "shot_only.json").write_text(json.dumps(out, indent=1))


# ------------------------------------------------------------------ part sdp
def _sdp_state(r1, r2, r3, pairs, triples):
    import cvxpy as cp

    L = len(r1)
    X1 = [cp.Variable((2, 2), hermitian=True) for _ in range(L)]
    X2 = [cp.Variable((4, 4), hermitian=True) for _ in range(len(pairs))]
    X3 = [cp.Variable((8, 8), hermitian=True) for _ in range(len(triples))]
    pidx = {tuple(p): n for n, p in enumerate(pairs.tolist())}
    cons = []
    for X in X1 + X2 + X3:
        cons += [X >> 0, cp.real(cp.trace(X)) == 1]
    for n, (i, j) in enumerate(pairs.tolist()):
        cons += [cp.partial_trace(X2[n], [2, 2], axis=1) == X1[i],
                 cp.partial_trace(X2[n], [2, 2], axis=0) == X1[j]]
    for n, (a, b, c) in enumerate(triples.tolist()):
        cons += [cp.partial_trace(X3[n], [4, 2], axis=1) == X2[pidx[(a, b)]],
                 cp.partial_trace(X3[n], [2, 4], axis=0) == X2[pidx[(b, c)]]]
        # marginal on (a, c): trace out the middle qubit
        Y = cp.partial_trace(X3[n], [2, 2, 2], axis=1)
        cons += [Y == X2[pidx[(a, c)]]]
    obj = sum(cp.sum_squares(cp.real(X - R)) + cp.sum_squares(cp.imag(X - R))
              for Xs, Rs in ((X1, r1), (X2, r2), (X3, r3)) for X, R in zip(Xs, Rs))
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        raise RuntimeError(prob.status)
    get = lambda Xs: np.stack([X.value for X in Xs])
    return get(X1), get(X2), get(X3)


def _sdp_job(args):
    key, k, mitigate = args
    ds = GraphDataset.load(FINAL / "data" / f"test_{key}.npz")
    r1, r2, r3 = li_estimates(ds, k, mitigate)
    return key, k, mitigate, _sdp_state(r1, r2, r3, ds.graph.pairs, ds.triples)


def part_sdp(workers):
    # sanity check of the marginal conventions on the targets
    ds = GraphDataset.load(FINAL / "data" / f"test_{SDP_TESTS[0]}.npz")
    t1, t2, t3 = ds.rho1_target[0], ds.rho2_target[0], ds.rho3_target[0]
    i, j = ds.graph.pairs[0]
    assert np.allclose(np.trace(t2[0].reshape(2, 2, 2, 2), axis1=1, axis2=3), t1[i], atol=1e-5)
    assert np.allclose(np.trace(t2[0].reshape(2, 2, 2, 2), axis1=0, axis2=2), t1[j], atol=1e-5)
    jobs = [(key, k, mit) for key in SDP_TESTS for mit in (False, True)
            for k in range(len(GraphDataset.load(FINAL / "data" / f"test_{key}.npz")))]
    sols = {}
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for n, (key, k, mit, sol) in enumerate(ex.map(_sdp_job, jobs, chunksize=4)):
            sols[(key, mit, k)] = sol
            if n % 100 == 0:
                print(f"  sdp {n}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    out = {}
    for key in SDP_TESTS:
        ds = GraphDataset.load(FINAL / "data" / f"test_{key}.npz")
        res = {}
        for mit, name in ((False, "sdp"), (True, "sdp_rem")):
            r = [np.stack([sols[(key, mit, k)][m] for k in range(len(ds))]) for m in range(3)]
            res[name] = errors(ds, *r)
        out[key] = res
        print(key, {n: round(v["hs2_2"], 4) for n, v in res.items()}, flush=True)
    (OUT / "sdp.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("rem", "gen", "eval", "sdp"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    {"rem": part_rem, "gen": part_gen, "eval": part_eval, "sdp": part_sdp}[a.part](a.workers)
