"""Print every number of the data package as labelled tables.

The script reads all JSON files below ``data/`` and prints, for every test set
(device size L, layout and state family), the errors of all estimators. Networks
trained with three seeds are shown as mean +- standard deviation over the seeds
(population standard deviation, ``numpy.std``); the individual seeds follow in
the same table. Errors are mean squared Hilbert-Schmidt distances to the
targets, ``hs2_1``, ``hs2_2`` and ``hs2_3`` for single qubits, pairs and
triples; ``fid_k`` are mean fidelities.

Usage, from the repository root or from this directory::

    python paper/codes_and_data/show_numbers.py                 # all tables
    python paper/codes_and_data/show_numbers.py --filter chain_L16
    python paper/codes_and_data/show_numbers.py --markdown ALL_NUMBERS.md

``--filter`` keeps only the tables whose label (file and test name) contains the
given text. ``--markdown`` writes the same tables as a Markdown file in addition
to printing them.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
SEED_RE = re.compile(r"^(.*)_s(\d+)$")
VARIANT_NAMES = {
    "raw": "projected linear inversion",
    "shrink": "shrinkage",
    "rem": "readout-mitigated linear inversion",
    "attention": "network with messages",
    "graph": "equal-weights network",
    "local": "local network",
    "sparse": "sparse attention (not in the paper)",
    "flat": "flat perceptron",
    "fullstate": "full-state network",
    "sdp": "semidefinite program",
    "sdp_rem": "semidefinite program, readout-mitigated",
    "product": "product of single-qubit estimates",
}


# ---------------------------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------------------------
def fmt(v) -> str:
    """Format one number: five decimals, scientific notation for very small values."""
    if v is None:
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    v = float(v)
    if v == 0.0 or 1e-3 <= abs(v) < 1e4:
        return f"{v:.5f}"
    return f"{v:.3e}"


def fmt_ms(values) -> str:
    """Mean +- standard deviation over seeds."""
    a = np.asarray(values, float)
    return f"{a.mean():.5f} ± {a.std():.5f}"


class Report:
    """Collects headings and tables and renders them as text or Markdown."""

    def __init__(self, filt: str | None):
        self.filt = filt
        self.items: list[tuple] = []

    def keep(self, label: str) -> bool:
        return self.filt is None or self.filt in label

    def heading(self, level: int, text: str):
        self.items.append(("h", level, text))

    def note(self, text: str):
        self.items.append(("n", text))

    def table(self, label: str, title: str, header: list[str], rows: list[list[str]]):
        if rows and self.keep(label):
            self.items.append(("t", title, header, rows))

    def _prune(self):
        # keep a heading and its notes only if a table follows inside its section
        out, stack = [], []          # stack entries: [heading, notes, emitted]
        for it in self.items:
            if it[0] == "h":
                while stack and stack[-1][0][1] >= it[1]:
                    stack.pop()
                stack.append([it, [], False])
            elif it[0] == "n":
                if stack and stack[-1][2]:
                    out.append(it)
                elif stack:
                    stack[-1][1].append(it)
                else:
                    out.append(it)
            else:
                for entry in stack:
                    if not entry[2]:
                        out.append(entry[0])
                        out.extend(entry[1])
                        entry[2] = True
                out.append(it)
        return out

    def text(self) -> str:
        lines = []
        for it in self._prune():
            if it[0] == "h":
                bar = "=" if it[1] <= 2 else "-"
                lines += ["", it[2], bar * len(it[2])]
            elif it[0] == "n":
                lines += [it[1]]
            else:
                _, title, header, rows = it
                widths = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
                lines += ["", title]
                lines.append("  ".join(str(h).ljust(w) for h, w in zip(header, widths)))
                lines.append("  ".join("-" * w for w in widths))
                for r in rows:
                    lines.append("  ".join(str(c).ljust(w) for c, w in zip(r, widths)))
        return "\n".join(lines).lstrip("\n") + "\n"

    def markdown(self) -> str:
        lines = ["# All numbers of the data package", "",
                 "Generated by `show_numbers.py` from the JSON files in `data/`. Errors are mean squared "
                 "Hilbert–Schmidt distances (`hs2_1`, `hs2_2`, `hs2_3` for single qubits, pairs and triples), "
                 "`fid_k` mean fidelities. Networks trained with three seeds are given as mean ± standard "
                 "deviation over the seeds, followed by the individual seeds.", ""]
        for it in self._prune():
            if it[0] == "h":
                lines += ["", "#" * (it[1] + 1) + " " + it[2], ""]
            elif it[0] == "n":
                lines += [it[1], ""]
            else:
                _, title, header, rows = it
                lines += [f"**{title}**", "", "| " + " | ".join(header) + " |",
                          "|" + "|".join("---" for _ in header) + "|"]
                lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
                lines.append("")
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
# generic tables of methods
# ---------------------------------------------------------------------------------------------
def group_methods(methods: dict) -> "OrderedDict[str, list[tuple[str, dict]]]":
    """Group entries 'name_sK' of one method trained with several seeds under 'name'."""
    groups: OrderedDict[str, list] = OrderedDict()
    for key, val in methods.items():
        m = SEED_RE.match(key)
        base = m.group(1) if m else key
        groups.setdefault(base, []).append((key, val))
    return groups


def scalar_columns(entries) -> list[str]:
    cols = []
    for _, val in entries:
        for k, v in val.items():
            if not isinstance(v, (dict, list)) and k not in cols:
                cols.append(k)
    return cols


def methods_table(rep: Report, label: str, title: str, methods: dict):
    """One row per method; seeded methods give a mean +- std row and one row per seed."""
    methods = {k: v for k, v in methods.items() if isinstance(v, dict)}
    if not methods:
        return
    groups = group_methods(methods)
    cols = scalar_columns([e for g in groups.values() for e in g])
    rows = []
    for base, entries in groups.items():
        name = VARIANT_NAMES.get(base, base)
        if len(entries) > 1 or SEED_RE.match(entries[0][0]):
            rows.append([f"{name} [{base}], mean ± std over {len(entries)} seeds"]
                        + [fmt_ms([e[1][c] for e in entries]) if all(c in e[1] for e in entries) else "-" for c in cols])
            for key, val in entries:
                rows.append([f"    {key}"] + [fmt(val.get(c)) for c in cols])
        else:
            rows.append([f"{name} [{base}]"] + [fmt(entries[0][1].get(c)) for c in cols])
    rep.table(label, title, ["method"] + cols, rows)


def by_distance_table(rep: Report, label: str, title: str, series: dict):
    """Rows: methods (seeds averaged), columns: distance on the device."""
    series = {k: v for k, v in series.items() if isinstance(v, dict) and v}
    if not series:
        return
    dists = sorted({int(d) for v in series.values() for d in v}, key=int)
    groups = group_methods(series)
    rows = []
    for base, entries in groups.items():
        name = f"{base} (mean of {len(entries)} seeds)" if len(entries) > 1 else entries[0][0]
        vals = []
        for d in dists:
            xs = [e[1][str(d)] for e in entries if str(d) in e[1]]
            vals.append(fmt(np.mean(xs)) if xs else "-")
        rows.append([name] + vals)
    rep.table(label, title, ["distance"] + [str(d) for d in dists], rows)


def test_name(key: str, t: dict) -> str:
    return f"{key}  (L = {t.get('L', '?')}, layout {t.get('layout', '?')}, family {t.get('family', '?')}, n = {t.get('n', '?')} states)"


def tests_section(rep: Report, fname: str, tests: dict):
    for key, t in tests.items():
        label = f"{fname} | {key}"
        if not rep.keep(label):
            continue
        rep.heading(3, test_name(key, t))
        methods = t.get("methods", {})
        methods_table(rep, label, "errors per method", methods)
        bd = {m: v["hs2_2_by_distance"] for m, v in methods.items() if isinstance(v, dict) and "hs2_2_by_distance" in v}
        by_distance_table(rep, label, "pair error hs2_2 by distance on the device", bd)
        if "mi_by_distance" in t:
            by_distance_table(rep, label, "mutual information of the pairs by distance (target: all states; raw: first 30 states)", t["mi_by_distance"])
        if "weights_by_distance" in t:
            by_distance_table(rep, label, "mean pair-message weight by distance (seed 0, last round, mean over heads)", t["weights_by_distance"])


# ---------------------------------------------------------------------------------------------
# sections of the data package
# ---------------------------------------------------------------------------------------------
def load(rel):
    path = os.path.join(DATA, rel)
    return json.load(open(path)) if os.path.exists(path) else None


def section_final(rep: Report):
    res = load("final/results.json")
    if res is None:
        return
    rep.heading(1, "Main experiment (data/final/results.json): Figs. 2 and 3, Tables I and II")
    rep.table("final/results.json | shrinkage", "shrinkage weights fitted on the training set",
              ["RDM size k", "lambda"], [[k, fmt(v)] for k, v in res["shrinkage"].items()])
    tests_section(rep, "final/results.json", res["tests"])


def section_mps(rep: Report):
    res = load("mps_large/results.json")
    if res is None:
        return
    rep.heading(1, "Matrix-product-state chains (data/mps_large/results.json): Fig. 2, stars")
    tests_section(rep, "mps_large/results.json", res["tests"])
    final = load("final/results.json")
    if final:
        rows = []
        for key, t in res["tests"].items():
            if key in final["tests"]:
                for var in ("attention", "local"):
                    for k in (1, 2, 3):
                        c = f"hs2_{k}"
                        a = [v[c] for m, v in t["methods"].items() if m.startswith(var + "_s") and c in v]
                        b = [v[c] for m, v in final["tests"][key]["methods"].items() if m.startswith(var + "_s") and c in v]
                        if a and b:
                            rows.append([key, var, c, fmt(np.mean(a)), fmt(np.mean(b)), fmt(np.mean(a) / np.mean(b))])
        rep.table("mps_large/results.json | mps_vs_statevector", "16-qubit chains: matrix-product vs state-vector test states (means over seeds)",
                  ["test", "network", "error", "MPS", "state vector", "ratio"], rows)


def section_broad(rep: Report):
    res = load("broad/results.json")
    if res is None:
        return
    rep.heading(1, "Broader training set (data/broad/results.json): Sec. IV C")
    rep.table("broad/results.json | mix", "mixture of the broader training set", ["family", "fraction"],
              [[k, fmt(v)] for k, v in res["mix"].items()])
    tests_section(rep, "broad/results.json", res["tests"])


def section_budget(rep: Report):
    res = load("budget/results.json")
    if res is None:
        return
    rep.heading(1, "Measurement budget (data/budget/results.json): Fig. 4")
    rep.note(f"scaling grid (M, N_s): {res['scaling']};  trade-off grid (M, N_s): {res['tradeoff']}. "
             "One network per variant, trained on all budgets together; 100 test states per budget on 12-qubit chains.")
    rep.table("budget/results.json | shrinkage", "shrinkage weights per budget", ["budget", "lambda_1", "lambda_2", "lambda_3"],
              [[b, fmt(v["1"]), fmt(v["2"]), fmt(v["3"])] for b, v in res["shrinkage"].items()])
    for fam in sorted({t["family"] for t in res["tests"].values()}):
        tests = {k: t for k, t in res["tests"].items() if t["family"] == fam}
        methods = list(next(iter(tests.values()))["methods"].keys())
        for c in ("hs2_1", "hs2_2", "hs2_3"):
            rows = [[f"M={t['M']}, N_s={t['S']}", t["N"]] + [fmt(t["methods"][m].get(c)) for m in methods] for t in tests.values()]
            rep.table(f"budget/results.json | {fam} | {c}", f"family {fam}: {c}", ["budget", "N"] + methods, rows)


def section_controls(rep: Report):
    rep.heading(1, "Controls (data/controls/): Tables I and II")
    rem = load("controls/rem.json")
    if rem:
        rep.heading(2, "Readout mitigation with the exact flip probabilities (rem.json)")
        for key, t in rem.items():
            label = f"controls/rem.json | {key}"
            methods_table(rep, label, f"{key}", {k: v for k, v in t.items() if isinstance(v, dict)})
            if rep.keep(label) and "max_dev_raw_vs_stored" in t:
                rep.note(f"{key}: largest deviation of the recomputed raw errors from the stored ones = {fmt(t['max_dev_raw_vs_stored'])}")
    sdp = load("controls/sdp.json")
    if sdp:
        rep.heading(2, "Semidefinite program (sdp.json)")
        for key, t in sdp.items():
            methods_table(rep, f"controls/sdp.json | {key}", key, t)
    so = load("controls/shot_only.json")
    if so:
        rep.heading(2, "Shot-noise-only test sets (shot_only.json)")
        for key, t in so.items():
            methods_table(rep, f"controls/shot_only.json | {key}", key, t)


def section_architectures(rep: Report):
    arch = load("final/architectures.json")
    if arch:
        rep.heading(1, "Flat perceptron on eight-qubit chains (data/final/architectures.json): Table II")
        rep.note(f"parameters of the perceptron: {arch['n_params']}")
        for fam, seeds in arch["flat"].items():
            methods_table(rep, f"final/architectures.json | flat | chain_L8_{fam}", f"perceptron, chain_L8_{fam}",
                          {f"flat_s{i}": v for i, v in enumerate(seeds)})
        for fam, t in arch["graph_networks"].items():
            methods_table(rep, f"final/architectures.json | graph_networks | chain_L8_{fam}",
                          f"graph networks of the main experiment on the same test set, chain_L8_{fam}", t)
    mg = load("final/architectures_matched_gnn.json")
    if mg:
        rep.heading(1, "Graph networks trained on eight-qubit data only (data/final/architectures_matched_gnn.json): Table II")
        for fam in mg["attention"]:
            methods = {f"{var}_s{i}": v for var in mg for i, v in enumerate(mg[var][fam])}
            methods_table(rep, f"final/architectures_matched_gnn.json | chain_L8_{fam}", f"chain_L8_{fam}", methods)


def section_fullstate(rep: Report):
    rep.heading(1, "Full-state network on four-qubit chains (data/fullstate/): Sec. IV E")
    rep.note("The graph networks in these tables are the networks of the main experiment (trained on 4 to 8 qubits), "
             "evaluated on the same 150 four-qubit chain test states per family as the full-state network.")
    for fname, title in (("fullstate/results.json", "loss of the reference"),
                         ("fullstate/results_residual.json", "residual version, Hilbert-Schmidt loss")):
        res = load(fname)
        if res is None:
            continue
        rep.heading(2, f"{title} ({os.path.basename(fname)})")
        for fam in res["fullstate"]:
            methods = {f"fullstate_s{i}": v for i, v in enumerate(res["fullstate"][fam])}
            methods.update(res["graph_networks"][fam])
            b = res["baselines"][fam]
            methods["raw"] = {k.replace("raw_", ""): v for k, v in b.items()}
            methods_table(rep, f"{fname} | chain_L4_{fam}", f"chain_L4_{fam}", methods)
    fl = load("fullstate/full_li.json")
    if fl:
        rep.heading(2, "Projected linear inversion of the full state vs of every RDM (full_li.json)")
        rows = [[fam] + [fmt(v[f"{w}_li_hs2_{k}"]) for k in (1, 2, 3) for w in ("full", "local")] for fam, v in fl.items()]
        rep.table("fullstate/full_li.json", "marginals of the projected full-state estimate vs projected RDM estimates",
                  ["family"] + [f"{w} hs2_{k}" for k in (1, 2, 3) for w in ("full", "local")], rows)


def section_pairs(rep: Report):
    pc = load("final/pair_controls.json")
    if pc is None:
        return
    rep.heading(1, "Product of single-qubit estimates and connected correlations (data/final/pair_controls.json): Fig. 3")
    rows = []
    for key, t in pc.items():
        if rep.keep(f"final/pair_controls.json | {key}"):
            ci = lambda name: (f"[{fmt(t[name][0])}, {fmt(t[name][1])}]" if name in t else "-")
            rows.append([key, fmt(t.get("product")), ci("product_minus_attention_ci"), ci("local_minus_attention_ci")])
    rep.table("final/pair_controls.json | summary", "pair error of the product estimate and 95% bootstrap intervals of error differences",
              ["test", "product hs2_2", "product - attention", "local - attention"], rows)
    for key, t in pc.items():
        label = f"final/pair_controls.json | {key}"
        if not rep.keep(label):
            continue
        rep.heading(3, key)
        series = {k.replace("_by_distance", ""): v for k, v in t.items() if k.endswith("_by_distance")}
        by_distance_table(rep, label, "by distance on the device (product: pair error; mi: mutual information)", series)
        if "connected" in t:
            by_distance_table(rep, label, "connected-correlation error by distance, Eq. (20) (mean squared deviation over a, b)", t["connected"])
        if "overlap" in t:
            rows = [[m, fmt(v)] for m, v in t["overlap"].items()]
            rep.table(label, "marginal mismatch: squared HS distance of both single-qubit marginals of every pair from the single-qubit RDMs, summed, mean over pairs and states", ["method", "value"], rows)
        if "edge_auc" in t:
            rows = [[m] + [fmt(v.get(c)) for c in ("per_state", "pooled")] for m, v in t["edge_auc"].items()]
            rep.table(label, "area under the curve for the identification of device couplings", ["score", "per state", "pooled"], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--filter", default=None, help="show only tables whose label contains this text, e.g. chain_L16")
    ap.add_argument("--markdown", default=None, help="also write the tables as Markdown to this file")
    args = ap.parse_args()
    rep = Report(args.filter)
    for section in (section_final, section_mps, section_broad, section_budget, section_controls,
                    section_architectures, section_fullstate, section_pairs):
        section(rep)
    print(rep.text())
    if args.markdown:
        with open(args.markdown, "w") as f:
            f.write(rep.markdown())
        print(f"wrote {args.markdown}")


if __name__ == "__main__":
    main()
