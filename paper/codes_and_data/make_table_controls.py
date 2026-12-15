"""Rows of the appendix table of controls (sixteen-qubit chains and 4x4 square lattices),
and the rows of the eight-qubit block of the table of other estimators added by the controls.

Usage:
    python codes_and_data/make_table_controls.py codes_and_data/data
Prints LaTeX table rows: mean squared Hilbert-Schmidt errors, networks averaged over three seeds.
"""
import json
import sys
from pathlib import Path

import numpy as np

data = Path(sys.argv[1])
final = json.loads((data / "final" / "results.json").read_text())["tests"]
controls = json.loads((data / "final" / "pair_controls.json").read_text())
broad = json.loads((data / "broad" / "results.json").read_text())["tests"]
rem = json.loads((data / "controls" / "rem.json").read_text())
shot = json.loads((data / "controls" / "shot_only.json").read_text())
sdp = json.loads((data / "controls" / "sdp.json").read_text())
COLS = [("chain", "generic"), ("chain", "ising_quench"), ("chain", "mfim"), ("chain", "oat"),
        ("square", "ising_quench"), ("square", "mfim")]
FAMS = ("generic", "ising_quench", "mfim", "oat")


def value(tests, layout, fam, name, k):
    m = tests[f"{layout}_L16_{fam}"]["methods"]
    if name in ("raw", "shrink"):
        return m[name][f"hs2_{k}"]
    return float(np.mean([m[t][f"hs2_{k}"] for t in m if t.startswith(name + "_s")]))


def flat(tests, layout, fam, name, k, L=16):
    m = tests[f"{layout}_L{L}_{fam}"]
    if name in m:
        return m[name][f"hs2_{k}"]
    return float(np.mean([m[f"{name}_s{s}"][f"hs2_{k}"] for s in range(3)]))


def row(label, cells):
    print(f"{label} & " + " & ".join(f"{c:.4f}" for c in cells) + " \\\\")


for k, block in ((1, "single qubits"), (2, "pairs")):
    print(f"% {block}")
    row("linear inversion", [value(final, lay, f, "raw", k) for lay, f in COLS])
    row("readout-mitigated inversion", [flat(rem, lay, f, "rem", k) for lay, f in COLS])
    if k == 2:
        row("product of singles", [controls[f"{lay}_L16_{f}"]["product"] for lay, f in COLS])
        row("shrinkage", [value(final, lay, f, "shrink", k) for lay, f in COLS])
    for label, name in (("attention", "attention"), ("equal weights", "graph"), ("local", "local")):
        row(label, [value(final, lay, f, name, k) for lay, f in COLS])
    if k == 2:
        for label, name in (("attention, broader set", "attention"), ("local, broader set", "local")):
            row(label, [value(broad, lay, f, name, k) for lay, f in COLS])
for k, block in ((1, "single qubits, shot noise only"), (2, "pairs, shot noise only")):
    print(f"% {block}")
    for label, name in (("linear inversion", "raw"), ("attention", "attention"), ("local", "local")):
        row(label, [flat(shot, lay, f, name, k) for lay, f in COLS])

print("% eight-qubit chain, pairs (table of other estimators), three decimals")
for label, src, name in (("readout-mitigated inversion", rem, "rem"), ("semidefinite program", sdp, "sdp"),
                         ("semidefinite program, mitigated", sdp, "sdp_rem")):
    print(f"{label} & " + " & ".join(f"{src[f'chain_L8_{f}'][name]['hs2_2']:.3f}" for f in FAMS) + " \\\\")
print("% eight-qubit chain, triples (data package only)")
for label, src, name in (("linear inversion", rem, "raw"), ("semidefinite program", sdp, "sdp"),
                         ("semidefinite program, mitigated", sdp, "sdp_rem"), ("attention", rem, "attention"),
                         ("local", rem, "local")):
    print(f"% {label} & " + " & ".join(f"{flat(src, 'chain', f, name, 3, L=8):.3f}" for f in FAMS))
