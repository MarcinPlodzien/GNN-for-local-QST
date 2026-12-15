"""Rows of the table of pair errors with readout errors and with shot noise only (sixteen qubits).

Usage:
    python codes_and_data/make_table_readout.py codes_and_data/data
"""
import json
import sys
from pathlib import Path

import numpy as np

data = Path(sys.argv[1])
final = json.loads((data / "final" / "results.json").read_text())["tests"]
rem = json.loads((data / "controls" / "rem.json").read_text())
shot = json.loads((data / "controls" / "shot_only.json").read_text())
COLS = [f"{lay}_L16_{f}" for lay, f in (("chain", "generic"), ("chain", "ising_quench"), ("chain", "mfim"),
                                        ("chain", "oat"), ("square", "ising_quench"), ("square", "mfim"))]


def net(d, key, name):
    return float(np.mean([d[key][f"{name}_s{s}"]["hs2_2"] for s in range(3)]))


rows = [
    ("LI", [final[k]["methods"]["raw"]["hs2_2"] for k in COLS]),
    ("LI, mitigated", [rem[k]["rem"]["hs2_2"] for k in COLS]),
    ("attention", [float(np.mean([final[k]["methods"][f"attention_s{s}"]["hs2_2"] for s in range(3)])) for k in COLS]),
    ("local", [float(np.mean([final[k]["methods"][f"local_s{s}"]["hs2_2"] for s in range(3)])) for k in COLS]),
    ("shot-only LI", [shot[k]["raw"]["hs2_2"] for k in COLS]),
    ("shot-only attention", [net(shot, k, "attention") for k in COLS]),
    ("shot-only local", [net(shot, k, "local") for k in COLS]),
]
for label, v in rows:
    print(f"{label} & " + " & ".join(f"{x:.3f}" for x in v) + " \\\\")
