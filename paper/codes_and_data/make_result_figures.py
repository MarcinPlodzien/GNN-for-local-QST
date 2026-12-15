"""Result figures of the manuscript.

Reads, from a run directory,
    results.json         aggregated errors and errors by device distance (state-vector tests)
    pair_controls.json   product-of-singles errors and connected-correlation errors by distance
and, next to it,
    ../mps_large/results.json   matrix-product-state tests on 32-qubit chains
    ../budget/results.json      measurement-budget study
and writes

    fig_accuracy.pdf   pair and triple error relative to linear inversion vs number of qubits
    fig_distance.pdf   pair error and connected-correlation error vs device distance, 16-qubit chain
    fig_budget.pdf     pair error vs number of measurement settings

Usage:
    python codes_and_data/make_result_figures.py codes_and_data/data/final [--out figures]

Networks are shown as mean and standard deviation over three training seeds.
"""

import argparse
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

STYLE = {
    "raw": dict(color="#6b6b6b", ls="--", marker="s", label="linear inversion"),
    "product": dict(color="#8e5ea2", ls=":", marker="D", label="product of single-qubit states"),
    "attention": dict(color="#2a6fbb", ls="-", marker="o", label="network with messages"),
    "local": dict(color="#e0703a", ls="-", marker="^", label="local network"),
}
FAMILIES = ("generic", "ising_quench", "mfim", "oat")

mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Computer Modern Roman", "CMU Serif", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.unicode_minus": False,
    "font.size": 9, "axes.labelsize": 9.5, "legend.fontsize": 8,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "axes.linewidth": 0.7, "lines.linewidth": 1.3,
    "lines.markersize": 4, "lines.markeredgewidth": 0.9,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
    "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.5,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300,
})


def label(ax, text, x=0.05, y=0.06, ha="left", va="bottom"):
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=9,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))


def seeds_of(methods: dict, variant: str) -> list[str]:
    return [t for t in methods if t.startswith(variant + "_s")]


def stat(methods: dict, name: str, key: str) -> tuple[float, float]:
    if name == "raw":
        return methods[name][key], 0.0
    v = np.array([methods[t][key] for t in seeds_of(methods, name)])
    return float(v.mean()), float(v.std())


def fig_accuracy(res: dict, mps: dict, out: Path) -> None:
    """Rows: two- and three-qubit RDMs. Columns: state families. Chains filled, square lattices open."""
    tests = res["tests"]
    shown = ("attention", "local")
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 2.9), sharex=True, sharey=True)
    for r, k in enumerate((2, 3)):
        for c, fam in enumerate(FAMILIES):
            ax = axes[r, c]
            ax.axhline(1.0, color=STYLE["raw"]["color"], ls="--", lw=0.9)
            for layout, ls, fill in (("chain", "-", True), ("square", "--", False)):
                sel = sorted((t["L"], t) for t in tests.values() if t["layout"] == layout and t["family"] == fam)
                sizes = [L for L, _ in sel]
                for name in shown:
                    st = STYLE[name]
                    m, e = [], []
                    for _, t in sel:
                        raw = t["methods"]["raw"][f"hs2_{k}"]
                        mu, sd = stat(t["methods"], name, f"hs2_{k}")
                        m.append(mu / raw)
                        e.append(sd / raw)
                    ax.errorbar(sizes, m, yerr=e, color=st["color"], ls=ls, marker=st["marker"], capsize=1.5,
                                mfc=st["color"] if fill else "white", mec=st["color"])
            t32 = mps["tests"][f"chain_L32_{fam}"]
            t16 = tests[f"chain_L16_{fam}"]
            for name in shown:
                st = STYLE[name]
                m16 = stat(t16["methods"], name, f"hs2_{k}")[0] / t16["methods"]["raw"][f"hs2_{k}"]
                mu, sd = stat(t32["methods"], name, f"hs2_{k}")
                raw32 = t32["methods"]["raw"][f"hs2_{k}"]
                ax.plot([16, 32], [m16, mu / raw32], color=st["color"], ls=":", lw=0.9)
                ax.errorbar([32], [mu / raw32], yerr=[sd / raw32], color=st["color"], marker="*", ms=6,
                            capsize=1.5, ls="none")
            ax.set_xscale("log", base=2)
            ax.set_xticks([8, 16, 32], ["8", "16", "32"])
            ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
            ax.set_xlim(7.2, 36)
            ax.set_ylim(0, 1.1)
            ax.set_yticks([0, 0.5, 1.0])
            label(ax, f"({'abcdefgh'[4 * r + c]})")
            if c == 0:
                ax.set_ylabel(("pair" if k == 2 else "triple") + " error ratio")
            if r == 1:
                ax.set_xlabel("number of qubits")
    handles = [mpl.lines.Line2D([], [], color=STYLE["raw"]["color"], ls="--", label="linear inversion")]
    handles += [mpl.lines.Line2D([], [], color=STYLE[n]["color"], marker=STYLE[n]["marker"], label=STYLE[n]["label"])
                for n in shown]
    handles += [mpl.lines.Line2D([], [], color="#999999", ls="-", marker="o", label="chain"),
                mpl.lines.Line2D([], [], color="#999999", ls="--", marker="o", mfc="white", label="square lattice"),
                mpl.lines.Line2D([], [], color="#999999", ls="none", marker="*", ms=6, label="chain, matrix-product state")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.06),
               columnspacing=1.0, handletextpad=0.4, handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.6, w_pad=0.4)
    fig.savefig(out / "fig_accuracy.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_distance(res: dict, controls: dict, out: Path, dmax: int = 8) -> None:
    """Sixteen-qubit chain. Top row pair error, bottom row connected-correlation error, vs device distance."""
    tests = res["tests"]
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.4), sharex=True)
    for c, fam in enumerate(FAMILIES):
        key = f"chain_L16_{fam}"
        t, ctl = tests[key], controls[key]
        d = [x for x in sorted(int(x) for x in t["methods"]["raw"]["hs2_2_by_distance"]) if x <= dmax]
        # pair error
        ax = axes[0, c]
        for name in ("raw", "product", "attention", "local"):
            st = STYLE[name]
            if name == "raw":
                m, e = [t["methods"]["raw"]["hs2_2_by_distance"][str(x)] for x in d], None
            elif name == "product":
                m, e = [ctl["product_by_distance"][str(x)] for x in d], None
            else:
                v = np.array([[t["methods"][tag]["hs2_2_by_distance"][str(x)] for x in d]
                              for tag in seeds_of(t["methods"], name)])
                m, e = v.mean(0), v.std(0)
            ax.errorbar(d, m, yerr=e, color=st["color"], ls=st["ls"], marker=st["marker"], capsize=1.5)
        ax.set_ylim(0, 1.12 * ax.get_ylim()[1])
        label(ax, f"({'abcd'[c]})", y=0.55 if fam == "oat" else 0.06)
        # connected-correlation error
        ax = axes[1, c]
        con = ctl["connected"]
        for name in ("raw", "product", "attention", "local"):
            st = STYLE[name]
            if name in ("raw", "product"):
                m, e = [con[name][str(x)] for x in d], None
            else:
                v = np.array([[con[tag][str(x)] for x in d] for tag in seeds_of(con, name)])
                m, e = v.mean(0), v.std(0)
            ax.errorbar(d, m, yerr=e, color=st["color"], ls=st["ls"], marker=st["marker"], capsize=1.5)
        ax.set_ylim(0, 1.12 * ax.get_ylim()[1])
        ax.set_xlabel("distance")
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        label(ax, f"({'efgh'[c]})", y=0.55 if fam == "oat" else 0.06)
    axes[0, 0].set_ylabel("pair error")
    axes[1, 0].set_ylabel("connected-corr. error")
    handles = [mpl.lines.Line2D([], [], color=STYLE[n]["color"], ls=STYLE[n]["ls"], marker=STYLE[n]["marker"],
                                label=STYLE[n]["label"]) for n in ("raw", "product", "attention", "local")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.05),
               columnspacing=1.2, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0, 1, 0.97), h_pad=0.5, w_pad=0.4)
    fig.savefig(out / "fig_distance.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_budget(budget: dict, out: Path) -> None:
    """Pair error vs number of settings with ten shots each, twelve-qubit chains."""
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for fam, ls, fill in (("generic", "-", True), ("mfim", ":", False)):
        for name in ("raw", "attention", "local"):
            st = STYLE[name]
            pts = sorted((v["M"], v["methods"][name]["hs2_2"]) for v in budget["tests"].values()
                         if v["family"] == fam and v["S"] == 10)
            ax.plot(*zip(*pts), color=st["color"], ls=ls, marker=st["marker"],
                    mfc=st["color"] if fill else "white", mec=st["color"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = (10, 25, 50, 100, 200)
    ax.set_xticks(ticks, [str(x) for x in ticks])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.set_xlabel("number of settings $M$")
    ax.set_ylabel("pair error")
    handles = [mpl.lines.Line2D([], [], color=STYLE[n]["color"], marker=STYLE[n]["marker"], label=STYLE[n]["label"])
               for n in ("raw", "attention", "local")]
    handles += [mpl.lines.Line2D([], [], color="#999999", ls="-", marker="o", label="circuits"),
                mpl.lines.Line2D([], [], color="#999999", ls=":", marker="o", mfc="white", label="mixed-field ground states")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.55, 1.2),
               columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout()
    fig.savefig(out / "fig_budget.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "figures")
    a = ap.parse_args()
    res = json.loads((a.run_dir / "results.json").read_text())
    controls = json.loads((a.run_dir / "pair_controls.json").read_text())
    mps = json.loads((a.run_dir.parent / "mps_large" / "results.json").read_text())
    budget = json.loads((a.run_dir.parent / "budget" / "results.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    fig_accuracy(res, mps, a.out)
    fig_distance(res, controls, a.out)
    fig_budget(budget, a.out)
    print(f"wrote figures to {a.out}")


if __name__ == "__main__":
    main()
