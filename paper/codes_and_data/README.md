# Reproduction of the figures and tables

From the manuscript directory, rebuild the three numerical figures with NumPy and Matplotlib and print the rows of Tables I and II together with the numbers quoted as "data package" in the text.

    python codes_and_data/make_result_figures.py codes_and_data/data/final
    python codes_and_data/make_table_readout.py codes_and_data/data
    python codes_and_data/make_table_controls.py codes_and_data/data

| Manuscript item | Source in this directory |
|---|---|
| Fig. 1, concept, devices and architecture | TikZ sources `figures/fig_concept.tex`, `figures/fig_setup.tex`, `figures/fig_network.tex` |
| Fig. 2, error ratio vs number of qubits | `data/final/results.json`, `data/mps_large/results.json` |
| Fig. 3, pair and connected-correlation error vs distance | `data/final/results.json`, `data/final/pair_controls.json` |
| Fig. 4, measurement budget | `data/budget/results.json` |
| Table I, shot noise and readout bias (16 qubits) | `data/controls/rem.json`, `data/controls/shot_only.json`, printed by `make_table_readout.py` |
| Table II, comparison with other estimators (8-qubit chains) | `data/controls/rem.json`, `data/controls/sdp.json`, `data/final/architectures.json`, `data/final/architectures_matched_gnn.json`, printed by `make_table_controls.py` |
| Table III, parameters | stated in the manuscript |
| "data package" numbers: shrinkage, equal weights, product of single-qubit states, single-qubit errors, broader training set | `data/final/results.json` (columns `graph` = equal weights, `shrink`), `data/final/pair_controls.json`, `data/broad/results.json`, printed by `make_table_controls.py` |
| "data package" numbers: full-state network on four qubits | `data/fullstate/results.json`, `data/fullstate/results_residual.json`, `data/fullstate/full_li.json` |

The simulation and training scripts are in `experiments/` of the repository; `experiments/paper1_controls.py` produces `data/controls/`, and `experiments/paper1_pair_controls.py` recomputes `pair_controls.json` from the saved measurement records and trained networks. The companion notebooks in `notebooks/` walk through data generation, training and evaluation.

## All numbers and trained networks

`show_numbers.py` prints every number of the JSON files in `data/` as labelled tables, one per test set (device size, layout, state family), with networks given as mean ± standard deviation over the three seeds followed by the individual seeds. `--filter chain_L16` keeps only the tables whose label contains the given text, and `--markdown out.md` also writes the tables as Markdown. Its complete output is stored in `ALL_NUMBERS.md`.

    python show_numbers.py
    python show_numbers.py --filter chain_L16
    python show_numbers.py --markdown ALL_NUMBERS.md

The trained networks of the main experiment (network with messages `attention`, equal weights `graph`, local network `local`, seeds 0, 1, 2) are stored in `../trained_models/{variant}_s{seed}/` as `model.eqx` with `config.json` and `history.json`, and are loaded with `gnn_qst.training.load_model`.
