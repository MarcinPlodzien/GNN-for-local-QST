# Experiments

Each script in this folder runs one numerical experiment end to end: it simulates the datasets, trains the networks and evaluates them. Run the scripts from the repository root, for example `python -u experiments/final.py`. They import the package from the source tree, so installation is optional, but the dependencies must be present (`pip install -e ".[dev,figures,mps]"`).

All outputs go to `runs/` in the repository root, which is ignored by git. The scripts are resumable: dataset files and checkpoints that already exist are reused, so an interrupted run continues where it stopped. Data generation uses NumPy only and runs in a pool of worker processes (`--workers`); JAX is imported afterwards, and all computations run on the CPU. The full runs take hours on a multi-core CPU, and scripts with `--quick` run the same pipeline on a few samples, writing to a separate `runs/*_quick` directory.

The paper uses `final.py`, `budget.py`, `architectures.py` and `fullstate.py`. The results of the paper's runs are stored in [../paper/codes_and_data/data/](../paper/codes_and_data/README.md), and the figures are drawn by [make_result_figures.py](../paper/codes_and_data/make_result_figures.py).

## Overview

| Script | Purpose | Main output | Paper |
|---|---|---|---|
| [final.py](final.py) | main experiment: transfer to larger devices and an unseen layout, message-passing variants | `runs/final/` | Figs. 2 and 3, data package |
| [budget.py](budget.py) | number of settings versus shots per setting | `runs/budget/results.json` | Fig. 4 |
| [architectures.py](architectures.py) | flat perceptron on the whole eight-qubit device | `runs/final/architectures.json` | Table II |
| [fullstate.py](fullstate.py) | full-state attention denoiser at four qubits | `runs/fullstate/` | data package (Sec. IV E) |
| [broad.py](broad.py) | broader training ensemble, same tests as `final.py` | `runs/broad/` | data package (broader training set, Sec. IV C) |
| [learned_edges.py](learned_edges.py) | fixed versus learned message graphs on a chain device | `runs/learned_edges_chain/` | not in the paper |
| [paper1_pair_controls.py](paper1_pair_controls.py) | product-of-singles and connected-correlation errors from the saved test records and networks of `final.py` | `runs/final/pair_controls.json` | Fig. 3, data package |
| [paper1_controls.py](paper1_controls.py) | readout-mitigated linear inversion, shot-noise-only tests and the semidefinite-programming baseline, using the data and networks of `final.py` | `runs/controls/` | Tables I and II |
| [mps_large.py](mps_large.py) | networks of `final.py` on chains of 16 and 32 qubits with matrix-product states | `runs/mps_large/` | Fig. 2 (32-qubit points) |

Run `final.py` first: `architectures.py`, `fullstate.py`, `broad.py` and `mps_large.py` read its test sets, checkpoints or results.

## final.py

Local tomography with all pairs and all triples. Training states are a mixture of random brickwork circuits (`generic`, one half) and, one quarter each, ground states of disordered transverse-field Ising and XXZ models (`tfim`, `xxz`), prepared on open chains, rings and two-leg ladders of 4, 6 and 8 qubits, with noise preset `paper` and 50 random settings of 10 shots. Test devices are chains of 8, 12 and 16 qubits and square lattices of 3x3, 3x4 and 4x4 qubits, a layout absent from training, with four families of test states: generic states, mixed-field Ising quench states, mixed-field Ising ground states and one-axis-twisting states. Four variants with identical parameter counts are trained for every seed: `attention`, `sparse` (not in the paper), `graph` (the equal-weights variant of the paper) and `local`. The baselines are projected linear inversion and a shrinkage estimator fitted on the training data. Pair errors are also recorded as functions of the device distance.

```bash
python -u experiments/final.py              # full run, all phases
python -u experiments/final.py --phase data # only generate the datasets
python -u experiments/final.py --quick      # smoke test
```

| Option | Default | Meaning |
|---|---|---|
| `--phase` | `all` | `data`, `train`, `eval` or `all` |
| `--seeds` | 3 | training seeds per variant |
| `--epochs` | 30 | training epochs |
| `--workers` | 6 | worker processes for data generation |
| `--quick` | off | few samples, one seed, one epoch; writes to `runs/final_quick/` |

Outputs in `runs/final/`: `data/*.npz` (datasets), `models/<variant>_s<seed>/` (checkpoints with `history.json`), `results.json` (aggregated errors, errors by device distance, message weights, mutual information, shrinkage weights), `per_state_errors.npz` (errors of every test state) and `summary.md` (tables of all errors).

## budget.py

The total number of shots is split into M random settings with N_s shots each. The scaling grid fixes N_s = 10 and varies M = 10, 25, 50, 100, 200; the trade-off grid fixes the total at 500 shots and varies (M, N_s) from (500, 1) to (10, 50). Training uses the state mixture and noise of `final.py` on chains and rings of 4, 6 and 8 qubits at every budget of both grids; the variants are `attention` and `local`. Tests use chains of 12 qubits with generic states and mixed-field Ising ground states at every budget, against projected linear inversion and a shrinkage estimator fitted separately for every budget.

```bash
python -u experiments/budget.py
python -u experiments/budget.py --quick
```

| Option | Default | Meaning |
|---|---|---|
| `--epochs` | 30 | training epochs |
| `--workers` | 6 | worker processes for data generation |
| `--quick` | off | smoke test; writes to `runs/budget_quick/` |

Outputs in `runs/budget/`: `data/`, `models/attention/`, `models/local/` and `results.json`. [make_result_figures.py](../paper/codes_and_data/make_result_figures.py) draws Fig. 4 from `results.json` when it finds `budget/results.json` next to the `final` run directory it is given.

## architectures.py

A flat perceptron (`gnn_qst.model.flat.FlatMLP`) receives all node and oriented-edge features of an eight-qubit device as one vector and outputs corrections to all one- and two-qubit Cholesky vectors. Its input size fixes the number of qubits, so it is trained on the eight-qubit training sets of `final.py` (chain, ring and ladder) and tested on the eight-qubit chain test sets of every state family, the same states on which the graph networks of `final.py` are evaluated.

```bash
python -u experiments/architectures.py [--final-dir runs/final] [--seeds 3]
```

| Option | Default | Meaning |
|---|---|---|
| `--final-dir` | `runs/final` | run directory of `final.py` (data, checkpoints, results) |
| `--seeds` | 3 | training seeds |
| `--epochs` | 30 | training epochs |
| `--hidden` | 512 | width of the hidden layers |
| `--matched-gnn` | off | instead of the perceptron, train the graph networks on the same eight-qubit data only |

Output: `<final-dir>/architectures.json` with the mean HS² of one- and two-qubit RDMs of the perceptron per seed, next to the stored values of the graph networks (`architectures_matched_gnn.json` with `--matched-gnn`).

## fullstate.py

Re-implementation of the full-state attention denoiser of Macarone Palmieri et al., Phys. Rev. Research 6, 033248 (2024) (`gnn_qst.model.fullstate`). The network needs the full density matrix, so the comparison is made at four qubits, a size included in the training of `final.py`. Data are generated as in `final.py`, with the full state recorded for every sample. The input of the network is the Cholesky vector of the projected linear-inversion estimate of the full state, computed from the stored measurement record, and the target is the full state after local depolarizing. The trained network is evaluated through the one-, two- and three-qubit marginals of its output, on the same test states as the graph networks.

```bash
python -u experiments/fullstate.py            # train and evaluate the full-state network
python -u experiments/fullstate.py --li-only  # marginals of the full-state linear inversion only
```

| Option | Default | Meaning |
|---|---|---|
| `--seeds` | 3 | training seeds |
| `--epochs` | 200 | training epochs |
| `--final-dir` | `runs/final` | run directory of `final.py` |
| `--li-only` | off | evaluate only the marginals of the projected full-state linear inversion, without training |
| `--residual` | off | residual full-state network trained with the HS loss of the graph networks (not the reference design); writes `results_residual.json` |
| `--quick` | off | smoke test; writes to `runs/fullstate_quick/` |

Outputs in `runs/fullstate/`: `results.json` (network, graph networks and baselines) and, with `--li-only`, `full_li.json`.

## broad.py

Tests whether a broader, still model-agnostic training ensemble removes the failure of message passing on states whose correlations follow another pattern than those of the training states. Two families are added to the training mixture: random circuits with gates on uniformly random qubit pairs (`longrange`) and disordered Ising ground states with a random longitudinal field (`tfim_mixed`). Devices, noise, budget, architecture, optimiser and test sets are those of `final.py`, whose test files are reused, so errors can be compared state by state. The variants are `attention` and `local`.

```bash
python -u experiments/broad.py --phase data [--workers 6]
python -u experiments/broad.py --phase train [--tags attention_s0 local_s0 ...]
python -u experiments/broad.py --phase eval
```

| Option | Default | Meaning |
|---|---|---|
| `--phase` | required | `data`, `train` or `eval` |
| `--tags` | all variants, seeds 0-2 | checkpoints to train, as `<variant>_s<seed>` |
| `--epochs` | 30 | training epochs |
| `--workers` | 6 | worker processes for data generation |

Outputs in `runs/broad/`: `data/`, `models/`, `results.json`, `per_state_errors.npz` and `summary.md`.

## learned_edges.py

Every pair of qubits is reconstructed, while states, crosstalk and spatially correlated readout errors live on the couplings of an open chain. Five variants with identical layers and parameter counts differ only in how messages are aggregated: `device` (mean over the chain couplings), `graph` (mean over all other qubits), `attention`, `sparse` and `local`. Training uses the generic ensemble at 4, 6 and 8 qubits; tests use generic, quench, mixed-field Ising ground and one-axis-twisting states on chains of 6, 8 and 12 qubits. Pair errors are reported for all pairs and separately for chain neighbours and distant pairs, and the mean message weight is recorded as a function of the chain distance.

```bash
python -u experiments/learned_edges.py
python -u experiments/learned_edges.py --quick
```

| Option | Default | Meaning |
|---|---|---|
| `--seeds` | 2 | training seeds per variant |
| `--epochs` | 30 | training epochs |
| `--top-m` | 2 | senders kept per qubit in the sparse variant |
| `--workers` | 6 | worker processes for data generation |
| `--out` | `runs/learned_edges_chain` | output directory |
| `--quick` | off | smoke test; writes to `runs/learned_edges_quick/` |

Outputs: `data/`, `models/`, `results.json` and `summary.md` in the output directory.

## mps_large.py

Applies the trained networks of `final.py` (trained on at most eight qubits) to chains of 16 and 32 qubits. The test states are the four families of `final.py` prepared as matrix-product states (`gnn_qst.quantum.mps`, requires the `mps` extra); devices, noise, budget, features, targets and baselines come from the same pipeline. The 16-qubit chain overlaps the state-vector test of `final.py` and checks consistency. Every chunk of states is generated, evaluated and discarded in one worker process, so the large triple features are never stored; each worker keeps a compact record (settings, outcome bits, device parameters and true RDMs).

```bash
python -u experiments/mps_large.py [--sizes 16 32] [--n 60] [--workers 4]
```

| Option | Default | Meaning |
|---|---|---|
| `--sizes` | 16 32 | chain lengths |
| `--n` | 60 | states per size and family |
| `--workers` | 4 | worker processes |

Outputs in `runs/mps_large/`: `records/`, `results.json`, `per_state_errors.npz` and `summary.md`.

## Command-line tools

For single datasets and models outside these experiments, use the commands `gnn-qst-generate`, `gnn-qst-train` and `gnn-qst-evaluate` described in the [main README](../README.md#command-line). The generator builds chains, rings, ladders and complete graphs; square-lattice devices, as used in `final.py`, are available from Python through `gnn_qst.quantum.graphs.square_lattice`.
