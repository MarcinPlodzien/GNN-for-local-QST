# gnn_qst: local quantum state tomography with graph neural networks

`gnn_qst` reconstructs the one-, two- and three-qubit reduced density matrices (RDMs) of a quantum device from finite-shot measurement outcomes in randomly chosen, known Pauli bases. The network receives neither the qubit layout nor a calibration of the readout; the readout errors and crosstalk of the device enter through the simulated training ensemble, which must represent them. The data are placed on a graph whose nodes are the qubits, whose edges are all pairs and which contains all triples, and a message-passing network corrects the projected linear-inversion estimates of all RDMs at once. Every output is a valid density matrix by construction. Because the same learned functions act on every qubit, pair and triple, a network trained once on small simulated devices applies unchanged to larger devices and to qubit layouts it has never seen. The repository contains the Python package, its tests, the scripts of every numerical experiment of the accompanying paper, and the manuscript with the data behind its figures.

<p align="center">
  <img src="docs/images/fig_scheme.png" alt="(a) Randomized Pauli measurements. (b) Noisy linear-inversion estimates of all qubits, pairs and triples on the complete graph. (c) Learned correction with messages. (d) Valid reduced density matrices on any device. (e) Training and test devices. (f) Network architecture" width="900">
</p>

<p align="center">
  <img src="docs/images/fig_accuracy.png" alt="Error of the reconstructed two- and three-qubit RDMs relative to projected linear inversion versus the number of qubits" width="900">
</p>

*Top: what the network does, the training and test devices and the architecture (Fig. 1 of the paper). Bottom: error of the reconstructed two-qubit (top row) and three-qubit (bottom row) RDMs relative to projected linear inversion on the same data, versus the number of qubits, for four families of test states, for the network with attention messages and the local network without messages (Fig. 2 of the paper). Filled markers are chains, open markers are square lattices, a layout absent from training, and stars are 32-qubit matrix-product-state chains; the networks were trained on devices of at most eight qubits.*

## Key features

- **Measurement data only.** Features are computed from outcome bits and the known measurement bases only. No qubit layout, no readout calibration and no qubit index enter the network.
- **Physical output.** Every RDM is parametrised by a Cholesky vector, so the network returns Hermitian, positive semidefinite, unit-trace matrices for any parameters.
- **Size and layout transfer.** The number of parameters does not depend on the number of qubits or on the graph, and the network is equivariant under relabelling of the qubits.
- **One-, two- and three-body RDMs together.** All qubits, all pairs and (optionally) all triples are reconstructed in one forward pass, with a loss term that rewards consistent marginals.
- **Message-passing variants with identical parameter counts.** Learned attention weights and equal weights over all qubits (both in the paper), a local network without messages (the paper's reference), and sparse top-m attention and weights restricted to the device couplings (not used in the paper).
- **Simulation pipeline.** State ensembles (random circuits, disordered Ising and XXZ ground states, quench dynamics, one-axis twisting), device noise (depolarizing, asymmetric spatially correlated readout errors, crosstalk, basis miscalibration), random Pauli sampling, and matrix-product test states for chains beyond state-vector sizes.
- **Baselines and reference networks.** Projected linear inversion, a fitted shrinkage estimator, optional readout-error mitigation, a flat perceptron on the whole device and a re-implementation of a full-state attention denoiser.
- **Command-line tools** for data generation, training and evaluation, and resumable experiment scripts that reproduce every result of the paper.

## Installation

Python 3.10 or newer is required. From the repository root:

```bash
pip install -e ".[dev,figures,mps]"
```

The extras are optional:

| Extra | Installs | Needed for |
|---|---|---|
| `dev` | pytest, ruff | running the tests and the linter |
| `figures` | matplotlib | `paper/codes_and_data/make_result_figures.py` |
| `mps` | quimb | matrix-product test states (`gnn_qst.quantum.mps`, `experiments/mps_large.py`, `tests/test_mps.py`) |
| `tutorials` | matplotlib, jupyter | the notebooks in [tutorials/](tutorials/README.md) |

The core dependencies are NumPy, SciPy, NetworkX, JAX, Equinox and Optax.

**CPU-only JAX.** Importing `gnn_qst` sets `JAX_PLATFORMS=cpu` before JAX is initialised, so all computations run on the CPU even on a machine with a GPU. Set the environment variable `GNN_QST_ALLOW_GPU=1` before importing the package to leave the platform choice to JAX. If JAX was imported and has already initialised another backend before `gnn_qst`, the package issues a warning; restart the process and import `gnn_qst` first (see [gnn_qst/_jax_setup.py](gnn_qst/_jax_setup.py)).

## Quickstart

### Python example

[examples/quickstart.py](examples/quickstart.py) simulates training data on open chains of four and six qubits, trains an attention network and a local control of identical size with three-qubit RDMs, and compares both with projected linear inversion on chains of four and eight qubits. The network has never seen eight qubits.

```bash
python examples/quickstart.py
```

The core of the example is

```python
import gnn_qst  # selects the CPU backend for JAX
from gnn_qst.data import MeasurementConfig, generate_dataset
from gnn_qst.measurement import NOISE_PRESETS
from gnn_qst.model import GNNConfig, QubitGNN
from gnn_qst.quantum.ensembles import get_sampler
from gnn_qst.quantum.graphs import chain, complete
from gnn_qst.training import TrainConfig, predict_all, train

def make(L, n, seed):
    # all pairs and triples are reconstructed; the chain only sets where states and noise live
    return generate_dataset(complete(L), get_sampler("generic"), n,
                            MeasurementConfig(n_settings=50, shots=10), NOISE_PRESETS["paper"],
                            seed=seed, device_graph=chain(L), triples="all")

train_sets = [make(4, 600, 1), make(6, 600, 2)]
val_sets = [make(4, 100, 3), make(6, 100, 4)]
model = QubitGNN(GNNConfig(hidden=64, n_layers=3, context="attention", triples=True))
model, history = train(model, train_sets, val_sets, TrainConfig(epochs=20, learning_rate=2e-3, weight_decay=1e-4))
rho1, rho2, rho3 = predict_all(model, make(8, 100, 18))   # an eight-qubit device
```

### Command line

Installing the package provides three commands; [scripts/](scripts/) contains wrappers that call the same entry points from a source checkout without installation (`python scripts/generate_data.py ...`, and so on).

```bash
# 1. simulate data: random-circuit states on chains, 50 random settings x 10 shots, noise preset "paper"
gnn-qst-generate --device chain --L 4 --ensemble generic --n 1000 --seed 1 --out data/chain_L4_train.npz
gnn-qst-generate --device chain --L 6 --ensemble generic --n 1000 --seed 2 --out data/chain_L6_train.npz
gnn-qst-generate --device chain --L 4 --ensemble generic --n 100  --seed 3 --out data/chain_L4_val.npz
gnn-qst-generate --device chain --L 6 --ensemble generic --n 100  --seed 4 --out data/chain_L6_val.npz
gnn-qst-generate --device chain --L 8 --ensemble generic --n 100  --seed 5 --out data/chain_L8_test.npz

# 2. train an attention network with three-qubit RDMs
gnn-qst-train --train data/chain_L4_train.npz data/chain_L6_train.npz \
              --val data/chain_L4_val.npz data/chain_L6_val.npz \
              --context attention --triples --epochs 30 --out runs/attention

# 3. compare with projected linear inversion on a larger device
gnn-qst-evaluate --model runs/attention --test data/chain_L8_test.npz --out runs/attention/eval.json
```

Use a different `--seed` for every training, validation and test file. The main options are listed below; `--help` on each command prints all of them.

| Command | Option | Default | Meaning |
|---|---|---|---|
| `gnn-qst-generate` | `--device` | `chain` | device layout: `chain`, `ring`, `ladder`, `complete` |
| | `--L` | required | number of qubits |
| | `--pairs` | `all` | reconstruct `all` pairs or only the `device` couplings |
| | `--triples` | `all` | three-qubit RDMs of `all` triples, `connected` triples of the device, or `none` |
| | `--ensemble`, `--ensemble-params` | `generic`, `{}` | state ensemble (`generic`, `circuit`, `product`, `haar`, `tfim`, `xxz`, `mfim`, `ising_quench`, `oat`, `longrange`, `tfim_mixed`) and its parameters as a JSON dict |
| | `--n` | 1000 | number of samples (states) |
| | `--settings`, `--shots` | 50, 10 | random Pauli settings per state and shots per setting |
| | `--scheme` | `random` | `random` or `covering` settings |
| | `--noise` | `paper` | noise preset (`shot_only`, `readout`, `realistic`, `correlated`, `paper`, `harsh`) |
| | `--target` | `state` | RDMs of the noisy state that is present (`state`) or of the noiseless state (`ideal`) |
| | `--reference-calibration-shots` | 0 | shots per calibration circuit for the optional readout-mitigated baseline (never a network input) |
| | `--seed`, `--out` | required | random seed and output `.npz` file |
| `gnn-qst-train` | `--train`, `--val` | required | one or more dataset files each; sizes and layouts may differ |
| | `--context` | `attention` | message weights: `attention`, `sparse`, `graph` (uniform), `device`, `local` |
| | `--triples` | off | also reconstruct three-qubit RDMs |
| | `--hidden`, `--layers`, `--mlp-depth` | 64, 3, 2 | width of the learned vectors, message-passing rounds, affine layers per perceptron |
| | `--heads`, `--top-m` | 4, 2 | attention heads, senders kept per qubit in the sparse variant |
| | `--epochs`, `--batch`, `--lr`, `--weight-decay` | 30, 64, 2e-3, 1e-4 | optimiser settings |
| | `--w-node`, `--w-triple`, `--w-cons` | 1, 1, 0.1 | loss weights of single-qubit, three-qubit and consistency terms |
| | `--seed`, `--out` | 0, required | initialisation seed and checkpoint directory |
| `gnn-qst-evaluate` | `--model` | required | checkpoint directory |
| | `--test` | required | one or more test dataset files |
| | `--batch` | 32 | prediction batch size (lower it for large devices) |
| | `--out` | none | optional JSON file for the results |

The defaults of `gnn-qst-generate` and `gnn-qst-train` are the settings used in the paper. The library defaults of `GNNConfig` and `TrainConfig` differ (for example `GNNConfig.context="graph"`, `triples=False`), so set them explicitly in Python code. A checkpoint directory contains `model.eqx` (weights), `config.json` (network configuration and training metadata) and, when written by the CLI, `history.json` (losses per epoch).

## Repository layout

```
gnn-local-qst/
├── gnn_qst/                    the Python package
│   ├── __init__.py             package summary; pins JAX to the CPU on import
│   ├── _jax_setup.py           CPU selection and the GNN_QST_ALLOW_GPU override
│   ├── quantum/                quantum primitives (NumPy only)
│   │   ├── paulis.py           Pauli matrices, RDM <-> Pauli-correlator conversions for 1-3 qubits
│   │   ├── states.py           state vectors, gates, reduced density matrices, Haar unitaries
│   │   ├── graphs.py           QubitGraph and factories (chain, ring, ladder, square lattice, complete)
│   │   ├── hamiltonians.py     sparse TFIM and XXZ Hamiltonians and their ground states
│   │   ├── ensembles.py        state samplers (circuits, ground states, quenches, one-axis twisting, mixtures)
│   │   └── mps.py              matrix-product test states for long chains (needs quimb)
│   ├── measurement/            simulated experiments (NumPy only)
│   │   ├── sampling.py         random and covering Pauli settings, outcome sampling, readout calibration
│   │   ├── noise.py            state noise, readout errors, crosstalk, basis miscalibration, NOISE_PRESETS
│   │   └── estimators.py       Pauli correlators, linear inversion, projection, readout mitigation
│   ├── data/
│   │   ├── features.py         node, edge and triple features; real Cholesky parametrisation
│   │   └── dataset.py          GraphDataset, generate_dataset, storage, splitting, batching, provenance
│   ├── model/
│   │   ├── layers.py           MLP, interaction layer with the message-weight variants, triple update
│   │   ├── gnn.py              GNNConfig and QubitGNN (encode, process, decode)
│   │   ├── physical.py         Cholesky vectors -> density matrices, orientation averages, partial traces
│   │   ├── flat.py             flat perceptron on the whole device (reference architecture)
│   │   └── fullstate.py        full-state attention denoiser (reference architecture)
│   ├── training/
│   │   ├── losses.py           Hilbert-Schmidt loss with marginal-consistency terms
│   │   ├── trainer.py          training loop (AdamW, Optax), prediction
│   │   └── checkpoint.py       save_model and load_model
│   ├── evaluation/
│   │   ├── metrics.py          HS distance, fidelity, trace distance, consistency, correlator errors
│   │   ├── baselines.py        fitted shrinkage toward the maximally mixed state
│   │   └── report.py           comparison tables of baselines and network
│   └── cli/                    entry points gnn-qst-generate, gnn-qst-train, gnn-qst-evaluate
├── examples/quickstart.py      train on small chains, test on a larger one
├── scripts/                    CLI wrappers for running from a source checkout
├── experiments/                the numerical experiments of the paper (see experiments/README.md)
├── tests/                      pytest suite
├── docs/                       concept note, module guide, README images
├── tutorials/                  tutorial notebooks (see tutorials/README.md)
├── notebooks/                  companion notebooks of the paper (see notebooks/README.md)
└── paper/                      manuscript, figures, result data and the figure script (see paper/README.md)
```

## How the method works

A longer description with the array conventions is in [docs/concept.md](docs/concept.md) and [docs/architecture.md](docs/architecture.md); the paper gives the full derivation.

**Data.** Each state is measured in M settings; in each setting every qubit is measured in a basis drawn uniformly from X, Y, Z, with N_s shots per setting. For every qubit, pair and triple the package forms conditional means of products of the ±1 outcomes over the shots with matching bases, together with the number of shots behind each mean. Linear inversion of these estimates, followed by projection onto the closest density matrix in the Hilbert-Schmidt norm, gives the raw estimates that the network corrects.

**Graph.** The nodes are the qubits. Every pair enters as two oriented edges and every triple as six oriented triples, so that no ordering of the qubits is singled out. By default all pairs and all triples are reconstructed, which requires no knowledge of the layout.

**Features.** Every input is intensive and carries no qubit index:

| Object | Dimension | Content |
|---|---|---|
| node | 11 | 3 Pauli estimates, 3 basis fractions, shot level, raw Cholesky vector (4) |
| oriented edge | 34 | 9 two-body correlators, 9 basis fractions, raw Cholesky vector (16) |
| oriented triple | 118 | 27 three-body correlators, 27 basis fractions, raw Cholesky vector (64) |

**Message passing.** Encoders map the features to learned vectors. In each of K rounds the triple vectors are updated from their three qubits, the edge vectors from their two qubits, and the qubit vectors from a weighted pair message and the mean of the triples that contain the qubit; every update is residual and followed by layer normalisation. The weights of the pair message are set by `context`:

| `context` | Message weights | Uses the layout |
|---|---|---|
| `attention` | learned softmax over all other qubits, several heads | no |
| `sparse` | learned, restricted to the top-m senders of each qubit | no |
| `graph` | uniform over all other qubits (the *equal-weights* variant of the paper) | no |
| `device` | uniform over the device couplings | yes |
| `local` | none; same parameters, no information exchanged between pairs and triples | no |

All variants have the same parameters, so they differ only in how messages are weighted. In the paper, most of the improvement over linear inversion comes from the local network; messages improve random circuits and quenches further, in particular the correlations of distant qubits, and degrade states whose correlations are absent from training, such as one-axis-twisting states.

**Physical output.** Decoders add corrections to the raw Cholesky vectors of every qubit, oriented edge and oriented triple. A real vector θ of length d² fills a lower-triangular matrix C, and ρ = (CC†/‖θ‖² + εI)/(1 + dε) is a density matrix for every θ. The estimates of the orientations of a pair or triple are mapped back to a common qubit order and averaged. The last layer of every decoder starts at zero, so an untrained network returns the projected linear-inversion estimates.

**Loss.** Training minimises the squared Hilbert-Schmidt distance between predicted and true RDMs, averaged over pairs, plus weighted single-qubit and three-qubit terms and a consistency term that compares the marginals of every pair and triple with the predicted RDMs of its subsets. The optimiser is AdamW from Optax with a cosine learning-rate decay and gradient clipping; the parameters with the lowest validation loss are kept. Mini-batches come from one dataset each, so devices of different sizes and layouts are trained jointly.

## Reproducing the paper

The experiment scripts write to `runs/` (ignored by git) and can be resumed: existing datasets and checkpoints are reused. The full experiments take hours on a multi-core CPU. `final.py`, `budget.py`, `fullstate.py` and `learned_edges.py` accept `--quick`, which runs the whole pipeline on a few samples and writes to a separate `runs/*_quick` directory. Details of every script, its options and outputs are in [experiments/README.md](experiments/README.md).

The [manuscript](paper/main.pdf) and the [data guide](paper/codes_and_data/README.md) identify each figure and table and its input files. Figure 1 is drawn in TikZ. To regenerate Figs. 2 to 4 and the rows of Tables I and II from the supplied data, run the following from the release directory.

    cd paper
    python codes_and_data/make_result_figures.py codes_and_data/data/final
    python codes_and_data/make_table_readout.py codes_and_data/data
    python codes_and_data/make_table_controls.py codes_and_data/data

`python paper/codes_and_data/show_numbers.py` prints every number of the data package as labelled tables (stored in [ALL_NUMBERS.md](paper/codes_and_data/ALL_NUMBERS.md)), and the trained networks of the paper are in `paper/trained_models/`. The companion notebooks in [notebooks/](notebooks/README.md) explain each step of the implementation, from the generation of the data sets through the training to the evaluation.

## Tests

```bash
pytest
```

The suite in [tests/](tests/) checks the quantum primitives, the measurement simulation and estimators, the physical output maps, the equivariance and size independence of the network, the message-weight variants, the triple branch, the matrix-product test states against state vectors, and regressions found in earlier audits. `tests/test_mps.py` requires the `mps` extra. Lint with `ruff check .`.

## Citation

If you use this code, please cite the paper:

```bibtex
@article{Plodzien2026LocalQST,
  author  = {P{\l}odzie{\'n}, Marcin},
  title   = {Graph neural networks for local quantum state tomography},
  journal = {arXiv preprint arXiv:XXXX.XXXXX},
  year    = {2026},
  note    = {arXiv number to be added}
}
```

Citation metadata for the software is in [CITATION.cff](CITATION.cff).

## License

To be added.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).
