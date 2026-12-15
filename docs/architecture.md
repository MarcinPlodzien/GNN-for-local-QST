# Architecture and data contracts

The package is [gnn_qst](../gnn_qst/). The simulation layers (`quantum`, `measurement`) use NumPy only and do not import JAX, so datasets can be generated in worker processes without initialising JAX. An experiment chooses the distribution of states, the measurement design and the evaluation groups; the reusable functions accept arrays and graph objects. The method itself is described in the [concept note](concept.md).

```mermaid
flowchart TD
    Q[quantum · states, graphs, ensembles, MPS] --> M[measurement · settings, outcome bits, noise, estimators]
    M --> D[data · features, GraphDataset]
    D --> G[model · QubitGNN, reference networks]
    G --> T[training · loss, optimisation, prediction, checkpoints]
    T --> E[evaluation · metrics, shrinkage baseline, reports]
    D --> E
    C[cli · generate, train, evaluate] --> D
    C --> T
    C --> E
```

## Shared conventions

- Qubit zero is the most significant bit of a computational-basis index. Bit zero denotes the +1 eigenvalue, so `|0⟩` is the +1 eigenstate of Z.
- Measurement settings use `0, 1, 2` for `X, Y, Z`. Pauli indices in [paulis.py](../gnn_qst/quantum/paulis.py) use `0, 1, 2, 3` for `I, X, Y, Z`.
- A setting selects one basis per qubit, and a shot measures all qubits once. A correlator of a pair or triple combines only the shots in which its qubits were measured in the required bases; cells that were never measured are filled with zero and have count zero.
- State noise changes the state before measurement. Basis errors, readout flips and crosstalk affect only the recorded outcomes. The default `target="state"` includes depolarizing in the target; `target="ideal"` uses the state before noise.
- Draw separate training, validation and evaluation datasets with different seeds. [check_disjoint](../gnn_qst/data/dataset.py) compares the content fingerprints of two datasets.

## Modules

| Module | Contract |
|---|---|
| [quantum.paulis](../gnn_qst/quantum/paulis.py) | Pauli matrices and conversions between 1-, 2-, 3-qubit RDMs and Pauli correlators |
| [quantum.states](../gnn_qst/quantum/states.py) | State vectors of length `2**L`, gates, reduced density matrices of qubits, pairs and triples |
| [quantum.graphs](../gnn_qst/quantum/graphs.py) | `QubitGraph` (number of qubits, pairs, directed edges, triples) and factories `chain`, `ring`, `ladder`, `square_lattice`, `complete`, `make_graph` |
| [quantum.hamiltonians](../gnn_qst/quantum/hamiltonians.py) | Sparse TFIM and XXZ Hamiltonians on graph couplings, exact ground states |
| [quantum.ensembles](../gnn_qst/quantum/ensembles.py) | State samplers `sampler(graph, rng, **params) -> psi`, `get_sampler`, `mixture` |
| [quantum.mps](../gnn_qst/quantum/mps.py) | `MPSState` test states for chains beyond state-vector sizes (requires quimb); accepted by `generate_dataset` in place of a state vector |
| [measurement.sampling](../gnn_qst/measurement/sampling.py) | Random and covering settings, outcome bits from Born probabilities, readout calibration runs |
| [measurement.noise](../gnn_qst/measurement/noise.py) | `NoiseModel` (parameter ranges), `DeviceNoise` (one drawn device), `NOISE_PRESETS` |
| [measurement.estimators](../gnn_qst/measurement/estimators.py) | Conditional-mean correlators with counts, linear inversion, projection onto density matrices, readout mitigation |
| [data.features](../gnn_qst/data/features.py) | Node, oriented-edge and oriented-triple features; real Cholesky parametrisation |
| [data.dataset](../gnn_qst/data/dataset.py) | `MeasurementConfig`, `generate_dataset`, `GraphDataset` (storage, split, batches, provenance) |
| [model.layers](../gnn_qst/model/layers.py) | `MLP`, `InteractionLayer` with the message-weight modes, `TripleUpdate`, triple messages |
| [model.gnn](../gnn_qst/model/gnn.py) | `GNNConfig`, `QubitGNN`, `batched_apply`, `count_parameters` |
| [model.physical](../gnn_qst/model/physical.py) | Cholesky vectors to density matrices, averages over edge directions and triple orientations, partial traces |
| [model.flat](../gnn_qst/model/flat.py) | `FlatMLP`: perceptron on the whole device, same call signature as `QubitGNN` |
| [model.fullstate](../gnn_qst/model/fullstate.py) | `FullStateAttention`: full-state denoiser and its loss |
| [training.losses](../gnn_qst/training/losses.py) | `rdm_loss`: Hilbert-Schmidt loss with consistency terms |
| [training.trainer](../gnn_qst/training/trainer.py) | `TrainConfig`, `train`, `predict_all`, `predict` |
| [training.checkpoint](../gnn_qst/training/checkpoint.py) | `save_model`, `load_model` |
| [evaluation.metrics](../gnn_qst/evaluation/metrics.py) | HS distance, fidelity, trace distance, consistency, correlator error, `summarize` |
| [evaluation.baselines](../gnn_qst/evaluation/baselines.py) | `fit_shrinkage`, `shrink` |
| [evaluation.report](../gnn_qst/evaluation/report.py) | `compare_on_dataset`, `size_transfer_table`, `format_table`, `save_rows` |
| [cli](../gnn_qst/cli/) | Entry points `gnn-qst-generate`, `gnn-qst-train`, `gnn-qst-evaluate` |

## Datasets and the network

[generate_dataset](../gnn_qst/data/dataset.py) separates the **reconstruction graph**, whose pairs and triples are reconstructed, from the optional **device graph**, on which states are prepared and crosstalk and correlated readout errors act. A complete reconstruction graph can therefore include all pairs of a chain device. The device couplings are available to the network only through `message_mask`, which only the `device` context reads. Calibration outcomes feed only the optional readout-mitigation baseline.

```python
from gnn_qst.data import MeasurementConfig, generate_dataset
from gnn_qst.measurement import NOISE_PRESETS
from gnn_qst.model import GNNConfig, QubitGNN
from gnn_qst.quantum.ensembles import get_sampler
from gnn_qst.quantum.graphs import chain, complete
from gnn_qst.training import TrainConfig, predict_all, train

data = generate_dataset(
    complete(4), get_sampler("generic"), 40,
    MeasurementConfig(n_settings=12, shots=10), NOISE_PRESETS["paper"],
    seed=21, triples="all", device_graph=chain(4),
)
training, validation = data.split(0.8, seed=22)
initial = QubitGNN(GNNConfig(hidden=16, n_layers=1, triples=True))
model, history = train(initial, [training], [validation], TrainConfig(epochs=2, batch_size=8))
rho1, rho2, rho3 = predict_all(model, validation)
settings, bits = validation.measurement_record(0)
```

For `B` samples, `L` qubits, `P` undirected pairs and `T` triples, [features.py](../gnn_qst/data/features.py) and [physical.py](../gnn_qst/model/physical.py) use the following array conventions.

| Array | Shape | Ordering |
|---|---|---|
| `node_x` | `(B, L, 11)` | One row per qubit |
| `edge_x` | `(B, 2P, 34)` | Forward pairs with increasing qubit index, then the reverse edges |
| `triple_x` | `(B, 6T, 118)` | Six permutations, each with a block of T triples |
| `rho1`, `rho2`, `rho3` | `(B, L, 2, 2)`, `(B, P, 4, 4)`, `(B, T, 8, 8)` | One physical RDM per qubit, pair or triple |

A `GraphDataset` also stores the targets (`rho{1,2,3}_target`), the baselines (`rho{1,2,3}_raw`, `rho{1,2,3}_rem`), the RDMs of the noiseless state (`rho{1,2,3}_ideal`), the measurement record (`settings`, packed bits, read back with `measurement_record(k)`), the drawn device parameters, its configuration and a `dataset_id` hash.

Cholesky features store the diagonal followed by the real and imaginary parts of the strict lower triangle. The output maps enforce positivity and unit trace for every RDM. A consistency term penalises disagreement between overlapping RDMs, but global compatibility is not guaranteed. The sparse context uses edge indices to break exact score ties.

Use [predict](../gnn_qst/training/trainer.py) for single-qubit and pair RDMs, or `predict_all` for all three orders. All samples of one dataset share a topology. To mix system sizes or layouts, pass a list of datasets to `train`; every mini-batch is drawn from one dataset. A checkpoint directory contains `config.json` and `model.eqx`, and the training CLI also writes `history.json`.

The defaults of `GNNConfig` (`context="graph"`, `triples=False`) and `TrainConfig` (50 epochs, learning rate 1e-3, weight decay 1e-5) are library defaults. The settings of the paper are the defaults of `gnn-qst-train` and are set explicitly in [experiments/final.py](../experiments/final.py).

## Where to make changes

Add state families to [ensembles.py](../gnn_qst/quantum/ensembles.py) and noise mechanisms or presets to [noise.py](../gnn_qst/measurement/noise.py). Add a new message-weight rule in [layers.py](../gnn_qst/model/layers.py) (and to `MODES`). Keep file paths, run names and reporting decisions in the [experiments](../experiments/README.md) or the CLI, not in the package. The manuscript and the data behind its figures are described in [paper/README.md](../paper/README.md).
