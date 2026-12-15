# Local tomography of quantum devices with a graph neural network

This note describes what `gnn_qst` computes and why. The [module guide](architecture.md) gives the input and output contracts of every module and the array conventions, and the manuscript in [../paper/main.tex](../paper/main.tex) gives the full derivation.

## 1. What is reconstructed

For a state ρ of L qubits the package reconstructs the reduced density matrices (RDMs)

- ρ_i of every qubit,
- ρ_ij of every pair (all L(L−1)/2 pairs by default),
- ρ_ijk of every triple (all L(L−1)(L−2)/6 triples, optional).

They fix every one-, two- and three-body observable: energies of local Hamiltonians, correlation functions and few-body entanglement.

## 2. Data: a device measured in random Pauli bases

In each of M settings every qubit is measured in a basis drawn uniformly from {x, y, z}, with S shots per setting (`gnn_qst.measurement.sampling`). The data are the outcome bits and the known bases, nothing else. Neither the qubit layout nor any readout calibration is used. For every qubit, pair and triple the package forms conditional means of products of outcomes (`gnn_qst.measurement.estimators`),

    ⟨σ_a^i⟩             ≈ mean of s_i over shots with basis a on qubit i,
    ⟨σ_a^i σ_b^j⟩       ≈ mean of s_i s_j over shots with bases (a, b) on (i, j),
    ⟨σ_a^i σ_b^j σ_c^k⟩ ≈ mean of s_i s_j s_k over shots with bases (a, b, c),

with s = ±1 and the shot counts behind each estimate (about N/3, N/9 and N/27 for N = MS shots). Cells that were never measured are set to zero. Linear inversion turns the estimates into Hermitian, unit-trace matrices, which are projected onto density matrices in the Frobenius norm (Smolin, Gambetta, Smith, Phys. Rev. Lett. 108, 070502 (2012)). The result is the raw estimate ρ^raw. Every dataset stores the full measurement record (settings and bits), so all features can be recomputed.

## 3. Noise

State noise is part of the state: local depolarizing of strength γ per qubit and, optionally, global depolarizing. Measurement noise is not part of the state: asymmetric readout flips p01 and p10 per qubit, spatially correlated along the device; crosstalk, i.e. joint flips of the outcomes of coupled qubits; and, in some presets, a small miscalibration of the basis change (`gnn_qst.measurement.noise`). The preset `paper` contains depolarizing, correlated readout errors and crosstalk with ideal basis changes. A fresh device is drawn for every sample.

The target is the RDM of the state that is present (`target="state"`, the default), which includes depolarizing and excludes measurement noise. With `target="ideal"` the target is the noiseless state, which turns the task into error mitigation. Without calibration, a symmetric readout flip q cannot be told apart from depolarizing of strength 2q in a single data set, so the network removes measurement noise according to the distribution of devices it was trained on.

## 4. Graph and network

Qubits are nodes. Every pair enters as two oriented edges, and every triple as six oriented triples. Inputs are intensive and carry no qubit index (`gnn_qst.data.features`):

- node: 3 Bloch estimates, 3 basis fractions, shot level, raw Cholesky vector (4); 11 numbers;
- oriented edge: 9 correlators, 9 basis fractions, raw Cholesky vector (16); 34 numbers;
- oriented triple: 27 correlators, 27 basis fractions, raw Cholesky vector (64); 118 numbers.

The network follows the encode-process-decode pattern (`gnn_qst.model.gnn`, `gnn_qst.model.layers`):

    h_i, e_ij, t_ijk ← encoders(inputs)
    repeat K times:
        t_ijk ← LN(t_ijk + φ_t[t_ijk, h_i, h_j, h_k])
        e_ij  ← LN(e_ij + φ_e[e_ij, h_i, h_j])
        μ_j   = Σ_i w_ij e_ij                (pair message, per attention head)
        ν_j   = mean of t over the oriented triples containing j
        h_j   ← LN(h_j + φ_h[h_j, μ_j, ν_j])
    θ = θ_raw + ψ(final vectors)             (corrections to the raw Cholesky vectors)
    ρ = (C C†/|θ|² + ε 1)/(1 + dε),  averaged over orientations

Here LN is layer normalisation and φ, ψ are perceptrons with one hidden layer (`mlp_depth=2` affine layers). The message weights w_ij decide which qubits inform each other (`GNNConfig.context`):

| context | weights | needs the layout |
|---|---|---|
| `attention` | learned softmax over all other qubits, one score per head | no |
| `sparse` | the same, restricted to the `top_m` senders with the largest head-averaged score | no |
| `graph` | uniform over all other qubits (called *uniform* in the paper) | no |
| `device` | uniform over the device couplings (`message_mask`) | yes |
| `local` | none; pair and triple messages are zero (capacity-matched control) | no |

All variants have the same parameters, because the attention scorer exists in every mode. In the sparse variant the selection carries no gradient, and the scorer is trained through the softmax weights of the selected edges.

The last layer of every decoder starts at zero, so an untrained network returns ρ^raw up to a small identity admixture. Every output is a density matrix. The network is equivariant under qubit relabelling, and its parameter count does not depend on L or on the layout. With the settings of the paper (hidden width 64, three rounds, four heads) it has 224 352 parameters with the triple branch and 117 472 without it.

## 5. Loss and training

    loss = mean_pairs D²(ρ_ij, τ_ij) + λ1 mean_i D²(ρ_i, τ_i) + λ3 mean_triples D²(ρ_ijk, τ_ijk)
         + λc · (marginals of pairs vs qubits, and of triples vs pairs and qubits)

with D² the squared Hilbert–Schmidt distance (`gnn_qst.training.losses`; λ1, λ3, λc are `w_node`, `w_triple`, `w_cons`). The parameters minimise the mean loss over the training set with AdamW from Optax, a cosine learning-rate decay and clipping of the global gradient norm, and the parameters with the lowest validation loss, summed over the validation sets, are kept (`gnn_qst.training.trainer`). Each mini-batch comes from a single dataset, so devices of different sizes and layouts are trained together.

The training states of the paper refer to no particular model: random brickwork circuits, and ground states of disordered transverse-field Ising and XXZ models, prepared on chains, rings and ladders of four to eight qubits.

## 6. Why one network serves all sizes and layouts

The learned functions act on one object and its messages. Applying the network to a larger device applies the same functions at more places. Inputs are intensive and messages are normalised averages, so their scale does not depend on L. Transfer works when the local statistics (noise per qubit, correlations of nearby qubits) resemble those seen in training. It has to be tested, and it degrades for states far from the training distribution.

## 7. Baselines and reference networks

- `raw`: projected linear inversion, stored with every dataset.
- `shrink`: (1 − λ) ρ_raw + λ 1/d with λ fitted in closed form on the training data (`gnn_qst.evaluation.baselines`). It measures how much of an improvement a uniform pull toward the maximally mixed state already gives.
- `rem` (optional, needs calibration runs): readout-error mitigation followed by linear inversion and projection, stored when a dataset is generated with `calibration_shots > 0`. Calibration data never enter the network inputs.
- Flat perceptron (`gnn_qst.model.flat`): one perceptron on the concatenated node and edge features of a whole device. It has no weight sharing and applies only to the size it was trained on.
- Full-state attention denoiser (`gnn_qst.model.fullstate`): a re-implementation of the network of Macarone Palmieri et al., Phys. Rev. Research 6, 033248 (2024), which maps the Cholesky vector of the full-state linear-inversion estimate to that of the denoised state. Its size is fixed by the Hilbert-space dimension.

## 8. Related approaches

- Supervised full-state denoisers (Macarone Palmieri et al., Phys. Rev. Research 6, 033248 (2024); Koutný et al., Phys. Rev. A 106, 012409 (2022)) reconstruct ρ itself and are tied to one number of qubits.
- Neural quantum states are fitted to one state at a time; the present network is a map from data to RDMs, trained once over an ensemble.
- Classical shadows (Huang, Kueng, Preskill, Nat. Phys. 16, 1050 (2020)) use the same randomized measurements with a fixed linear estimator.
