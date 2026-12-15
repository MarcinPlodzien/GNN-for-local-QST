# Tutorials

Executed Jupyter notebooks that accompany the paper. Notebooks 00a and 00b are self-contained introductions to quantum state tomography and to graph neural networks for readers new to either field. Notebooks 01 to 05 introduce `gnn_qst`, from the measurement data to trained networks on long chains. Run them in order from this directory; notebooks 4 and 5 reuse the networks trained in notebook 3 and retrain them if the checkpoints are missing. Everything runs on the CPU. Trained models and saved datasets are written to `_artifacts/`, which is not tracked by git.

Requirements: the package dependencies plus `matplotlib` and `jupyter` (`pip install -e ".[tutorials,mps]"`); notebook 5 also needs `quimb`.

Runtimes are wall-clock times of `jupyter nbconvert --execute` on a shared, heavily loaded 16-core machine; an idle machine is faster.

| Notebook | Content | Runtime |
|---|---|---|
| [00a_quantum_state_tomography_from_scratch.ipynb](00a_quantum_state_tomography_from_scratch.ipynb) | For newcomers, NumPy only: the density matrix of a qubit, Pauli measurements, linear inversion and its shot-noise error, projection onto density matrices, randomized measurements on many qubits, how the error grows with the number of qubits, and why estimated correlations are noisy | about 10 s |
| [00b_graph_neural_networks_from_scratch.ipynb](00b_graph_neural_networks_from_scratch.ipynb) | For newcomers, JAX/Equinox/Optax: supervised learning, a message-passing network written from scratch, a complete training loop with validation, a denoising toy on chains (local network versus messages, longer chains, other correlations, relabelling), and a first short run of the `gnn_qst` tomography network | about 1.5 min |
| [01_measurements_and_estimators.ipynb](01_measurements_and_estimators.ipynb) | Random circuit state, randomized Pauli measurements, device noise, conditional means, projected linear inversion, error versus number of shots for 1-, 2-, 3-qubit RDMs | about 40 s |
| [02_graph_and_features.ipynb](02_graph_and_features.ipynb) | Qubits, oriented edges and triples; the 11/34/118-dimensional features; `GraphDataset`, measurement record, saving and loading; target versus raw RDMs | about 30 s |
| [03_train_and_evaluate.ipynb](03_train_and_evaluate.ipynb) | Loss and physical output map; training attention and local networks on 4- and 6-qubit chains and rings; tests on an 8-qubit chain and a 3x3 lattice against linear inversion and shrinkage | about 7.5 min |
| [04_what_messages_do.ipynb](04_what_messages_do.ipynb) | Pair error and connected-correlation error versus device distance for attention and local networks, linear inversion and the product of single-qubit estimates | about 2 min |
| [05_large_chains_with_mps.ipynb](05_large_chains_with_mps.ipynb) | Matrix-product test states on a 24-qubit chain, check against the state vector, MPS datasets and the trained networks applied to them | about 4.5 min |
