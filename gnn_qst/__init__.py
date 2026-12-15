"""Local quantum state tomography with graph neural networks.

From finite-shot measurement outcomes in random Pauli bases, a message-passing
network on the qubits of a device reconstructs physical one-, two- and
three-qubit reduced density matrices. Subpackages:

    quantum      states, graphs, Hamiltonians, state ensembles, matrix-product states
    measurement  randomized Pauli sampling, device noise, standard estimators
    data         features and datasets (measurement records, targets, baselines)
    model        the graph network and the comparison networks
    training     losses, training loop, checkpoints
    evaluation   metrics and baselines
    cli          command-line entry points

Importing the package selects CPU execution before any JAX-dependent model
is loaded. The simulation and direct-query modules do not import JAX.
"""

from gnn_qst import _jax_setup  # noqa: F401  (must run before any jax import)

__version__ = "0.1.0"
