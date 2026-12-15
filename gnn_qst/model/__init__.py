"""The qubit-graph GNN and its physical output maps.

Public objects
--------------
GNNConfig         Hyperparameters of the network (frozen dataclass).
QubitGNN          Equinox module mapping one graph's features to (rho1, rho2, rho3).
batched_apply     Apply a QubitGNN to a batch of graphs that share one topology.
count_parameters  Number of trainable scalars of a model.

The building blocks are in :mod:`gnn_qst.model.layers` and the maps from
Cholesky vectors to density matrices in :mod:`gnn_qst.model.physical`.
"""

from gnn_qst.model.gnn import GNNConfig, QubitGNN, batched_apply, count_parameters

__all__ = ["GNNConfig", "QubitGNN", "batched_apply", "count_parameters"]
