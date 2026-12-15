"""Input features and simulated datasets for the GNN.

Submodules
----------
features  Node, directed-edge and oriented-triple feature vectors built from
          measured Pauli data, and the real Cholesky parametrisation of
          density matrices.
dataset   :class:`GraphDataset` (stacked samples on one graph), simulation of
          single experiments, dataset generation, storage and batching.
"""

from gnn_qst.data.dataset import GraphDataset, MeasurementConfig, concatenate, generate_dataset
from gnn_qst.data.features import EDGE_DIM, NODE_DIM, TRIPLE_DIM, chol_params

__all__ = [
    "GraphDataset",
    "MeasurementConfig",
    "concatenate",
    "generate_dataset",
    "EDGE_DIM",
    "NODE_DIM",
    "TRIPLE_DIM",
    "chol_params",
]
