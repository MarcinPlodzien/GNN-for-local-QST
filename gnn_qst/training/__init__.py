"""Losses, training loop and checkpoints.

Public objects
--------------
rdm_loss              Squared Hilbert-Schmidt loss with consistency penalties.
TrainConfig           Optimisation settings.
TrainHistory          Per-epoch training and validation losses.
train                 Train a QubitGNN on one or several graph datasets.
predict_all           Predicted (rho1, rho2, rho3) for every sample of a dataset.
predict               Predicted (rho1, rho2) for every sample of a dataset.
save_model            Write a checkpoint directory.
load_model            Rebuild a model from a checkpoint directory.
"""

from gnn_qst.training.checkpoint import load_model, save_model
from gnn_qst.training.losses import rdm_loss
from gnn_qst.training.trainer import TrainConfig, TrainHistory, predict, predict_all, train

__all__ = [
    "load_model",
    "save_model",
    "rdm_loss",
    "TrainConfig",
    "TrainHistory",
    "predict",
    "predict_all",
    "train",
]
