"""Flat multilayer perceptron on the whole device: the structure-free reference architecture.

All node and oriented-edge features of one device are concatenated into a single
vector, and one multilayer perceptron outputs corrections to all raw Cholesky
vectors at once, which are then mapped to physical RDMs exactly as in
:class:`~gnn_qst.model.gnn.QubitGNN`:

    x      = [node_x (flattened) | edge_x (flattened)]
    delta  = MLP(x)                         (last layer initialised to zero)
    theta  = theta_raw + delta              (per qubit: 4 numbers, per oriented edge: 16)
    rho    = Cholesky map, averaged over the two orientations of every pair

This is the conventional supervised-denoiser design (one network for the whole
data vector of a fixed system). It has no weight sharing and no symmetry, so its
input and output sizes fix the number of qubits and pairs, and a trained model
applies only to devices of that size. It reconstructs one- and two-qubit RDMs;
three-qubit RDMs are not supported, because the input would grow with all
oriented triples.

The call signature matches :class:`~gnn_qst.model.gnn.QubitGNN`, so the same
training and prediction functions apply; the graph arguments are accepted and
ignored, apart from their sizes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import equinox as eqx
import jax
import jax.numpy as jnp

from gnn_qst.data.features import EDGE_DIM, NODE_DIM
from gnn_qst.model.layers import MLP
from gnn_qst.model.physical import pair_rdms_from_directed, params_to_rho


@dataclass(frozen=True)
class FlatConfig:
    """Hyperparameters of :class:`FlatMLP`.

    Attributes
    ----------
    n_qubits : number of qubits L of the devices the model is built for
    n_edges : number of oriented edges E = 2P (all pairs: L(L-1))
    hidden : width of the hidden layers
    depth : number of affine layers
    seed : initialisation seed
    """

    n_qubits: int
    n_edges: int
    hidden: int = 512
    depth: int = 3
    seed: int = 0
    node_dim: int = NODE_DIM
    edge_dim: int = EDGE_DIM
    triples: bool = False  # interface flag read by the trainer; triples are not supported

    def to_dict(self) -> dict:
        """Plain dict of all fields (for JSON metadata)."""
        return asdict(self)


class FlatMLP(eqx.Module):
    """One perceptron mapping all features of a fixed-size device to corrections of all raw Cholesky vectors."""

    mlp: MLP
    config: FlatConfig = eqx.field(static=True)

    def __init__(self, config: FlatConfig):
        n_in = config.n_qubits * config.node_dim + config.n_edges * config.edge_dim
        n_out = config.n_qubits * 4 + config.n_edges * 16
        mlp = MLP(n_in, n_out, config.hidden, config.depth, key=jax.random.PRNGKey(config.seed))
        last = mlp.layers[-1]
        mlp = eqx.tree_at(lambda m: m.layers[-1].weight, mlp, jnp.zeros_like(last.weight))
        self.mlp = eqx.tree_at(lambda m: m.layers[-1].bias, mlp, jnp.zeros_like(last.bias))
        self.config = config

    def __call__(self, node_x, edge_x, senders=None, receivers=None, message_mask=None, triple_x=None,
                 triple_nodes=None):
        """Predicted RDMs for one device.

        Parameters
        ----------
        node_x : (L, NODE_DIM); edge_x : (E, EDGE_DIM), forward edges first
        other arguments : accepted for interface compatibility and ignored

        Returns
        -------
        rho1 : (L, 2, 2); rho2 : (P, 4, 4); rho3 : (0, 8, 8)
        """
        L, E = self.config.n_qubits, self.config.n_edges
        if node_x.shape[0] != L or edge_x.shape[0] != E:
            raise ValueError(f"FlatMLP built for L={L}, E={E}; got L={node_x.shape[0]}, E={edge_x.shape[0]}")
        delta = self.mlp(jnp.concatenate([node_x.reshape(-1), edge_x.reshape(-1)]))
        node_params = node_x[:, -4:] + delta[: 4 * L].reshape(L, 4)
        edge_params = edge_x[:, -16:] + delta[4 * L:].reshape(E, 16)
        rho1 = params_to_rho(node_params, 2)
        rho2 = pair_rdms_from_directed(params_to_rho(edge_params, 4), E // 2)
        return rho1, rho2, jnp.zeros((0, 8, 8), rho2.dtype)
