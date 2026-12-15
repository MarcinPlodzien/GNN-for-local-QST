"""The qubit-graph GNN for local tomography.

Qubits are the nodes, every unordered pair of reconstructed qubits appears as two
directed edges (forward edges first, then the reversed ones), and, optionally,
every reconstructed triple appears in all six orientations as a third kind of
object. The network follows the encode-process-decode pattern of graph networks
(Battaglia et al., arXiv:1806.01261).

Architecture
------------
1. Encoders: MLPs map node features (``NODE_DIM = 11``), directed-edge features
   (``EDGE_DIM = 34``) and, with triples, oriented-triple features
   (``TRIPLE_DIM = 118``) to hidden vectors of width H (layouts in
   :mod:`gnn_qst.data.features`).
2. Processor: ``n_layers`` rounds of :class:`~gnn_qst.model.layers.InteractionLayer`.
   After k rounds every state depends on the measured data within k hops of the
   message graph, so the network can use the surroundings of a pair to correct it,
   for example through the consistency of the single-qubit data shared by
   overlapping pairs.
3. Decoders: a node MLP reading h_i outputs a correction to the raw single-qubit
   Cholesky vector (4 numbers), and an edge MLP reading ``[e_ij, h_i, h_j]``
   outputs a correction to the raw two-qubit Cholesky vector (16 numbers) of the
   directed edge. The raw Cholesky vectors are the last entries of the input
   features. The last linear layer of every decoder is initialised to zero, so an
   untrained network returns the projected linear-inversion estimate, up to the
   small identity admixture of the Cholesky factorisation in
   :func:`gnn_qst.data.features.chol_params`.
4. Physical output: Cholesky vectors are mapped to density matrices
   (:func:`~gnn_qst.model.physical.params_to_rho`), following the Cholesky
   construction of Macarone Palmieri et al., Phys. Rev. Research 6, 033248 (2024),
   and the two directions of every pair are averaged
   (:func:`~gnn_qst.model.physical.pair_rdms_from_directed`).

Properties
----------
* Every output RDM is Hermitian, positive semidefinite and of unit trace.
* The network is equivariant under relabelling of the qubits.
* The number of parameters does not depend on L or on the graph, so a model
  trained on small graphs can be evaluated on larger ones.
* ``context`` selects how messages are weighted (see :mod:`gnn_qst.model.layers`):
  ``"graph"`` (mean over the input graph), ``"device"`` (mean over the edges with
  ``message_mask = 1``, e.g. device couplings), ``"attention"`` (learned weights
  over all edges), ``"sparse"`` (learned weights over the ``top_m``
  highest-scoring incoming edges per qubit) or ``"local"``. On a dataset that
  reconstructs all pairs of a device, the first four compare a fixed graph with
  learned ones.
* ``context = "local"`` is the capacity-matched control: identical layers and
  parameter count, but no information flows between pairs or triples (the edge
  and triple messages to the nodes are zero). Comparing ``"graph"`` and
  ``"local"`` at equal ``n_layers`` isolates the value of graph context.
  ``n_layers = 0`` gives a smaller local model.
* ``triples = True`` adds oriented qubit triples. Each oriented triple has a
  state, updated from itself and its three qubits
  (:class:`~gnn_qst.model.layers.TripleUpdate`) before each interaction layer.
  The mean state of the triples that contain a qubit enters that qubit's update
  as an additional message. A decoder reading ``[t_abc, h_a, h_b, h_c]`` outputs a
  correction to the raw three-qubit Cholesky vector (64 numbers), and the six
  orientations of each triple are averaged
  (:func:`~gnn_qst.model.physical.triple_rdms_from_oriented`), so the output does
  not depend on the labelling of the three qubits. With ``triples = False`` no
  triple parameters are created.

Usage
-----
::

    model = QubitGNN(GNNConfig(hidden=64, n_layers=3, context="graph"))
    rho1, rho2, rho3 = model(node_x, edge_x, senders, receivers)               # one graph
    rho1, rho2, rho3 = batched_apply(model, node_x, edge_x, senders, receivers)  # a batch
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import equinox as eqx
import jax
import jax.numpy as jnp

from gnn_qst.data.features import EDGE_DIM, NODE_DIM, TRIPLE_DIM
from gnn_qst.model.layers import MLP, MODES, InteractionLayer, TripleUpdate, triple_messages
from gnn_qst.model.physical import pair_rdms_from_directed, params_to_rho, triple_rdms_from_oriented


@dataclass(frozen=True)
class GNNConfig:
    """Hyperparameters of :class:`QubitGNN` (stored with every checkpoint).

    Attributes
    ----------
    hidden : int
        Width H of all hidden states; must be divisible by ``n_heads``.
    n_layers : int
        Number of message-passing rounds.
    mlp_depth : int
        Number of linear layers of every MLP.
    node_dim, edge_dim, triple_dim : int
        Input feature sizes (defaults from :mod:`gnn_qst.data.features`).
    seed : int
        Seed of the parameter initialisation.
    context : str
        Message weighting, one of :data:`gnn_qst.model.layers.MODES`.
    n_heads : int
        Number of attention heads (used by ``"attention"`` and ``"sparse"``).
    top_m : int
        Number of incoming edges kept per qubit in context ``"sparse"``.
    triples : bool
        If True, also reconstruct three-qubit RDMs of qubit triples.

    Raises
    ------
    ValueError
        If ``context`` is unknown, ``top_m < 1``, ``n_heads < 1`` or ``hidden`` is
        not divisible by ``n_heads``.
    """

    hidden: int = 64
    n_layers: int = 3
    mlp_depth: int = 2
    node_dim: int = NODE_DIM
    edge_dim: int = EDGE_DIM
    seed: int = 0
    context: str = "graph"  # one of layers.MODES; "local" is the capacity-matched control
    n_heads: int = 4  # attention heads (modes "attention" and "sparse")
    top_m: int = 2  # incoming edges kept per qubit in mode "sparse"
    triples: bool = False  # also reconstruct three-qubit RDMs of oriented triples
    triple_dim: int = TRIPLE_DIM

    def __post_init__(self):
        """Validate ``context``, ``top_m``, ``n_heads`` and ``hidden``."""
        if self.context not in MODES:
            raise ValueError(f"context must be one of {MODES}, got {self.context!r}")
        if self.top_m < 1 or self.n_heads < 1 or self.hidden % self.n_heads:
            raise ValueError("need top_m >= 1, n_heads >= 1 and hidden divisible by n_heads")

    def to_dict(self) -> dict:
        """Plain dict of all fields (for JSON metadata)."""
        return asdict(self)


def _zero_last(mlp: MLP) -> MLP:
    """Set weight and bias of the last linear layer of ``mlp`` to zero."""
    last = mlp.layers[-1]
    mlp = eqx.tree_at(lambda m: m.layers[-1].weight, mlp, jnp.zeros_like(last.weight))
    return eqx.tree_at(lambda m: m.layers[-1].bias, mlp, jnp.zeros_like(last.bias))


class QubitGNN(eqx.Module):
    """Message-passing network mapping noisy local Pauli data to physical RDMs.

    Parameters
    ----------
    config : GNNConfig, optional
        Hyperparameters; the parameters are initialised from ``config.seed``.

    Notes
    -----
    All methods act on a single graph; use :func:`batched_apply` for a batch.
    """

    node_enc: MLP
    edge_enc: MLP
    layers: list
    node_dec: MLP
    edge_dec: MLP
    triple_enc: MLP | None
    triple_layers: list | None
    triple_dec: MLP | None
    config: GNNConfig = eqx.field(static=True)

    def __init__(self, config: GNNConfig = GNNConfig()):
        """Build encoders, interaction layers and zero-initialised decoders from ``config``."""
        H = config.hidden
        keys = jax.random.split(jax.random.PRNGKey(config.seed), 4 + config.n_layers)
        self.node_enc = MLP(config.node_dim, H, H, config.mlp_depth, key=keys[0])
        self.edge_enc = MLP(config.edge_dim, H, H, config.mlp_depth, key=keys[1])
        n_extra = 1 if config.triples else 0
        self.layers = [
            InteractionLayer(H, config.mlp_depth, config.n_heads, n_extra, key=k) for k in keys[4:]
        ]
        self.node_dec = _zero_last(MLP(H, 4, H, config.mlp_depth, key=keys[2]))
        self.edge_dec = _zero_last(MLP(3 * H, 16, H, config.mlp_depth, key=keys[3]))
        if config.triples:
            tkeys = jax.random.split(
                jax.random.fold_in(jax.random.PRNGKey(config.seed), 7), 2 + config.n_layers
            )
            self.triple_enc = MLP(config.triple_dim, H, H, config.mlp_depth, key=tkeys[0])
            self.triple_dec = _zero_last(MLP(4 * H, 64, H, config.mlp_depth, key=tkeys[1]))
            self.triple_layers = [TripleUpdate(H, config.mlp_depth, key=k) for k in tkeys[2:]]
        else:
            self.triple_enc = self.triple_dec = self.triple_layers = None
        self.config = config

    # ------------------------------------------------------------------ raw output
    def _process(self, node_x, edge_x, senders, receivers, message_mask, triple_x=None, triple_nodes=None):
        """Encode and process one graph; return ``(h, e, t, weights)``.

        ``h`` (L, H), ``e`` (E, H) and ``t`` (6T, H), or None without triples, are the
        final states, and ``weights`` is the list of per-layer message weights (E, n_heads).
        """
        h = jax.vmap(self.node_enc)(node_x)
        e = jax.vmap(self.edge_enc)(edge_x)
        use_t = self.config.triples
        t = jax.vmap(self.triple_enc)(triple_x) if use_t else None
        weights = []
        for k, layer in enumerate(self.layers):
            extra = None
            if use_t:
                t = self.triple_layers[k](t, h, triple_nodes)
                extra = triple_messages(t, triple_nodes, h.shape[0])
                if self.config.context == "local":
                    extra = jnp.zeros_like(extra)
            h, e, w = layer(
                h,
                e,
                senders,
                receivers,
                mode=self.config.context,
                message_mask=message_mask,
                top_m=self.config.top_m,
                return_weights=True,
                extra=extra,
            )
            weights.append(w)
        return h, e, t, weights

    def message_weights(
        self, node_x, edge_x, senders, receivers, message_mask=None, triple_x=None, triple_nodes=None
    ):
        """Message weights of every layer for one graph.

        Parameters are as in :meth:`cholesky_outputs`.

        Returns
        -------
        jax.Array, shape (n_layers, E, n_heads)
            Weight of every directed edge in the message to its receiver. For
            ``"attention"`` and ``"sparse"`` these are the learned, state-dependent
            weights, and zero entries in ``"sparse"`` are edges that were not
            selected. All entries are zero for ``"local"``.
        """
        _, _, _, weights = self._process(
            node_x, edge_x, senders, receivers, message_mask, triple_x, triple_nodes
        )
        return jnp.stack(weights) if weights else jnp.zeros((0, edge_x.shape[0], self.config.n_heads))

    def cholesky_outputs(
        self, node_x, edge_x, senders, receivers, message_mask=None, triple_x=None, triple_nodes=None
    ):
        """Real Cholesky vectors of all predicted RDMs of one graph, before averaging.

        Parameters
        ----------
        node_x : jax.Array, shape (L, NODE_DIM)
            Node features.
        edge_x : jax.Array, shape (E, EDGE_DIM)
            Directed-edge features, E = 2P, the P forward edges first.
        senders, receivers : jax.Array, shape (E,), int
            Endpoints of every directed edge.
        message_mask : jax.Array or None, shape (E,)
            0/1 mask of the edges used by context ``"device"``.
        triple_x : jax.Array or None, shape (6T, TRIPLE_DIM)
            Oriented-triple features, orientation-major (block k holds orientation k
            of every triple); required if ``config.triples``.
        triple_nodes : jax.Array or None, shape (6T, 3), int
            Qubits of every oriented triple; required if ``config.triples``.

        Returns
        -------
        node_params : jax.Array, shape (L, 4)
        edge_params : jax.Array, shape (E, 16)
        triple_params : jax.Array of shape (6T, 64), or None without triples
        """
        h, e, t, _ = self._process(node_x, edge_x, senders, receivers, message_mask, triple_x, triple_nodes)
        node_skip = node_x[:, -4:]
        edge_skip = edge_x[:, -16:]
        node_params = node_skip + jax.vmap(self.node_dec)(h)
        e_in = jnp.concatenate([e, h[senders], h[receivers]], axis=-1)
        edge_params = edge_skip + jax.vmap(self.edge_dec)(e_in)
        triple_params = None
        if self.config.triples:
            t_in = jnp.concatenate(
                [t, h[triple_nodes[:, 0]], h[triple_nodes[:, 1]], h[triple_nodes[:, 2]]], axis=-1
            )
            triple_params = triple_x[:, -64:] + jax.vmap(self.triple_dec)(t_in)
        return node_params, edge_params, triple_params

    def __call__(
        self, node_x, edge_x, senders, receivers, message_mask=None, triple_x=None, triple_nodes=None
    ):
        """Predicted RDMs for one graph (arguments as in :meth:`cholesky_outputs`).

        Returns
        -------
        rho1 : jax.Array, shape (L, 2, 2)
            Single-qubit RDMs.
        rho2 : jax.Array, shape (P, 4, 4)
            Two-qubit RDMs of the undirected pairs, in the order and qubit order
            of the forward edges.
        rho3 : jax.Array, shape (T, 8, 8)
            Three-qubit RDMs in the (a, b, c) order of each triple, i.e. the order
            of its first orientation; shape (0, 8, 8) without triples.
        """
        node_params, edge_params, triple_params = self.cholesky_outputs(
            node_x, edge_x, senders, receivers, message_mask, triple_x, triple_nodes
        )
        rho1 = params_to_rho(node_params, 2)
        edge_rho = params_to_rho(edge_params, 4)
        rho2 = pair_rdms_from_directed(edge_rho, edge_x.shape[0] // 2)
        if triple_params is None:
            rho3 = jnp.zeros((0, 8, 8), rho2.dtype)
        else:
            rho3 = triple_rdms_from_oriented(params_to_rho(triple_params, 8), triple_x.shape[0] // 6)
        return rho1, rho2, rho3


def batched_apply(
    model: QubitGNN, node_x, edge_x, senders, receivers, message_mask=None, triple_x=None, triple_nodes=None
):
    """Apply ``model`` to a batch of graphs that share one topology.

    Parameters
    ----------
    model : QubitGNN
        The network.
    node_x : jax.Array, shape (B, L, NODE_DIM)
    edge_x : jax.Array, shape (B, E, EDGE_DIM)
    senders, receivers : jax.Array, shape (E,), int
        Shared by all graphs of the batch.
    message_mask : jax.Array or None, shape (E,)
        Shared 0/1 mask for context ``"device"``.
    triple_x : jax.Array or None, shape (B, 6T, TRIPLE_DIM)
        Oriented-triple features; None for a model without triples.
    triple_nodes : jax.Array or None, shape (6T, 3), int
        Shared qubits of every oriented triple.

    Returns
    -------
    rho1 : jax.Array, shape (B, L, 2, 2)
    rho2 : jax.Array, shape (B, P, 4, 4)
    rho3 : jax.Array, shape (B, T, 8, 8), with T = 0 without triples
    """
    tx_axis = None if triple_x is None else 0
    return jax.vmap(model, in_axes=(0, 0, None, None, None, tx_axis, None))(
        node_x, edge_x, senders, receivers, message_mask, triple_x, triple_nodes
    )


def count_parameters(model: eqx.Module) -> int:
    """Number of scalar entries in all array leaves of ``model`` (the trainable parameters)."""
    return sum(x.size for x in jax.tree_util.tree_leaves(eqx.filter(model, eqx.is_array)))
