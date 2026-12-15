"""Building blocks of the qubit-graph GNN: MLP, message-passing layer, triple update.

The message-passing layer follows the interaction-network and graph-network
scheme (Battaglia et al., NeurIPS 2016, arXiv:1612.00222; Battaglia et al.,
arXiv:1806.01261). For a directed edge i -> j with state e_ij and node states
h_i, one layer computes

    e_ij <- LN( e_ij + phi_e([e_ij, h_i, h_j]) )                 (edge update)
    m_j   = sum_{i -> j} w_ij e_ij                               (aggregation)
    h_j  <- LN( h_j + phi_h([h_j, m_j, x_j]) )                   (node update)

where phi_e and phi_h are MLPs, LN is layer normalisation (Ba, Kiros, Hinton,
arXiv:1607.06450), and x_j is an optional extra node message (the mean state of
the qubit triples that contain j, see :func:`triple_messages`). The weights
w_ij are computed per attention head: the hidden width H is split into
``n_heads`` slices and every slice of m_j is aggregated with its own weights.
For every head, the weights sum to one over the incoming edges of each node.

The weights are set by the aggregation variant ``mode``:

* ``"graph"``: uniform weights, i.e. the mean over all incoming edges. Mean
  aggregation (rather than a sum) keeps the scale of messages independent of
  the node degree, so the same network applies to graphs of any size.
* ``"device"``: the mean over the incoming edges with ``message_mask = 1`` only,
  for example the couplings of a chain device when all pairs are reconstructed.
* ``"attention"``: learned weights over all incoming edges, in the manner of
  graph attention networks (Velickovic et al., ICLR 2018, arXiv:1710.10903).
  A linear map scores every updated edge state, one score per head, and the
  scores are normalised by a softmax over the incoming edges of the receiver.
* ``"sparse"``: the same attention restricted to the ``top_m`` incoming edges
  with the largest head-averaged score, so the network selects a sparse,
  state-dependent graph. The selection itself carries no gradient; the scorer
  is trained through the softmax weights of the selected edges.
* ``"local"``: all weights zero, so no information flows between pairs; this
  is the capacity-matched control described in :class:`InteractionLayer`.

All variants have the same parameters (the attention scorer exists in every
mode), so they differ only in how messages are weighted.

Oriented qubit triples carry their own states t_abc, updated by
:class:`TripleUpdate` as

    t_abc <- LN( t_abc + phi_t([t_abc, h_a, h_b, h_c]) ).
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp


class MLP(eqx.Module):
    """Multilayer perceptron acting on a single feature vector.

    ``depth`` linear layers with the activation between consecutive layers and no
    activation after the last one. Apply with ``jax.vmap`` to a batch of vectors.
    """

    layers: list
    activation: callable = eqx.field(static=True)

    def __init__(self, in_dim: int, out_dim: int, hidden: int, depth: int, *, key, activation=jax.nn.gelu):
        """Create the layers.

        Parameters
        ----------
        in_dim : int
            Input size.
        out_dim : int
            Output size.
        hidden : int
            Width of the hidden layers.
        depth : int
            Number of linear layers (>= 1); ``depth = 1`` is a single affine map.
        key : jax.Array
            PRNG key for the weight initialisation.
        activation : callable, optional
            Nonlinearity between layers, default ``jax.nn.gelu``.
        """
        dims = [in_dim] + [hidden] * (depth - 1) + [out_dim]
        keys = jax.random.split(key, depth)
        self.layers = [eqx.nn.Linear(a, b, key=k) for a, b, k in zip(dims[:-1], dims[1:], keys)]
        self.activation = activation

    def __call__(self, x):
        """Map one vector of shape (in_dim,) to shape (out_dim,)."""
        for layer in self.layers[:-1]:
            x = self.activation(layer(x))
        return self.layers[-1](x)


#: Aggregation variants accepted by :class:`InteractionLayer` (see the module docstring).
MODES = ("graph", "device", "attention", "sparse", "local")


def segment_softmax(logits, segments, keep, num_segments):
    """Softmax over the edges of each segment, restricted to the kept edges.

    Parameters
    ----------
    logits : jax.Array, shape (E, K)
        Scores of every edge, one column per head.
    segments : jax.Array, shape (E,), int
        Segment (receiving node) of every edge.
    keep : jax.Array, shape (E,)
        1 for edges that take part in the softmax, 0 otherwise.
    num_segments : int
        Number of segments (nodes).

    Returns
    -------
    jax.Array, shape (E, K)
        Weights that sum to one over the kept edges of each segment. Edges with
        ``keep = 0`` get weight 0, and a segment without kept edges gets all zeros.
    """
    neg = jnp.finfo(logits.dtype).min
    masked = jnp.where(keep[:, None] > 0, logits, neg)
    mx = jax.ops.segment_max(masked, segments, num_segments=num_segments)
    ex = jnp.exp(masked - mx[segments]) * keep[:, None]
    den = jax.ops.segment_sum(ex, segments, num_segments=num_segments)
    return ex / jnp.maximum(den[segments], 1e-30)


def top_m_mask(scores, segments, m):
    """Mask selecting the ``m`` edges with the largest score in each segment.

    Parameters
    ----------
    scores : jax.Array, shape (E,)
        Score of every edge.
    segments : jax.Array, shape (E,), int
        Segment (receiving node) of every edge.
    m : int
        Number of edges kept per segment; all edges are kept in segments with at
        most ``m`` edges.

    Returns
    -------
    jax.Array, shape (E,)
        1.0 for selected edges and 0.0 otherwise, in the dtype of ``scores``.

    Notes
    -----
    Ties are broken by edge index. The rank of every edge is computed by
    comparing all pairs of edges, so time and memory scale as O(E^2).
    """
    idx = jnp.arange(scores.shape[0])
    same = segments[:, None] == segments[None, :]
    better = (scores[None, :] > scores[:, None]) | (
        (scores[None, :] == scores[:, None]) & (idx[None, :] < idx[:, None])
    )
    rank = jnp.sum(same & better, axis=1)
    return (rank < m).astype(scores.dtype)


class InteractionLayer(eqx.Module):
    """One round of message passing with residual updates and layer normalisation.

    Implements the edge update, aggregation and node update of the module
    docstring. In mode ``"local"`` the aggregated message is zero, so node states
    never receive information from edges. Every edge then sees only its own data
    and the data of its two endpoint qubits, and no information flows between
    different pairs. Because the parameters and depth are the same as in the
    message-passing modes, ``"local"`` is a capacity-matched control.
    """

    edge_mlp: MLP
    node_mlp: MLP
    edge_norm: eqx.nn.LayerNorm
    node_norm: eqx.nn.LayerNorm
    score: eqx.nn.Linear
    n_heads: int = eqx.field(static=True)

    def __init__(self, hidden: int, mlp_depth: int = 2, n_heads: int = 4, n_extra: int = 0, *, key):
        """Create the edge and node MLPs, the layer norms and the attention scorer.

        Parameters
        ----------
        hidden : int
            Width H of the node and edge states; must be divisible by ``n_heads``.
        mlp_depth : int, optional
            Number of linear layers of each MLP.
        n_heads : int, optional
            Number of attention heads (slices of width H / n_heads).
        n_extra : int, optional
            Number of additional node messages of width H (e.g. from triples)
            concatenated to the node-update input.
        key : jax.Array
            PRNG key for the initialisation.

        Raises
        ------
        ValueError
            If ``hidden`` is not divisible by ``n_heads``.
        """
        if hidden % n_heads:
            raise ValueError("hidden must be divisible by n_heads")
        k1, k2 = jax.random.split(key)
        k3 = jax.random.fold_in(key, 1)
        self.edge_mlp = MLP(3 * hidden, hidden, hidden, mlp_depth, key=k1)
        self.node_mlp = MLP((2 + n_extra) * hidden, hidden, hidden, mlp_depth, key=k2)
        self.edge_norm = eqx.nn.LayerNorm(hidden)
        self.node_norm = eqx.nn.LayerNorm(hidden)
        # attention scorer; present in every mode so that all modes have equal parameter counts
        self.score = eqx.nn.Linear(hidden, n_heads, key=k3)
        self.n_heads = n_heads

    def message_weights(self, e, receivers, n_nodes, mode, message_mask=None, top_m=2):
        """Weights with which each edge enters its receiver's message.

        Parameters
        ----------
        e : jax.Array, shape (E, H)
            Updated directed-edge states.
        receivers : jax.Array, shape (E,), int
            Receiving node of every edge.
        n_nodes : int
            Number of nodes L.
        mode : str
            Aggregation variant, one of :data:`MODES`.
        message_mask : jax.Array or None, shape (E,)
            0/1 mask of the edges used in mode ``"device"``; if None, mode
            ``"device"`` uses all edges.
        top_m : int, optional
            Number of incoming edges kept per node in mode ``"sparse"``.

        Returns
        -------
        jax.Array, shape (E, n_heads)
            For every head, the weights sum to one over the (kept) incoming edges
            of every node. All heads are equal in modes ``"graph"`` and
            ``"device"``, and all weights are zero in mode ``"local"``.

        Raises
        ------
        ValueError
            If ``mode`` is not one of :data:`MODES`.
        """
        E = e.shape[0]
        if mode == "local":
            return jnp.zeros((E, self.n_heads), e.dtype)
        if mode in ("graph", "device"):
            keep = (
                jnp.ones(E, e.dtype)
                if mode == "graph" or message_mask is None
                else message_mask.astype(e.dtype)
            )
            return segment_softmax(jnp.zeros((E, self.n_heads), e.dtype), receivers, keep, n_nodes)
        logits = jax.vmap(self.score)(e)
        if mode == "attention":
            keep = jnp.ones(E, e.dtype)
        elif mode == "sparse":
            keep = top_m_mask(jax.lax.stop_gradient(logits.mean(-1)), receivers, top_m)
        else:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        return segment_softmax(logits, receivers, keep, n_nodes)

    def __call__(
        self,
        h,
        e,
        senders,
        receivers,
        mode: str = "graph",
        message_mask=None,
        top_m: int = 2,
        return_weights: bool = False,
        extra=None,
    ):
        """Apply one round of message passing to a single graph.

        Parameters
        ----------
        h : jax.Array, shape (L, H)
            Node states.
        e : jax.Array, shape (E, H)
            Directed-edge states.
        senders, receivers : jax.Array, shape (E,), int
            Endpoints of every directed edge.
        mode : str, optional
            Aggregation variant, one of :data:`MODES` (see the module docstring).
        message_mask : jax.Array or None, shape (E,)
            0/1 mask of the edges used in mode ``"device"``.
        top_m : int, optional
            Number of incoming edges kept per node in mode ``"sparse"``.
        return_weights : bool, optional
            If True, also return the message weights.
        extra : jax.Array or None, shape (L, n_extra * H)
            Additional node messages concatenated to the node-update input; given
            exactly when the layer was built with ``n_extra > 0``.

        Returns
        -------
        h_new : jax.Array, shape (L, H)
            Updated node states.
        e_new : jax.Array, shape (E, H)
            Updated edge states.
        weights : jax.Array, shape (E, n_heads)
            Message weights, returned only if ``return_weights`` is True.
        """
        n_nodes, H = h.shape
        e_in = jnp.concatenate([e, h[senders], h[receivers]], axis=-1)
        e = jax.vmap(self.edge_norm)(e + jax.vmap(self.edge_mlp)(e_in))
        w = self.message_weights(e, receivers, n_nodes, mode, message_mask, top_m)
        heads = e.reshape(e.shape[0], self.n_heads, H // self.n_heads)
        agg = jax.ops.segment_sum(heads * w[:, :, None], receivers, num_segments=n_nodes).reshape(n_nodes, H)
        h_in = jnp.concatenate([h, agg] if extra is None else [h, agg, extra], axis=-1)
        h = jax.vmap(self.node_norm)(h + jax.vmap(self.node_mlp)(h_in))
        return (h, e, w) if return_weights else (h, e)


class TripleUpdate(eqx.Module):
    """Residual update of oriented-triple states from their own state and their three qubits.

        t_abc <- LN( t_abc + phi_t([t_abc, h_a, h_b, h_c]) )

    where phi_t is an MLP and LN is layer normalisation.
    """

    mlp: MLP
    norm: eqx.nn.LayerNorm

    def __init__(self, hidden: int, mlp_depth: int = 2, *, key):
        """Create phi_t (input width 4 * hidden, output width hidden) and the layer norm."""
        self.mlp = MLP(4 * hidden, hidden, hidden, mlp_depth, key=key)
        self.norm = eqx.nn.LayerNorm(hidden)

    def __call__(self, t, h, triple_nodes):
        """Update the triple states of one graph.

        Parameters
        ----------
        t : jax.Array, shape (6T, H)
            States of the oriented triples.
        h : jax.Array, shape (L, H)
            Node states.
        triple_nodes : jax.Array, shape (6T, 3), int
            Qubits (a, b, c) of every oriented triple, in its orientation.

        Returns
        -------
        jax.Array, shape (6T, H)
            Updated triple states.
        """
        t_in = jnp.concatenate(
            [t, h[triple_nodes[:, 0]], h[triple_nodes[:, 1]], h[triple_nodes[:, 2]]], axis=-1
        )
        return jax.vmap(self.norm)(t + jax.vmap(self.mlp)(t_in))


def triple_messages(t, triple_nodes, n_nodes):
    """Mean state of all oriented triples that contain each qubit.

    Parameters
    ----------
    t : jax.Array, shape (6T, H)
        States of the oriented triples.
    triple_nodes : jax.Array, shape (6T, 3), int
        Qubits of every oriented triple.
    n_nodes : int
        Number of qubits L.

    Returns
    -------
    jax.Array, shape (L, H)
        For every qubit, the mean over the oriented triples that contain it; zero
        for a qubit contained in no triple.
    """
    recv = triple_nodes.reshape(-1)
    vals = jnp.repeat(t, 3, axis=0)
    tot = jax.ops.segment_sum(vals, recv, num_segments=n_nodes)
    cnt = jax.ops.segment_sum(jnp.ones_like(recv, dtype=t.dtype), recv, num_segments=n_nodes)
    return tot / jnp.maximum(cnt, 1.0)[:, None]
