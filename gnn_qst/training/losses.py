"""Loss functions for training on local RDMs.

The training loss is built from squared Hilbert-Schmidt (HS) distances,

    D_HS^2(a, b) = Tr[(a - b)(a - b)^dag],

between predicted RDMs rho and target RDMs tau, plus a consistency penalty
between overlapping predictions:

    loss = mean_pairs D_HS^2(rho_ij, tau_ij)
         + w_node * mean_qubits D_HS^2(rho_i, tau_i)
         + w_cons * mean_pairs [ D_HS^2(Tr_j rho_ij, rho_i) + D_HS^2(Tr_i rho_ij, rho_j) ].

With triples, the loss gains

         + w_triple * mean_triples D_HS^2(rho_abc, tau_abc)
         + w_cons * mean_triples [ sum over the reconstructed pairs (x, y) of the triple
                                   of D_HS^2(Tr_z rho_abc, rho_xy)
                                   + sum over x in (a, b, c) of D_HS^2(Tr_yz rho_abc, rho_x) ].

All means also run over the samples of the batch. The distances are computed on
density matrices rather than Cholesky factors, so the loss does not depend on
the non-unique choice of factor. The consistency terms ask overlapping
predictions to have equal marginals, which RDMs of one global state satisfy
automatically.
"""

from __future__ import annotations

import jax.numpy as jnp

from gnn_qst.model.physical import partial_trace, partial_trace_3q


def hs2(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    """Squared Hilbert-Schmidt distance ``Tr[(a - b)(a - b)^dag]`` over the last two axes.

    Parameters
    ----------
    a, b : jax.Array, shape (..., d, d)

    Returns
    -------
    jax.Array, shape (...), real
    """
    d = a - b
    return jnp.sum(jnp.real(d * jnp.conj(d)), axis=(-2, -1))


def consistency_error(rho1: jnp.ndarray, rho2: jnp.ndarray, pairs: jnp.ndarray) -> jnp.ndarray:
    """Mismatch between pair marginals and single-qubit RDMs, averaged over pairs.

    For every pair (i, j) the error is ``D_HS^2(Tr_j rho_ij, rho_i) + D_HS^2(Tr_i rho_ij, rho_j)``.

    Parameters
    ----------
    rho1 : jax.Array, shape (..., L, 2, 2)
        Single-qubit RDMs.
    rho2 : jax.Array, shape (..., P, 4, 4)
        Pair RDMs in (i, j) order.
    pairs : jax.Array, shape (P, 2), int
        Qubits (i, j) of every pair.

    Returns
    -------
    jax.Array, shape (...)
        Mean over pairs; zeros if there are no pairs.
    """
    if pairs.shape[0] == 0:
        return jnp.zeros(rho1.shape[:-3])
    m0 = partial_trace(rho2, 0)
    m1 = partial_trace(rho2, 1)
    e = hs2(m0, rho1[..., pairs[:, 0], :, :]) + hs2(m1, rho1[..., pairs[:, 1], :, :])
    return jnp.mean(e, axis=-1)


def triple_consistency_error(rho1, rho2, rho3, triples, tri_pair_idx, tri_pair_mask):
    """Mismatch between triple marginals and pair and qubit RDMs, averaged over triples.

    For every triple the error is the sum of the squared HS distances between its
    two-qubit marginals and the reconstructed pair RDMs (only for pairs that are
    reconstructed) and between its three single-qubit marginals and ``rho1``.

    Parameters
    ----------
    rho1 : jax.Array, shape (..., L, 2, 2)
        Single-qubit RDMs.
    rho2 : jax.Array, shape (..., P, 4, 4)
        Pair RDMs.
    rho3 : jax.Array, shape (..., T, 8, 8)
        Triple RDMs in (a, b, c) order.
    triples : jax.Array, shape (T, 3), int
        Qubits (a, b, c) of every triple, ``a < b < c``.
    tri_pair_idx : jax.Array, shape (T, 3), int
        Index into the pairs of (a, b), (a, c) and (b, c); 0 where the pair is absent.
    tri_pair_mask : jax.Array, shape (T, 3)
        1 where that pair is reconstructed, else 0.

    Returns
    -------
    jax.Array, shape (...)
        Mean over triples; zeros if there are no triples.
    """
    if triples.shape[0] == 0:
        return jnp.zeros(rho1.shape[:-3])
    err = 0.0
    for k, keep in enumerate(((0, 1), (0, 2), (1, 2))):
        m = partial_trace_3q(rho3, keep)
        err = err + tri_pair_mask[:, k] * hs2(m, rho2[..., tri_pair_idx[:, k], :, :])
    for k in range(3):
        m = partial_trace_3q(rho3, (k,))
        err = err + hs2(m, rho1[..., triples[:, k], :, :])
    return jnp.mean(err, axis=-1)


def rdm_loss(
    rho1: jnp.ndarray,
    rho2: jnp.ndarray,
    rho1_target: jnp.ndarray,
    rho2_target: jnp.ndarray,
    pairs: jnp.ndarray,
    w_node: float = 1.0,
    w_cons: float = 0.1,
    rho3: jnp.ndarray | None = None,
    rho3_target: jnp.ndarray | None = None,
    triple_topo: tuple | None = None,
    w_triple: float = 1.0,
) -> tuple[jnp.ndarray, dict]:
    """Total training loss of the module docstring and its components.

    Parameters
    ----------
    rho1, rho1_target : jax.Array, shape (B, L, 2, 2)
        Predicted and target single-qubit RDMs.
    rho2, rho2_target : jax.Array, shape (B, P, 4, 4)
        Predicted and target pair RDMs.
    pairs : jax.Array, shape (P, 2), int
        Qubits of every pair.
    w_node : float, optional
        Weight of the single-qubit term.
    w_cons : float, optional
        Weight of the consistency terms.
    rho3, rho3_target : jax.Array or None, shape (B, T, 8, 8)
        Predicted and target triple RDMs. The triple terms are omitted when
        ``rho3`` is None or has T = 0.
    triple_topo : tuple or None
        ``(triples, tri_pair_idx, tri_pair_mask)`` as in
        :func:`triple_consistency_error`; required when the triple terms are used.
    w_triple : float, optional
        Weight of the triple term.

    Returns
    -------
    total : jax.Array
        Scalar loss, averaged over the batch.
    aux : dict
        Unweighted components ``pair_hs2``, ``node_hs2``, ``consistency`` and, with
        triples, ``triple_hs2`` and ``triple_consistency``.
    """
    pair_term = jnp.mean(hs2(rho2, rho2_target))
    node_term = jnp.mean(hs2(rho1, rho1_target))
    cons_term = jnp.mean(consistency_error(rho1, rho2, pairs))
    total = pair_term + w_node * node_term + w_cons * cons_term
    aux = {"pair_hs2": pair_term, "node_hs2": node_term, "consistency": cons_term}
    if rho3 is not None and rho3.shape[-3] > 0:
        triple_term = jnp.mean(hs2(rho3, rho3_target))
        cons3 = jnp.mean(triple_consistency_error(rho1, rho2, rho3, *triple_topo))
        total = total + w_triple * triple_term + w_cons * cons3
        aux.update(triple_hs2=triple_term, triple_consistency=cons3)
    return total, aux
