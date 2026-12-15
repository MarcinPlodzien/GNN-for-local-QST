"""JAX maps from real network outputs to physical density matrices.

A d x d density matrix is parametrised by a real vector of length d**2 that fills
a lower-triangular matrix C (diagonal, then real and imaginary parts of the
strict lower triangle; layout in :mod:`gnn_qst.data.features`), and

    rho = (C C^dag + FLOOR * I) / Tr(C C^dag + FLOOR * I).

Every real vector therefore gives a Hermitian, positive semidefinite, unit-trace
matrix. This is the Cholesky construction of Macarone Palmieri et al.,
Phys. Rev. Research 6, 033248 (2024), applied here to local RDMs. The module also
provides the symmetrisation over edge directions and triple orientations, and
partial traces used by the consistency losses.

All functions are pure, differentiable and batch over leading axes.
:func:`params_to_rho` returns complex64 matrices.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from gnn_qst.data.features import FLOOR

# SWAP gate on two qubits, basis |00>, |01>, |10>, |11>
_SWAP = jnp.asarray(np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=np.complex64))


def params_to_rho(params: jnp.ndarray, d: int) -> jnp.ndarray:
    """Map real Cholesky vectors to density matrices.

    Parameters
    ----------
    params : jax.Array, shape (..., d**2)
        Real Cholesky vectors (layout in :mod:`gnn_qst.data.features`).
    d : int
        Matrix dimension (2, 4 or 8 for one, two or three qubits).

    Returns
    -------
    jax.Array, shape (..., d, d), complex64
        ``(C C^dag + FLOOR I) / Tr(C C^dag + FLOOR I)``, Hermitian, positive
        semidefinite and of unit trace for any finite input.

    Notes
    -----
    The vector is rescaled to unit norm before the product, which prevents
    overflow for large entries and changes ``C C^dag`` only by a positive factor.
    The ``FLOOR * I`` term makes the zero vector map to ``I / d`` with finite
    gradients.
    """
    params = params / jnp.sqrt(jnp.sum(params**2, axis=-1, keepdims=True) + 1e-24)
    n = d * (d - 1) // 2
    il = np.tril_indices(d, -1)
    batch = params.shape[:-1]
    C = jnp.zeros(batch + (d, d), dtype=jnp.complex64)
    C = C.at[..., np.arange(d), np.arange(d)].set(params[..., :d].astype(jnp.complex64))
    low = params[..., d : d + n] + 1j * params[..., d + n :]
    C = C.at[..., il[0], il[1]].set(low.astype(jnp.complex64))
    rho = C @ jnp.conj(jnp.swapaxes(C, -1, -2)) + FLOOR * jnp.eye(d, dtype=jnp.complex64)
    tr = jnp.real(jnp.trace(rho, axis1=-2, axis2=-1))
    return rho / tr[..., None, None]


def swap_pair(rho2: jnp.ndarray) -> jnp.ndarray:
    """Exchange the qubits of two-qubit matrices, ``SWAP rho SWAP``; shape (..., 4, 4) in and out."""
    return _SWAP @ rho2 @ _SWAP


def pair_rdms_from_directed(edge_rho: jnp.ndarray, n_pairs: int) -> jnp.ndarray:
    """Combine directed-edge predictions into one RDM per undirected pair.

    Edge ``k`` predicts the pair (i, j) in (i, j) order and edge ``k + P`` predicts
    the same pair in (j, i) order. The pair RDM is

        rho_ij = (rho^(i->j) + SWAP rho^(j->i) SWAP) / 2,

    which is again a density matrix and does not depend on the edge direction.

    Parameters
    ----------
    edge_rho : jax.Array, shape (..., 2P, 4, 4)
        Density matrices of the directed edges, forward edges first.
    n_pairs : int
        Number of undirected pairs P.

    Returns
    -------
    jax.Array, shape (..., P, 4, 4)
        Pair RDMs in the qubit order of the forward edges.
    """
    fwd = edge_rho[..., :n_pairs, :, :]
    bwd = edge_rho[..., n_pairs:, :, :]
    return 0.5 * (fwd + swap_pair(bwd))


def partial_trace(rho2: jnp.ndarray, keep: int) -> jnp.ndarray:
    """Partial trace of two-qubit matrices (..., 4, 4) onto qubit ``keep`` (0 or 1); returns (..., 2, 2)."""
    r = rho2.reshape(rho2.shape[:-2] + (2, 2, 2, 2))
    if keep == 0:
        return jnp.einsum("...ijkj->...ik", r)
    return jnp.einsum("...ijil->...jl", r)


# orientations of a triple, in the order of gnn_qst.quantum.paulis.PERMS3
_PERMS3 = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def permute_qubits3(rho3: jnp.ndarray, perm) -> jnp.ndarray:
    """Reorder the qubits of three-qubit matrices (JAX version of ``quantum.paulis.permute_qubits3``).

    Parameters
    ----------
    rho3 : jax.Array, shape (..., 8, 8)
        Three-qubit matrices.
    perm : tuple of int
        Permutation of (0, 1, 2); factor k of the result is factor ``perm[k]`` of
        the input.

    Returns
    -------
    jax.Array, shape (..., 8, 8)
    """
    r = rho3.reshape(rho3.shape[:-2] + (2,) * 6)
    n = r.ndim - 6
    axes = tuple(range(n)) + tuple(n + k for k in perm) + tuple(n + 3 + k for k in perm)
    return jnp.transpose(r, axes).reshape(rho3.shape)


def triple_rdms_from_oriented(tri_rho: jnp.ndarray, n_triples: int) -> jnp.ndarray:
    """Average the six orientations of every triple, mapped back to the order (a, b, c).

    Parameters
    ----------
    tri_rho : jax.Array, shape (..., 6T, 8, 8)
        Density matrices of the oriented triples; block k (rows k T to (k + 1) T)
        holds orientation ``PERMS3[k]`` of every triple.
    n_triples : int
        Number of triples T.

    Returns
    -------
    jax.Array, shape (..., T, 8, 8)
        Each block reordered with the inverse permutation and the six results
        averaged; a density matrix independent of the labelling of the three qubits.
    """
    out = 0.0
    for k, p in enumerate(_PERMS3):
        inv = tuple(int(i) for i in np.argsort(p))
        out = out + permute_qubits3(tri_rho[..., k * n_triples : (k + 1) * n_triples, :, :], inv)
    return out / 6.0


def partial_trace_3q(rho3: jnp.ndarray, keep: tuple[int, ...]) -> jnp.ndarray:
    """Partial trace of three-qubit matrices onto a subset of their qubits.

    Parameters
    ----------
    rho3 : jax.Array, shape (..., 8, 8)
    keep : tuple of int
        Sorted, non-empty subset of (0, 1, 2).

    Returns
    -------
    jax.Array, shape (..., 2**len(keep), 2**len(keep))
    """
    r = rho3.reshape(rho3.shape[:-2] + (2,) * 6)
    row = "abc"
    col = "".join("def"[q] if q in keep else "abc"[q] for q in range(3))
    out = "".join("abc"[q] for q in keep) + "".join("def"[q] for q in keep)
    d = 2 ** len(keep)
    return jnp.einsum(f"...{row}{col}->...{out}", r).reshape(rho3.shape[:-2] + (d, d))
