"""Sparse spin Hamiltonians on qubit graphs and their exact ground states.

All Hamiltonians are built directly in the computational basis with bit
operations and returned as ``scipy.sparse.csr_matrix`` of size ``2**L``.
Diagonal terms are evaluated from the spin variables ``z_q = +1`` for bit 0 and
``-1`` for bit 1 (eigenvalues of Z); X and XX + YY terms are off-diagonal bit
flips. Ground states are obtained with Lanczos (``scipy.sparse.linalg.eigsh``),
or by dense diagonalisation for dimension at most 64.

The couplings live on the edges of a :class:`QubitGraph`, in the order of
``graph.edges``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from gnn_qst.quantum.graphs import QubitGraph
from gnn_qst.quantum.states import basis_bits


def _z_values(L: int) -> np.ndarray:
    """``z[s, q] = +-1`` for every basis state s and qubit q, shape (2**L, L)."""
    return 1.0 - 2.0 * basis_bits(L).astype(float)


def _flip_mask(L: int, q: int) -> int:
    """Integer with only the bit of qubit ``q`` set (qubit 0 is the most significant bit)."""
    """Return the bit mask that flips site q with site zero most significant."""
    return 1 << (L - 1 - q)


def tfim(graph: QubitGraph, J: np.ndarray | float, h: np.ndarray | float) -> sp.csr_matrix:
    """Transverse-field Ising model ``H = - sum_<ij> J_ij Z_i Z_j - sum_i h_i X_i``.

    Parameters
    ----------
    graph : QubitGraph
        Interaction graph.
    J : float or array, shape (P,)
        Coupling per edge, in the order of ``graph.edges``.
    h : float or array, shape (L,)
        Transverse field per qubit.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (2**L, 2**L)
    """
    L, P = graph.L, graph.n_pairs
    J = np.broadcast_to(np.asarray(J, dtype=float), (P,))
    h = np.broadcast_to(np.asarray(h, dtype=float), (L,))
    z = _z_values(L)
    diag = np.zeros(2**L)
    for (i, j), Jij in zip(graph.edges, J):
        diag -= Jij * z[:, i] * z[:, j]
    idx = np.arange(2**L)
    rows, cols, vals = [idx], [idx], [diag]
    for q in range(L):
        rows.append(idx)
        cols.append(idx ^ _flip_mask(L, q))
        vals.append(np.full(2**L, -h[q]))
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2**L, 2**L)
    )


def xxz(
    graph: QubitGraph,
    Jxy: np.ndarray | float,
    Delta: np.ndarray | float,
    hz: np.ndarray | float = 0.0,
) -> sp.csr_matrix:
    """XXZ model ``H = sum_<ij> Jxy_ij (X_i X_j + Y_i Y_j) + Delta_ij Z_i Z_j + sum_i hz_i Z_i``.

    ``X_i X_j + Y_i Y_j`` maps ``|..0..1..> <-> |..1..0..>`` with amplitude 2.

    Parameters
    ----------
    graph : QubitGraph
        Interaction graph.
    Jxy, Delta : float or array, shape (P,)
        Exchange and anisotropy per edge, in the order of ``graph.edges``.
    hz : float or array, shape (L,)
        Longitudinal field per qubit.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (2**L, 2**L)
    """
    L, P = graph.L, graph.n_pairs
    Jxy = np.broadcast_to(np.asarray(Jxy, dtype=float), (P,))
    Delta = np.broadcast_to(np.asarray(Delta, dtype=float), (P,))
    hz = np.broadcast_to(np.asarray(hz, dtype=float), (L,))
    z = _z_values(L)
    bits = basis_bits(L)
    idx = np.arange(2**L)
    diag = z @ hz
    rows, cols, vals = [], [], []
    for (i, j), jxy, dz in zip(graph.edges, Jxy, Delta):
        diag = diag + dz * z[:, i] * z[:, j]
        differ = bits[:, i] != bits[:, j]
        src = idx[differ]
        rows.append(src)
        cols.append(src ^ _flip_mask(L, i) ^ _flip_mask(L, j))
        vals.append(np.full(src.size, 2.0 * jxy))
    rows.append(idx)
    cols.append(idx)
    vals.append(diag)
    return sp.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2**L, 2**L)
    )


def ground_state(H: sp.spmatrix, rng: np.random.Generator | None = None) -> np.ndarray:
    """Lowest eigenvector of a sparse Hermitian matrix (normalised, complex).

    Dimensions up to 64 are diagonalised densely; larger ones use ``eigsh``
    with a starting vector drawn from ``rng`` (or ARPACK's default if ``None``).
    For a degenerate ground space an arbitrary vector of it is returned.
    """
    n = H.shape[0]
    if n <= 64:
        w, v = np.linalg.eigh(H.toarray())
        psi = v[:, 0]
    else:
        v0 = None if rng is None else rng.normal(size=n)
        w, v = spla.eigsh(H, k=1, which="SA", v0=v0)
        psi = v[:, 0]
    psi = psi.astype(complex)
    return psi / np.linalg.norm(psi)
