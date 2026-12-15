"""Node, edge and triple features for the GNN, and the real Cholesky parametrisation.

Cholesky parametrisation
------------------------
A ``d x d`` density matrix is written ``rho = C C^dag / Tr(C C^dag)`` with ``C``
lower triangular. ``C`` is stored as a real vector of length ``d**2``:

    [ diag(C) (d reals) | Re of strict lower triangle | Im of strict lower triangle ]

so ``d = 2`` gives 4 numbers, ``d = 4`` gives 16 and ``d = 8`` gives 64. Any
real vector maps to a valid density matrix, which keeps the GNN output physical.
This is the Cholesky positivity construction of Macarone Palmieri et al.,
Phys. Rev. Research 6, 033248 (2024), applied to local RDMs instead of the full state.

Feature layout
--------------
Here ``n`` are shot counts behind each estimate and ``N_tot`` the total number
of shots of the sample.

Node i (``NODE_DIM = 11``)::

    [ <X>, <Y>, <Z> | n_a * 3 / N_tot (a = X, Y, Z) | log10(1 + N_tot) / 6
      | chol(rho_i^raw) (4) ]

Directed edge i -> j (``EDGE_DIM = 34``)::

    [ <s_a^i s_b^j> (9, row a = basis of i) | n_ab * 9 / N_tot (9)
      | chol(rho_ij^raw) (16) ]

Oriented triple (``TRIPLE_DIM = 118``)::

    [ three-body correlators (27, axes in the qubit order of the orientation)
      | their counts * 27 / N_tot (27) | chol(raw three-qubit RDM in that order) (64) ]

Every triple appears in all six orientations (``PERMS3``), so that the features
do not single out an ordering of its qubits.

The features contain measurement data only (no calibration results), so the
network treats the device as a black box. The Cholesky block is always last,
because the network adds its corrections to it.

For the reverse edge j -> i the 3x3 blocks are transposed and the raw RDM is
SWAP-conjugated, so the features always refer to (sender, receiver) order.
The raw RDMs are the projected linear-inversion estimates
(:func:`~gnn_qst.measurement.estimators.projected_li_rdms`). The count features
tell the network how many shots stand behind each number, and the global shot
level tells it the overall noise scale. None of the features depends on L, so
the same network applies to any system size.
"""

from __future__ import annotations

import numpy as np

from gnn_qst.measurement.estimators import LocalEstimates, TripleEstimates
from gnn_qst.quantum.paulis import PERMS3, permute_qubits3, swap_pair

NODE_DIM = 11
EDGE_DIM = 34
TRIPLE_DIM = 118
#: Weight of the identity mixed in by :func:`chol_params` before the Cholesky factorisation.
CHOL_EPS = 1e-4


def _tril(d: int):
    """Row and column indices of the strict lower triangle of a d x d matrix."""
    return np.tril_indices(d, -1)


def chol_params(rho: np.ndarray, eps: float = CHOL_EPS) -> np.ndarray:
    """Real Cholesky vector(s) of density matrices, shape (..., d, d) -> (..., d**2).

    The matrix is replaced by ``(rho + eps I) / (1 + d eps)`` so that
    rank-deficient matrices (e.g. pure states) have a unique Cholesky factor
    with positive diagonal. The layout of the output is given in the module
    docstring.
    """
    d = rho.shape[-1]
    reg = (rho + eps * np.eye(d)) / (1 + d * eps)
    reg = 0.5 * (reg + np.conj(np.swapaxes(reg, -1, -2)))
    C = np.linalg.cholesky(reg)
    il = _tril(d)
    diag = np.real(np.diagonal(C, axis1=-2, axis2=-1))
    low = C[..., il[0], il[1]]
    return np.concatenate([diag, np.real(low), np.imag(low)], axis=-1)


#: Weight of the identity added before normalisation so that every finite input,
#: including the zero vector, maps to a finite unit-trace state.
FLOOR = 1e-8


def params_to_rho_np(params: np.ndarray, d: int) -> np.ndarray:
    """Inverse of :func:`chol_params` (NumPy version, for checks and analysis).

    Mirrors :func:`gnn_qst.model.physical.params_to_rho`: the vector is rescaled
    to unit norm before the product (no overflow), and ``FLOOR * I`` is added
    before normalising (the zero vector maps to I/d).
    """
    params = np.asarray(params, dtype=float)
    params = params / np.sqrt(np.sum(params**2, axis=-1, keepdims=True) + 1e-24)
    n = d * (d - 1) // 2
    C = np.zeros(params.shape[:-1] + (d, d), dtype=complex)
    idx = np.arange(d)
    C[..., idx, idx] = params[..., :d]
    il = _tril(d)
    C[..., il[0], il[1]] = params[..., d : d + n] + 1j * params[..., d + n :]
    rho = C @ np.conj(np.swapaxes(C, -1, -2)) + FLOOR * np.eye(d)
    return rho / np.trace(rho, axis1=-2, axis2=-1)[..., None, None]


def node_features(est: LocalEstimates, rho1_raw: np.ndarray) -> np.ndarray:
    """Node feature matrix, shape (L, NODE_DIM), float32.

    Parameters
    ----------
    est : LocalEstimates
    rho1_raw : array, shape (L, 2, 2)
        Projected linear-inversion single-qubit RDMs.
    """
    L = est.node_mean.shape[0]
    N = max(est.total_shots, 1)
    g = np.full((L, 1), np.log10(1 + est.total_shots) / 6.0)
    return np.concatenate([est.node_mean, est.node_count * 3.0 / N, g, chol_params(rho1_raw)], axis=1).astype(
        np.float32
    )


def edge_features(est: LocalEstimates, rho2_raw: np.ndarray) -> np.ndarray:
    """Directed-edge feature matrix, shape (2P, EDGE_DIM), float32.

    Rows ``0..P-1`` are the forward edges ``i -> j`` of the pairs, rows ``P..2P-1``
    the reversed edges ``j -> i`` (3x3 blocks transposed, RDM SWAP-conjugated).

    Parameters
    ----------
    est : LocalEstimates
    rho2_raw : array, shape (P, 4, 4)
        Projected linear-inversion two-qubit RDMs of the pairs.
    """
    P = est.pair_mean.shape[0]
    N = max(est.total_shots, 1)
    fwd = np.concatenate(
        [
            est.pair_mean.reshape(P, 9),
            (est.pair_count * 9.0 / N).reshape(P, 9),
            chol_params(rho2_raw),
        ],
        axis=1,
    )
    bwd = np.concatenate(
        [
            np.swapaxes(est.pair_mean, 1, 2).reshape(P, 9),
            (np.swapaxes(est.pair_count, 1, 2) * 9.0 / N).reshape(P, 9),
            chol_params(swap_pair(rho2_raw)),
        ],
        axis=1,
    )
    return np.concatenate([fwd, bwd], axis=0).astype(np.float32)


def triple_features(te: TripleEstimates, rho3_raw: np.ndarray, total_shots: int) -> np.ndarray:
    """Oriented-triple feature matrix, shape (6T, TRIPLE_DIM).

    Block ``k`` (rows ``kT .. (k+1)T - 1``) holds every triple in the orientation
    ``PERMS3[k]``: for the triple (a, b, c) and permutation p, the qubit order
    ``((a, b, c)[p[0]], (a, b, c)[p[1]], (a, b, c)[p[2]])``.

    Parameters
    ----------
    te : TripleEstimates
    rho3_raw : array, shape (T, 8, 8)
        Projected linear-inversion three-qubit RDMs of the triples.
    total_shots : int
        Total number of shots of the sample (normalises the counts).
    """
    T = te.corr.shape[0]
    if T == 0:
        return np.zeros((0, TRIPLE_DIM), np.float32)
    N = max(total_shots, 1)
    three = te.corr[:, 1:, 1:, 1:]
    blocks = []
    for p in PERMS3:
        ax = (0,) + tuple(1 + k for k in p)
        blocks.append(
            np.concatenate(
                [
                    np.transpose(three, ax).reshape(T, 27),
                    (np.transpose(te.count, ax) * 27.0 / N).reshape(T, 27),
                    chol_params(permute_qubits3(rho3_raw, p)),
                ],
                axis=1,
            )
        )
    return np.concatenate(blocks, axis=0).astype(np.float32)


def oriented_triple_nodes(triples: np.ndarray) -> np.ndarray:
    """Qubits of every oriented triple, shape (6T, 3), in the block order of :func:`triple_features`."""
    triples = np.asarray(triples).reshape(-1, 3)
    return np.concatenate([triples[:, list(p)] for p in PERMS3], axis=0).astype(np.int32)
