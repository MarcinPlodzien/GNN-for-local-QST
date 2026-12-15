"""Evaluation metrics for reconstructed local RDMs (NumPy, batched, double precision).

For a prediction rho and a target tau the module provides

* the squared Hilbert-Schmidt distance  D_HS^2 = Tr[(rho - tau)(rho - tau)^dag],
* the Uhlmann fidelity                  F = (Tr sqrt(sqrt(rho) tau sqrt(rho)))^2,
* the trace distance                    D_tr = ||rho - tau||_1 / 2,
* the consistency between pair marginals and single-qubit RDMs,
* the mean absolute error of the two-point correlators <s_a^i s_b^j>, a, b in {X, Y, Z},
  derived from the pair RDMs,

and :func:`summarize`, which averages them over the qubits or pairs of a sample
and reports the mean and standard deviation over samples. All inputs are
promoted to complex128 before the computation.
"""

from __future__ import annotations

import numpy as np

from gnn_qst.quantum.paulis import correlators_from_rho2, partial_trace_2q


def hs2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Squared Hilbert-Schmidt distance over the last two axes.

    Parameters
    ----------
    a, b : np.ndarray, shape (..., d, d)

    Returns
    -------
    np.ndarray, shape (...)
        ``sum |a - b|^2`` over the matrix entries, in double precision.
    """
    d = _c128(a) - _c128(b)
    return np.sum(np.abs(d) ** 2, axis=(-2, -1))


def _c128(x: np.ndarray) -> np.ndarray:
    """Convert ``x`` to a complex128 array."""
    return np.asarray(x, dtype=np.complex128)


def _psd_sqrt(m: np.ndarray) -> np.ndarray:
    """Positive semidefinite square root of the Hermitian part of ``m`` (negative eigenvalues set to 0)."""
    w, v = np.linalg.eigh(0.5 * (m + np.conj(np.swapaxes(m, -1, -2))))
    w = np.sqrt(np.clip(w, 0, None))
    return np.einsum("...ij,...j,...kj->...ik", v, w, np.conj(v))


def fidelity(rho: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Uhlmann fidelity ``(Tr sqrt(sqrt(rho) tau sqrt(rho)))^2`` over the last two axes.

    Computed in double precision, because in single precision the square root
    amplifies spurious small eigenvalues of rank-deficient states.

    Parameters
    ----------
    rho, tau : np.ndarray, shape (..., d, d)
        Density matrices.

    Returns
    -------
    np.ndarray, shape (...)
        Fidelity, clipped to [0, 1].
    """
    rho, tau = _c128(rho), _c128(tau)
    s = _psd_sqrt(rho)
    inner = s @ tau @ s
    w = np.linalg.eigvalsh(0.5 * (inner + np.conj(np.swapaxes(inner, -1, -2))))
    return np.clip(np.sum(np.sqrt(np.clip(w, 0, None)), axis=-1) ** 2, 0.0, 1.0)


def trace_distance(rho: np.ndarray, tau: np.ndarray) -> np.ndarray:
    """Trace distance ``||rho - tau||_1 / 2`` over the last two axes.

    Parameters
    ----------
    rho, tau : np.ndarray, shape (..., d, d)
        Hermitian matrices.

    Returns
    -------
    np.ndarray, shape (...)
        Half the sum of the absolute eigenvalues of ``rho - tau``.
    """
    d = _c128(rho) - _c128(tau)
    w = np.linalg.eigvalsh(0.5 * (d + np.conj(np.swapaxes(d, -1, -2))))
    return 0.5 * np.sum(np.abs(w), axis=-1)


def consistency(rho1: np.ndarray, rho2: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    """Per-sample mismatch between pair marginals and single-qubit RDMs.

    For every pair (i, j) the error is ``D_HS^2(Tr_j rho_ij, rho_i) + D_HS^2(Tr_i rho_ij, rho_j)``,
    averaged over pairs.

    Parameters
    ----------
    rho1 : np.ndarray, shape (N, L, 2, 2)
        Single-qubit RDMs.
    rho2 : np.ndarray, shape (N, P, 4, 4)
        Pair RDMs in (i, j) order.
    pairs : np.ndarray, shape (P, 2), int
        Qubits (i, j) of every pair.

    Returns
    -------
    np.ndarray, shape (N,)
    """
    m0 = partial_trace_2q(rho2, 0)
    m1 = partial_trace_2q(rho2, 1)
    e = hs2(m0, rho1[:, pairs[:, 0]]) + hs2(m1, rho1[:, pairs[:, 1]])
    return e.mean(axis=-1)


def correlator_mae(rho2: np.ndarray, tau2: np.ndarray) -> np.ndarray:
    """Mean absolute error of the nine two-point correlators ``<s_a^i s_b^j>``, a, b in {X, Y, Z}.

    Parameters
    ----------
    rho2, tau2 : np.ndarray, shape (N, P, 4, 4)
        Predicted and target pair RDMs.

    Returns
    -------
    np.ndarray, shape (N,)
        Mean over pairs and the nine correlators.
    """
    d = correlators_from_rho2(rho2)[..., 1:, 1:] - correlators_from_rho2(tau2)[..., 1:, 1:]
    return np.abs(d).mean(axis=(-3, -2, -1))


def summarize(
    rho1: np.ndarray, rho2: np.ndarray, tau1: np.ndarray, tau2: np.ndarray, pairs: np.ndarray
) -> dict:
    """Dataset-level summary of the single-qubit and pair predictions.

    Each metric is first averaged over the qubits or pairs of a sample; the mean
    and standard deviation are then taken over samples.

    Parameters
    ----------
    rho1, tau1 : np.ndarray, shape (N, L, 2, 2)
        Predicted and target single-qubit RDMs.
    rho2, tau2 : np.ndarray, shape (N, P, 4, 4)
        Predicted and target pair RDMs.
    pairs : np.ndarray, shape (P, 2), int
        Qubits of every pair.

    Returns
    -------
    dict
        Keys ``pair_hs2, pair_fid, pair_td, node_hs2, node_fid, corr_mae,
        consistency``, each mapped to ``(mean, std)`` as floats.
    """
    per_sample = {
        "pair_hs2": hs2(rho2, tau2).mean(-1),
        "pair_fid": fidelity(rho2, tau2).mean(-1),
        "pair_td": trace_distance(rho2, tau2).mean(-1),
        "node_hs2": hs2(rho1, tau1).mean(-1),
        "node_fid": fidelity(rho1, tau1).mean(-1),
        "corr_mae": correlator_mae(rho2, tau2),
        "consistency": consistency(rho1, rho2, pairs),
    }
    return {k: (float(v.mean()), float(v.std())) for k, v in per_sample.items()}
