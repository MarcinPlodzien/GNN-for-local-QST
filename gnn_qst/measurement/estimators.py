"""Estimators of local Pauli expectation values and linear-inversion RDMs.

From outcome bits and settings we estimate, for every qubit i and basis a,

    <sigma_a^i>  ~  mean of s_i over all shots in which qubit i was measured in basis a,

and for every graph pair (i, j) and bases (a, b),

    <sigma_a^i sigma_b^j>  ~  mean of s_i s_j over shots with bases (a, b) on (i, j),

where ``s = 1 - 2 * bit`` is the +-1 outcome. These conditional means are
unbiased for ideal measurements. The number of contributing shots is returned
as well, because it sets the statistical uncertainty; it is part of the GNN
input features. Three-body correlators of qubit triples are estimated in the
same way (:func:`estimate_triples`).

Cells that were never measured (count 0) are filled with 0. Averaged over
random settings, this shrinks a correlator towards zero: with M random settings
a given pair cell is missed with probability (8/9)^M, so the zero-filled
estimate has expectation [1 - (8/9)^M] times the true value, independent of the
shots per setting.

The estimates define a linear-inversion RDM, which in general is not
positive. :func:`project_to_physical` maps it to the closest density matrix in
the Frobenius norm (Smolin, Gambetta, Smith, PRL 108, 070502 (2012),
arXiv:1106.5458). The resulting projected linear inversion
(:func:`projected_li_rdms`) is the baseline estimator. Independent readout
errors can be inverted beforehand with :func:`readout_mitigated` and
:func:`readout_mitigated_triples`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from gnn_qst.quantum.paulis import rho1_from_bloch, rho2_from_correlators, rho3_from_correlators


@dataclass
class LocalEstimates:
    """Measured local Pauli data of one sample.

    Attributes
    ----------
    node_mean : (L, 3) estimated <X>, <Y>, <Z> per qubit
    node_count : (L, 3) number of shots behind each estimate
    pair_mean : (P, 3, 3) estimated <sigma_a^i sigma_b^j> for the listed pairs (i, j);
        row index a is the basis of i
    pair_count : (P, 3, 3) number of shots behind each estimate
    total_shots : total number of shots in the experiment (M * S)
    """

    node_mean: np.ndarray
    node_count: np.ndarray
    pair_mean: np.ndarray
    pair_count: np.ndarray
    total_shots: int


def estimate_local(bits: np.ndarray, settings: np.ndarray, pairs: np.ndarray) -> LocalEstimates:
    """Conditional-mean estimates of one- and two-body Pauli expectation values.

    Parameters
    ----------
    bits : (M, S, L) outcome bits
    settings : (M, L) bases in {0, 1, 2}
    pairs : (P, 2) qubit pairs

    Returns
    -------
    LocalEstimates
        Unmeasured cells have mean 0 and count 0.
    """
    M, S, L = bits.shape
    s = 1.0 - 2.0 * bits.astype(np.float64)  # (M, S, L)
    B = np.eye(3)[settings]  # (M, L, 3) one-hot bases
    s_sum = s.sum(axis=1)  # (M, L)

    node_sum = np.einsum("ml,mla->la", s_sum, B)
    node_count = S * B.sum(axis=0)
    node_mean = np.divide(node_sum, node_count, out=np.zeros_like(node_sum), where=node_count > 0)

    P = len(pairs)
    if P:
        left, right = pairs[:, 0], pairs[:, 1]
        ss = (s[:, :, left] * s[:, :, right]).sum(axis=1)  # (M, P)
        pair_sum = np.einsum("mp,mpa,mpb->pab", ss, B[:, left], B[:, right])
        pair_count = S * np.einsum("mpa,mpb->pab", B[:, left], B[:, right])
        pair_mean = np.divide(pair_sum, pair_count, out=np.zeros_like(pair_sum), where=pair_count > 0)
    else:
        pair_mean = np.zeros((0, 3, 3))
        pair_count = np.zeros((0, 3, 3))
    return LocalEstimates(node_mean, node_count, pair_mean, pair_count, int(M * S))


def correlation_matrices(est: LocalEstimates, pairs: np.ndarray) -> np.ndarray:
    """Assemble 4x4 correlation matrices ``T`` (with ``T_00 = 1``) for every pair, shape (P, 4, 4).

    The one-body entries are the single-qubit estimates from all shots, the
    two-body block is ``est.pair_mean``.
    """
    P = len(pairs)
    T = np.zeros((P, 4, 4))
    T[:, 0, 0] = 1.0
    T[:, 1:, 0] = est.node_mean[pairs[:, 0]]
    T[:, 0, 1:] = est.node_mean[pairs[:, 1]]
    T[:, 1:, 1:] = est.pair_mean
    return T


def linear_inversion_rdms(est: LocalEstimates, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unconstrained linear-inversion RDMs (may have negative eigenvalues).

    Returns
    -------
    rho1 : array, shape (L, 2, 2)
    rho2 : array, shape (P, 4, 4)
    """
    return rho1_from_bloch(est.node_mean), rho2_from_correlators(correlation_matrices(est, pairs))


def project_to_physical(rho: np.ndarray) -> np.ndarray:
    """Closest density matrix in the Frobenius norm, for matrices of shape (..., d, d).

    The input is first Hermitised and its eigenvalues are rescaled to unit sum
    (when the trace is not close to 0). Then the eigenvalue-truncation algorithm
    of Smolin, Gambetta and Smith, PRL 108, 070502 (2012) is applied: going from
    the smallest eigenvalue upwards, eigenvalues are set to zero and their weight
    is distributed equally over the remaining ones, until all are non-negative.
    The eigenvectors are kept.
    """
    rho = np.asarray(rho)
    shape = rho.shape
    flat = rho.reshape(-1, shape[-2], shape[-1])
    flat = 0.5 * (flat + np.conj(np.swapaxes(flat, -1, -2)))
    w, v = np.linalg.eigh(flat)  # ascending
    d = shape[-1]
    w_new = np.empty_like(w)
    for n in range(len(w)):
        mu = w[n][::-1].copy()  # descending
        mu /= mu.sum() if abs(mu.sum()) > 1e-12 else 1.0
        acc, i = 0.0, d
        while i > 0 and mu[i - 1] + acc / i < 0:
            acc += mu[i - 1]
            mu[i - 1] = 0.0
            i -= 1
        mu[:i] += acc / i
        w_new[n] = mu[::-1]
    out = np.einsum("nij,nj,nkj->nik", v, w_new, np.conj(v))
    return out.reshape(shape)


def projected_li_rdms(est: LocalEstimates, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Projected linear inversion: linear inversion followed by :func:`project_to_physical`.

    Returns
    -------
    rho1 : array, shape (L, 2, 2)
    rho2 : array, shape (P, 4, 4)
    """
    r1, r2 = linear_inversion_rdms(est, pairs)
    return project_to_physical(r1), project_to_physical(r2)


def readout_mitigated(
    est: LocalEstimates, p01: np.ndarray, p10: np.ndarray, pairs: np.ndarray
) -> LocalEstimates:
    """Invert independent readout flips using calibrated rates (standard readout-error mitigation).

    For a flip model with ``P(1|0) = p01``, ``P(0|1) = p10`` the measured mean
    of a +-1 outcome is ``m = a + b s`` with ``a = p10 - p01`` and
    ``b = 1 - p01 - p10``. Hence ``s = (m - a) / b`` for single qubits, and

        <s_i s_j> = (m_ij - a_i a_j - a_i b_j s_j - b_i a_j s_i) / (b_i b_j)

    for pairs (independent flips assumed; crosstalk is not inverted). ``b`` is
    bounded below by 0.05 to avoid amplifying noise without limit. Corrected
    values are clipped to [-1, 1]; unmeasured cells stay 0.

    Parameters
    ----------
    est : LocalEstimates
    p01, p10 : arrays, shape (L,)
        Calibrated flip probabilities, e.g. from
        :func:`~gnn_qst.measurement.sampling.calibrate_readout`.
    pairs : int array, shape (P, 2)

    Returns
    -------
    LocalEstimates
        Corrected means with the original counts.
    """
    a = p10 - p01
    b = np.clip(1.0 - p01 - p10, 0.05, None)
    seen1 = est.node_count > 0
    s1 = np.where(seen1, np.clip((est.node_mean - a[:, None]) / b[:, None], -1, 1), 0.0)
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        ai, aj, bi, bj = a[i][:, None, None], a[j][:, None, None], b[i][:, None, None], b[j][:, None, None]
        si, sj = s1[i][:, :, None], s1[j][:, None, :]
        s2 = (est.pair_mean - ai * aj - ai * bj * sj - bi * aj * si) / (bi * bj)
        s2 = np.where(est.pair_count > 0, np.clip(s2, -1, 1), 0.0)
    else:
        s2 = est.pair_mean
    return LocalEstimates(s1, est.node_count, s2, est.pair_count, est.total_shots)


# ------------------------------------------------------------------ three-qubit data
@dataclass
class TripleEstimates:
    """Measured three-qubit Pauli data of one sample.

    Attributes
    ----------
    corr : (T, 4, 4, 4) correlation tensors ``<sigma_a sigma_b sigma_c>`` of the ordered
        triples, index 0 = identity. ``corr[:, 0, 0, 0] = 1``; one-body entries are the
        single-qubit estimates from all shots; two-body entries are the conditional means
        over shots with the two bases; three-body entries the conditional means over shots
        with all three bases. Unmeasured cells are 0.
    count : (T, 3, 3, 3) number of shots behind each three-body entry
    """

    corr: np.ndarray
    count: np.ndarray


def _pair_means(s, B, S, i, j):
    """Conditional means of two-body products for index arrays ``i, j``, shape (len(i), 3, 3)."""
    ss = (s[:, :, i] * s[:, :, j]).sum(axis=1)
    tot = np.einsum("mp,mpa,mpb->pab", ss, B[:, i], B[:, j])
    cnt = S * np.einsum("mpa,mpb->pab", B[:, i], B[:, j])
    return np.divide(tot, cnt, out=np.zeros_like(tot), where=cnt > 0)


def estimate_triples(
    bits: np.ndarray, settings: np.ndarray, triples: np.ndarray, node_mean: np.ndarray
) -> TripleEstimates:
    """Conditional-mean estimates of the correlation tensors of ordered triples.

    Parameters
    ----------
    bits : (M, S, L) outcome bits
    settings : (M, L) bases in {0, 1, 2}
    triples : (T, 3) ordered qubit triples
    node_mean : (L, 3) single-qubit estimates from all shots (as in :func:`estimate_local`)

    Returns
    -------
    TripleEstimates
    """
    T = len(triples)
    if T == 0:
        return TripleEstimates(np.zeros((0, 4, 4, 4)), np.zeros((0, 3, 3, 3)))
    M, S, L = bits.shape
    s = 1.0 - 2.0 * bits.astype(np.float64)
    B = np.eye(3)[settings]
    a, b, c = triples[:, 0], triples[:, 1], triples[:, 2]
    sss = (s[:, :, a] * s[:, :, b] * s[:, :, c]).sum(axis=1)  # (M, T)
    tot3 = np.einsum("mt,mtx,mty,mtz->txyz", sss, B[:, a], B[:, b], B[:, c])
    cnt3 = S * np.einsum("mtx,mty,mtz->txyz", B[:, a], B[:, b], B[:, c])
    corr = np.zeros((T, 4, 4, 4))
    corr[:, 0, 0, 0] = 1.0
    corr[:, 1:, 0, 0] = node_mean[a]
    corr[:, 0, 1:, 0] = node_mean[b]
    corr[:, 0, 0, 1:] = node_mean[c]
    corr[:, 1:, 1:, 0] = _pair_means(s, B, S, a, b)
    corr[:, 1:, 0, 1:] = _pair_means(s, B, S, a, c)
    corr[:, 0, 1:, 1:] = _pair_means(s, B, S, b, c)
    corr[:, 1:, 1:, 1:] = np.divide(tot3, cnt3, out=np.zeros_like(tot3), where=cnt3 > 0)
    return TripleEstimates(corr, cnt3)


def linear_inversion_rdm3(te: TripleEstimates) -> np.ndarray:
    """Unconstrained linear-inversion three-qubit RDMs, shape (T, 8, 8)."""
    return rho3_from_correlators(te.corr)


def _assignment_inverse(p01: np.ndarray, p10: np.ndarray) -> np.ndarray:
    """Per-qubit inverse of the readout map on Pauli indices, shape (L, 4, 4).

    For independent flips the measured mean in basis a is ``alpha + beta <sigma_a>``
    with ``alpha = p10 - p01``, ``beta = 1 - p01 - p10``, and the identity component is
    unchanged. As a matrix on the index (0, x, y, z): ``A = [[1, 0], [alpha 1, beta I]]``,
    whose inverse is ``[[1, 0], [-alpha/beta 1, I/beta]]``. ``beta`` is bounded below by
    0.05 as in :func:`readout_mitigated`.
    """
    a = p10 - p01
    b = np.clip(1.0 - p01 - p10, 0.05, None)
    Ainv = np.zeros((len(a), 4, 4))
    Ainv[:, 0, 0] = 1.0
    for k in range(1, 4):
        Ainv[:, k, 0] = -a / b
        Ainv[:, k, k] = 1.0 / b
    return Ainv


def readout_mitigated_triples(
    te: TripleEstimates, p01: np.ndarray, p10: np.ndarray, triples: np.ndarray
) -> TripleEstimates:
    """Invert independent readout flips in the triple correlation tensors.

    For independent flips the measured tensor is ``A_a (x) A_b (x) A_c`` applied to the
    noiseless tensor (see :func:`_assignment_inverse`); applying the inverse maps
    removes the bias of independent flips. Crosstalk is not inverted. The
    corrected entries are clipped to [-1, 1]. Unmeasured cells at every order
    retain the zero placeholder used by :func:`estimate_triples`.
    """
    if len(triples) == 0:
        return te
    Ainv = _assignment_inverse(p01, p10)
    a, b, c = triples[:, 0], triples[:, 1], triples[:, 2]
    corr = np.einsum("tad,tbe,tcf,tdef->tabc", Ainv[a], Ainv[b], Ainv[c], te.corr)
    corr = np.clip(corr, -1.0, 1.0)
    corr[:, 0, 0, 0] = 1.0
    # Asymmetric readout correction adds offsets even to zero placeholders.
    # A lower-order term is observed if any setting matches its active axes.
    # Sum over the omitted axes, which are labelled I (index zero) in corr.
    seen = te.count > 0
    corr[:, 1:, 0, 0] *= seen.any(axis=(2, 3))
    corr[:, 0, 1:, 0] *= seen.any(axis=(1, 3))
    corr[:, 0, 0, 1:] *= seen.any(axis=(1, 2))
    corr[:, 1:, 1:, 0] *= seen.any(axis=3)
    corr[:, 1:, 0, 1:] *= seen.any(axis=2)
    corr[:, 0, 1:, 1:] *= seen.any(axis=1)
    corr[:, 1:, 1:, 1:] *= seen
    return TripleEstimates(corr, te.count)
