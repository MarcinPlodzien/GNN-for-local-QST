"""State-vector utilities for L qubits.

Convention: qubit 0 is the most significant bit of the computational-basis
index, i.e. the first axis when the state vector is reshaped to ``(2,)*L``.
Basis state ``|0>`` is the +1 eigenstate of Z.

Pure states are stored as complex vectors of length ``2**L``. Gates are applied
by reshaping the vector to a rank-L tensor and contracting the gate with the
target axes, so memory and time scale as ``2**L``. Reduced density matrices
are obtained the same way, by moving the kept axes to the front and forming
``t t^dag`` of the resulting (d_kept, 2**L / d_kept) matrix.
"""

from __future__ import annotations

import numpy as np


def basis_bits(L: int) -> np.ndarray:
    """Bits of all computational-basis indices, shape (2**L, L), qubit 0 first."""
    idx = np.arange(2**L)[:, None]
    shifts = (L - 1 - np.arange(L))[None, :]
    return ((idx >> shifts) & 1).astype(np.uint8)


def zero_state(L: int) -> np.ndarray:
    """Computational-basis state ``|0...0>`` of L qubits, length ``2**L``."""
    psi = np.zeros(2**L, dtype=complex)
    psi[0] = 1.0
    return psi


def product_state(single_qubit_states: np.ndarray) -> np.ndarray:
    """Tensor product of single-qubit state vectors.

    Parameters
    ----------
    single_qubit_states : array, shape (L, 2)
        Row ``q`` is the state of qubit ``q``.

    Returns
    -------
    array, length ``2**L``, complex
    """
    psi = np.array([1.0 + 0j])
    for phi in single_qubit_states:
        psi = np.kron(psi, phi)
    return psi


def apply_1q(psi: np.ndarray, U: np.ndarray, q: int, L: int) -> np.ndarray:
    """Apply a 2x2 unitary ``U`` to qubit ``q`` of an L-qubit state; returns a new vector."""
    t = psi.reshape((2,) * L)
    t = np.tensordot(U, t, axes=([1], [q]))  # new axis 0 is qubit q
    t = np.moveaxis(t, 0, q)
    return t.reshape(-1)


def apply_2q(psi: np.ndarray, U: np.ndarray, q1: int, q2: int, L: int) -> np.ndarray:
    """Apply a 4x4 unitary ``U`` to the ordered qubit pair ``(q1, q2)``; returns a new vector.

    The first tensor factor of ``U`` acts on ``q1``.
    """
    t = psi.reshape((2,) * L)
    U4 = U.reshape(2, 2, 2, 2)
    t = np.tensordot(U4, t, axes=([2, 3], [q1, q2]))  # new axes 0, 1 are q1, q2
    t = np.moveaxis(t, [0, 1], [q1, q2])
    return t.reshape(-1)


def rdm1(psi: np.ndarray, q: int, L: int) -> np.ndarray:
    """Reduced density matrix of qubit ``q`` of a pure state, shape (2, 2)."""
    t = np.moveaxis(psi.reshape((2,) * L), q, 0).reshape(2, -1)
    return t @ t.conj().T


def rdm2(psi: np.ndarray, q1: int, q2: int, L: int) -> np.ndarray:
    """Reduced density matrix of the ordered pair ``(q1, q2)``, shape (4, 4), q1 first factor."""
    t = np.moveaxis(psi.reshape((2,) * L), [q1, q2], [0, 1]).reshape(4, -1)
    return t @ t.conj().T


def rdm3(psi: np.ndarray, q1: int, q2: int, q3: int, L: int) -> np.ndarray:
    """Reduced density matrix of the ordered triple ``(q1, q2, q3)``, shape (8, 8), q1 first factor."""
    t = np.moveaxis(psi.reshape((2,) * L), [q1, q2, q3], [0, 1, 2]).reshape(8, -1)
    return t @ t.conj().T


def triple_rdms(psi: np.ndarray, L: int, triples: np.ndarray) -> np.ndarray:
    """Three-qubit RDMs of the listed ordered triples.

    Parameters
    ----------
    psi : array, length ``2**L``
    L : int
    triples : int array, shape (T, 3)

    Returns
    -------
    array, shape (T, 8, 8), complex
    """
    if len(triples) == 0:
        return np.zeros((0, 8, 8), dtype=complex)
    return np.stack([rdm3(psi, int(a), int(b), int(c), L) for a, b, c in triples])


def local_rdms(psi: np.ndarray, L: int, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All single-qubit RDMs and the two-qubit RDMs of the listed pairs.

    Parameters
    ----------
    psi : array, length ``2**L``
        State vector.
    L : int
        Number of qubits.
    pairs : int array, shape (P, 2)
        Ordered pairs; the first qubit of each pair is the first tensor factor.

    Returns
    -------
    rho1 : array, shape (L, 2, 2), complex
    rho2 : array, shape (P, 4, 4), complex
    """
    rho1 = np.stack([rdm1(psi, q, L) for q in range(L)])
    if len(pairs) == 0:
        return rho1, np.zeros((0, 4, 4), dtype=complex)
    rho2 = np.stack([rdm2(psi, int(i), int(j), L) for i, j in pairs])
    return rho1, rho2


def haar_unitary(n: int, rng: np.random.Generator) -> np.ndarray:
    """Haar-random ``n x n`` unitary.

    QR decomposition of a complex Ginibre matrix, with the phases of the
    diagonal of R absorbed into Q so that the distribution is exactly Haar
    (F. Mezzadri, Notices Amer. Math. Soc. 54, 592 (2007), arXiv:math-ph/0609050).
    """
    A = (rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) / np.sqrt(2)
    Q, R = np.linalg.qr(A)
    d = np.diag(R)
    return Q * (d / np.abs(d))[None, :]
