"""Pauli algebra and conversions between density matrices and Pauli coordinates.

Conventions
-----------
* Pauli index ``a = 0, 1, 2, 3`` stands for ``I, X, Y, Z``.
* A single-qubit state is written ``rho = (I + r . sigma) / 2`` with Bloch vector
  ``r_a = Tr(rho sigma_a)``, ``a = 1, 2, 3``.
* A two-qubit state is written ``rho = (1/4) sum_{ab} T_ab sigma_a (x) sigma_b``
  with correlation matrix ``T_ab = Tr(rho sigma_a (x) sigma_b)`` and ``T_00 = 1``.
  The first tensor factor is the first qubit of the ordered pair.
* Three-qubit states are written analogously,
  ``rho = (1/8) sum_{abc} T_abc sigma_a (x) sigma_b (x) sigma_c``.

All conversion functions accept arbitrary leading batch axes.
"""

from __future__ import annotations

import numpy as np

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)

#: Stack of the four Paulis, shape (4, 2, 2), ordered I, X, Y, Z.
PAULIS = np.stack([I2, X, Y, Z])
#: Labels of the Pauli indices 0..3.
PAULI_LABELS = "IXYZ"

#: Two-qubit Pauli products, ``PAULIS2[a, b] = sigma_a (x) sigma_b``, shape (4, 4, 4, 4).
PAULIS2 = np.einsum("aij,bkl->abikjl", PAULIS, PAULIS).reshape(4, 4, 4, 4)

#: SWAP gate on two qubits; ``SWAP rho_ij SWAP = rho_ji``.
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


#: Three-qubit Pauli products, ``PAULIS3[a, b, c] = sigma_a (x) sigma_b (x) sigma_c``, shape (4, 4, 4, 8, 8).
PAULIS3 = np.einsum("aij,bkl,cmn->abcikmjln", PAULIS, PAULIS, PAULIS).reshape(4, 4, 4, 8, 8)


def rho1_from_bloch(r: np.ndarray) -> np.ndarray:
    """Single-qubit density matrix(es) from Bloch vector(s).

    Parameters
    ----------
    r : array, shape (..., 3)
        Bloch vector(s) ``(r_x, r_y, r_z)``.

    Returns
    -------
    array, shape (..., 2, 2), complex
    """
    r = np.asarray(r)
    return 0.5 * (I2 + np.einsum("...a,aij->...ij", r, PAULIS[1:]))


def bloch_from_rho1(rho: np.ndarray) -> np.ndarray:
    """Bloch vector(s) ``r_a = Re Tr(rho sigma_a)`` of single-qubit state(s), shape (..., 3)."""
    return np.real(np.einsum("...ij,aji->...a", rho, PAULIS[1:]))


def rho2_from_correlators(T: np.ndarray) -> np.ndarray:
    """Two-qubit density matrix(es) from a 4x4 correlation matrix ``T`` (``T_00`` should be 1).

    Parameters
    ----------
    T : array, shape (..., 4, 4)
        ``T_ab = <sigma_a (x) sigma_b>``, index 0 is the identity.

    Returns
    -------
    array, shape (..., 4, 4), complex
    """
    return 0.25 * np.einsum("...ab,abij->...ij", np.asarray(T), PAULIS2)


def correlators_from_rho2(rho: np.ndarray) -> np.ndarray:
    """Correlation matrix ``T_ab = Re Tr(rho sigma_a (x) sigma_b)``, shape (..., 4, 4)."""
    return np.real(np.einsum("...ij,abji->...ab", rho, PAULIS2))


def swap_pair(rho2: np.ndarray) -> np.ndarray:
    """Exchange the two qubits of two-qubit density matrix(es), shape (..., 4, 4)."""
    return SWAP @ rho2 @ SWAP


def partial_trace_2q(rho2: np.ndarray, keep: int) -> np.ndarray:
    """Reduce two-qubit matrix(es) to one qubit.

    Parameters
    ----------
    rho2 : array, shape (..., 4, 4)
    keep : int
        0 keeps the first qubit, 1 keeps the second.

    Returns
    -------
    array, shape (..., 2, 2)
    """
    r = rho2.reshape(rho2.shape[:-2] + (2, 2, 2, 2))
    if keep == 0:
        return np.einsum("...ijkj->...ik", r)
    return np.einsum("...ijil->...jl", r)


def rho3_from_correlators(T: np.ndarray) -> np.ndarray:
    """Three-qubit density matrix(es) from a correlation tensor ``T_abc = <sigma_a sigma_b sigma_c>``.

    Parameters
    ----------
    T : array, shape (..., 4, 4, 4)
        Index 0 is the identity; ``T_000`` should be 1.

    Returns
    -------
    array, shape (..., 8, 8), complex
    """
    return 0.125 * np.einsum("...abc,abcij->...ij", np.asarray(T), PAULIS3)


def correlators_from_rho3(rho: np.ndarray) -> np.ndarray:
    """Correlation tensor ``T_abc = Re Tr(rho sigma_a (x) sigma_b (x) sigma_c)``, shape (..., 4, 4, 4)."""
    return np.real(np.einsum("...ij,abcji->...abc", rho, PAULIS3))


#: The six orderings of three qubits, identity first.
PERMS3 = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))


def permute_qubits3(rho3: np.ndarray, perm: tuple[int, int, int]) -> np.ndarray:
    """Reorder the qubits of three-qubit matrix(es), shape (..., 8, 8).

    The k-th tensor factor of the result is factor ``perm[k]`` of the input, so for the
    RDM of the ordered triple (q0, q1, q2) the result is the RDM of
    (q_perm[0], q_perm[1], q_perm[2]).
    """
    r = np.asarray(rho3).reshape(rho3.shape[:-2] + (2,) * 6)
    n = r.ndim - 6
    axes = tuple(range(n)) + tuple(n + k for k in perm) + tuple(n + 3 + k for k in perm)
    return np.transpose(r, axes).reshape(rho3.shape)


def partial_trace_3q(rho3: np.ndarray, keep: tuple[int, ...]) -> np.ndarray:
    """Reduce three-qubit matrix(es) to a subset of their qubits.

    Parameters
    ----------
    rho3 : array, shape (..., 8, 8)
    keep : tuple of int
        Sorted subset of {0, 1, 2} of the qubits to keep.

    Returns
    -------
    array, shape (..., 2**len(keep), 2**len(keep))
    """
    r = np.asarray(rho3).reshape(rho3.shape[:-2] + (2,) * 6)
    letters_in, letters_out = "abc", "def"
    row = "".join(letters_in[q] for q in range(3))
    col = "".join(letters_out[q] if q in keep else letters_in[q] for q in range(3))
    out = "".join(letters_in[q] for q in keep) + "".join(letters_out[q] for q in keep)
    d = 2 ** len(keep)
    return np.einsum(f"...{row}{col}->...{out}", r).reshape(rho3.shape[:-2] + (d, d))
