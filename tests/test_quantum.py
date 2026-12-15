"""Tests of Pauli algebra, state utilities, Hamiltonians and ensembles."""

import numpy as np
import pytest

from gnn_qst.quantum import ensembles, hamiltonians, paulis, states
from gnn_qst.quantum.graphs import chain, complete, ladder, ring, with_next_nearest


def rand_rho(d, rng):
    A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    r = A @ A.conj().T
    return r / np.trace(r)


def test_pauli_roundtrips():
    rng = np.random.default_rng(0)
    r1 = rand_rho(2, rng)
    assert np.allclose(paulis.rho1_from_bloch(paulis.bloch_from_rho1(r1)), r1)
    r2 = rand_rho(4, rng)
    T = paulis.correlators_from_rho2(r2)
    assert np.isclose(T[0, 0], 1.0)
    assert np.allclose(paulis.rho2_from_correlators(T), r2)


def test_partial_trace_and_swap():
    rng = np.random.default_rng(1)
    a, b = rand_rho(2, rng), rand_rho(2, rng)
    r = np.kron(a, b)
    assert np.allclose(paulis.partial_trace_2q(r, 0), a)
    assert np.allclose(paulis.partial_trace_2q(r, 1), b)
    assert np.allclose(paulis.swap_pair(r), np.kron(b, a))


def test_rdms_of_product_state():
    rng = np.random.default_rng(2)
    singles = np.stack([states.haar_unitary(2, rng)[:, 0] for _ in range(4)])
    psi = states.product_state(singles)
    pairs = np.array([[0, 2], [1, 3]])
    r1, r2 = states.local_rdms(psi, 4, pairs)
    for q in range(4):
        assert np.allclose(r1[q], np.outer(singles[q], singles[q].conj()))
    assert np.allclose(r2[0], np.kron(r1[0], r1[2]))


def test_apply_2q_ordering():
    # CNOT with control q1=0 and target q2=2 on |100> -> |101>
    cnot = np.eye(4)[[0, 1, 3, 2]]
    psi = np.zeros(8, complex)
    psi[0b100] = 1
    out = states.apply_2q(psi, cnot, 0, 2, 3)
    assert np.isclose(abs(out[0b101]), 1)


def test_graphs():
    assert chain(5).n_pairs == 4
    assert ring(5).n_pairs == 5
    assert complete(5).n_pairs == 10
    assert ladder(3).L == 6 and ladder(3).n_pairs == 7
    g = chain(4)
    assert np.array_equal(g.senders[:3], g.receivers[3:])
    assert with_next_nearest(chain(4)).n_pairs == 5
    layers = complete(6).edge_coloring()
    assert sum(len(x) for x in layers) == 15
    for layer in layers:  # each layer is a matching
        nodes = [q for e in layer for q in e]
        assert len(nodes) == len(set(nodes))


def test_tfim_limits():
    g = chain(4)
    # h = 0: ground states are ferromagnetic, <Z_i Z_j> = 1
    psi = hamiltonians.ground_state(hamiltonians.tfim(g, 1.0, 0.0) + hamiltonians.xxz(g, 0, 0, hz=1e-3))
    r2 = states.rdm2(psi, 0, 1, 4)
    assert np.isclose(paulis.correlators_from_rho2(r2)[3, 3], 1.0, atol=1e-6)
    # J = 0: paramagnet along +x
    psi = hamiltonians.ground_state(hamiltonians.tfim(g, 0.0, 1.0))
    assert np.isclose(paulis.bloch_from_rho1(states.rdm1(psi, 2, 4))[0], 1.0, atol=1e-6)


def test_xxz_heisenberg_singlet():
    g = chain(2)
    psi = hamiltonians.ground_state(hamiltonians.xxz(g, 1.0, 1.0))
    T = paulis.correlators_from_rho2(states.rdm2(psi, 0, 1, 2))
    assert np.allclose(np.diag(T)[1:], -1.0, atol=1e-8)


@pytest.mark.parametrize("name", sorted(ensembles.ENSEMBLES))
def test_ensembles_normalised(name):
    rng = np.random.default_rng(3)
    g = complete(4) if name == "oat" else chain(4)
    psi = ensembles.get_sampler(name)(g, rng)
    assert psi.shape == (16,)
    assert np.isclose(np.linalg.norm(psi), 1.0)


def test_oat_cat_state():
    psi = ensembles.oat(complete(4), None, t=np.pi / 2)
    # GHZ along x: <X X X X> = 1 up to sign, single-qubit Bloch vectors vanish
    r1 = states.rdm1(psi, 0, 4)
    assert np.allclose(paulis.bloch_from_rho1(r1), 0, atol=1e-10)


def test_cached_quench_is_exact():
    """Grid-cached quench equals direct exact evolution at arbitrary times."""
    import scipy.sparse.linalg as spla

    g = chain(8)
    H = hamiltonians.tfim(g, 1.0, 1.05) + hamiltonians.xxz(g, 0.0, 0.0, hz=0.5)
    for t in (0.0, 0.3, 1.0, 3.7):
        a = ensembles.ising_quench(g, None, t=t)
        b = spla.expm_multiply(-1j * t * H, states.zero_state(8))
        assert np.isclose(abs(np.vdot(a, b)) ** 2, 1.0, atol=1e-12)


def test_mfim_ground_state_is_lowest_eigenvector():
    from gnn_qst.quantum import hamiltonians as ham
    from gnn_qst.quantum.ensembles import mfim_ground

    g = chain(6)
    rng = np.random.default_rng(1)
    state = np.random.default_rng(1)
    psi = mfim_ground(g, rng)
    # redraw the same fields to rebuild H
    hx, hz = state.uniform(0.2, 2.0), state.uniform(0.05, 0.5) * state.choice([-1.0, 1.0])
    H = (ham.tfim(g, 1.0, hx) + ham.xxz(g, 0.0, 0.0, hz=hz)).toarray()
    e0 = np.linalg.eigvalsh(H)[0]
    assert np.isclose(np.vdot(psi, H @ psi).real, e0, atol=1e-8)
