"""Tests of sampling, noise and estimators."""

import numpy as np

from gnn_qst.measurement.estimators import estimate_local, project_to_physical, projected_li_rdms
from gnn_qst.measurement.noise import NoiseModel
from gnn_qst.measurement.sampling import BASIS_CHANGE, covering_settings, random_settings, sample_bitstrings
from gnn_qst.quantum import ensembles, paulis, states
from gnn_qst.quantum.graphs import chain


def test_basis_change():
    for b, P in enumerate([paulis.X, paulis.Y, paulis.Z]):
        U = BASIS_CHANGE[b]
        assert np.allclose(U.conj().T @ paulis.Z @ U, P)


def test_estimates_converge_to_exact():
    rng = np.random.default_rng(0)
    g = chain(4)
    psi = ensembles.random_circuit(g, rng, depth=3)
    settings = covering_settings(4, g.pairs, rng, min_settings=60)
    bits = sample_bitstrings(psi, 4, settings, 4000, rng)
    est = estimate_local(bits, settings, g.pairs)
    r1, r2 = states.local_rdms(psi, 4, g.pairs)
    assert np.allclose(est.node_mean, paulis.bloch_from_rho1(r1), atol=0.05)
    assert np.allclose(est.pair_mean, paulis.correlators_from_rho2(r2)[:, 1:, 1:], atol=0.06)


def test_projection_is_physical_and_idempotent():
    rng = np.random.default_rng(1)
    H = rng.normal(size=(5, 4, 4)) + 1j * rng.normal(size=(5, 4, 4))
    H = H + np.conj(np.swapaxes(H, 1, 2))
    H = H / np.trace(H, axis1=1, axis2=2)[:, None, None].real
    P = project_to_physical(H)
    w = np.linalg.eigvalsh(P)
    assert (w > -1e-12).all()
    assert np.allclose(np.trace(P, axis1=1, axis2=2), 1)
    assert np.allclose(project_to_physical(P), P, atol=1e-10)


def test_state_noise_targets_match_sampling():
    """Local depolarising at bit level reproduces the analytic noisy RDMs."""
    rng = np.random.default_rng(2)
    g = chain(3)
    psi = ensembles.random_circuit(g, rng, depth=2)
    noise = NoiseModel(local_depolarizing=0.2, global_depolarizing=0.1)
    dev = noise.sample_device(g, rng)
    settings = covering_settings(3, g.pairs, rng, min_settings=30)
    bits = sample_bitstrings(psi, 3, settings, 8000, rng, dev)
    est = estimate_local(bits, settings, g.pairs)
    r1, r2 = states.local_rdms(psi, 3, g.pairs)
    t1, t2 = dev.noisy_state_rdms(r1, r2)
    assert np.allclose(est.node_mean, paulis.bloch_from_rho1(t1), atol=0.05)
    assert np.allclose(est.pair_mean, paulis.correlators_from_rho2(t2)[:, 1:, 1:], atol=0.06)


def test_readout_noise_biases_estimates():
    rng = np.random.default_rng(3)
    g = chain(2)
    psi = states.zero_state(2)  # <Z> = 1
    dev = NoiseModel(readout_p01=0.1).sample_device(g, rng)
    settings = np.full((50, 2), 2)
    est = estimate_local(sample_bitstrings(psi, 2, settings, 2000, rng, dev), settings, g.pairs)
    assert np.allclose(est.node_mean[:, 2], 0.8, atol=0.02)


def test_projected_li_shapes():
    rng = np.random.default_rng(4)
    g = chain(5)
    psi = ensembles.random_product(g, rng)
    settings = random_settings(5, 30, rng)
    est = estimate_local(sample_bitstrings(psi, 5, settings, 5, rng), settings, g.pairs)
    r1, r2 = projected_li_rdms(est, g.pairs)
    assert r1.shape == (5, 2, 2) and r2.shape == (4, 4, 4)
