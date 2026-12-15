"""Tests of three-qubit RDMs: exact references, estimators, noise, features, network and training."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gnn_qst.data.dataset import GraphDataset, MeasurementConfig, generate_dataset
from gnn_qst.data.features import oriented_triple_nodes
from gnn_qst.evaluation.metrics import hs2
from gnn_qst.measurement.estimators import (
    TripleEstimates,
    _assignment_inverse,
    estimate_local,
    estimate_triples,
    linear_inversion_rdm3,
    readout_mitigated_triples,
)
from gnn_qst.measurement.noise import NOISE_PRESETS, noisy_state_rdm3
from gnn_qst.measurement.sampling import random_settings, sample_bitstrings
from gnn_qst.model.gnn import GNNConfig, QubitGNN, count_parameters
from gnn_qst.quantum import ensembles, paulis, states
from gnn_qst.quantum.graphs import all_triples, chain, complete, ring
from gnn_qst.training import TrainConfig, predict_all, train


def _random_state(L, seed):
    rng = np.random.default_rng(seed)
    psi = rng.normal(size=2**L) + 1j * rng.normal(size=2**L)
    return psi / np.linalg.norm(psi)


def _explicit_rdm(psi, L, keep):
    rho = np.outer(psi, psi.conj()).reshape((2,) * (2 * L))
    rest = [q for q in range(L) if q not in keep]
    perm = list(keep) + rest
    t = np.transpose(rho, perm + [L + q for q in perm])
    d, r = 2 ** len(keep), 2 ** len(rest)
    return np.einsum("iaja->ij", t.reshape(d, r, d, r))


def test_rdm3_and_pauli_tools_match_explicit_partial_trace():
    L = 5
    psi = _random_state(L, 0)
    ref = _explicit_rdm(psi, L, [3, 1, 4])
    assert np.allclose(states.rdm3(psi, 3, 1, 4, L), ref, atol=1e-12)
    T = paulis.correlators_from_rho3(ref)
    assert np.allclose(paulis.rho3_from_correlators(T), ref, atol=1e-12)
    P = np.kron(np.kron(paulis.X, paulis.Y), paulis.Z)
    assert np.isclose(T[1, 2, 3], np.real(np.trace(ref @ P)))
    q = (3, 1, 4)
    for p in paulis.PERMS3:
        assert np.allclose(
            paulis.permute_qubits3(ref, p), states.rdm3(psi, q[p[0]], q[p[1]], q[p[2]], L), atol=1e-12
        )
    assert np.allclose(paulis.partial_trace_3q(ref, (0, 2)), states.rdm2(psi, 3, 4, L), atol=1e-12)


def test_triple_sets():
    assert chain(5).triples.tolist() == [[0, 1, 2], [1, 2, 3], [2, 3, 4]]
    assert len(all_triples(6)) == 20 and all(a < b < c for a, b, c in all_triples(6))
    assert [0, 1, 4] in ring(5).triples[:, [1, 0, 2]].tolist() or [1, 0, 4] in ring(5).triples.tolist()


def test_triple_estimator_converges_and_is_consistent_with_pairs():
    L = 4
    g = chain(L)
    tri = all_triples(L)
    psi = _random_state(L, 1)
    rng = np.random.default_rng(1)
    settings = random_settings(L, 400, rng)
    bits = sample_bitstrings(psi, L, settings, 400, rng, None)
    est = estimate_local(bits, settings, g.pairs)
    te = estimate_triples(bits, settings, tri, est.node_mean)
    exact = paulis.correlators_from_rho3(states.triple_rdms(psi, L, tri))
    assert np.abs(te.corr - exact).max() < 0.05
    k = tri.tolist().index([0, 1, 2])
    assert np.allclose(te.corr[k, 1:, 1:, 0], est.pair_mean[0])  # pair (0, 1)
    assert np.allclose(np.trace(linear_inversion_rdm3(te), axis1=1, axis2=2), 1.0)


def test_triple_readout_inversion_is_exact_in_expectation():
    rng = np.random.default_rng(2)
    L, tri = 4, all_triples(4)
    exact = paulis.correlators_from_rho3(states.triple_rdms(_random_state(L, 2), L, tri))
    p01, p10 = rng.uniform(0, 0.05, L), rng.uniform(0, 0.1, L)
    A = np.linalg.inv(_assignment_inverse(p01, p10))
    a, b, c = tri.T
    measured = np.einsum("tad,tbe,tcf,tdef->tabc", A[a], A[b], A[c], exact)
    # independent flips: E[o_a o_b o_c] expands over subsets with alpha (absent) and beta (present) factors
    al, be = p10 - p01, 1 - p01 - p10
    t, (x, y, z) = 1, (1, 2, 3)
    i, j, k = tri[t]
    expl = sum(
        (be[i] if u else al[i])
        * (be[j] if v else al[j])
        * (be[k] if w else al[k])
        * exact[t, x if u else 0, y if v else 0, z if w else 0]
        for u, v, w in itertools.product((0, 1), repeat=3)
    )
    assert np.isclose(measured[t, x, y, z], expl)
    back = readout_mitigated_triples(TripleEstimates(measured, np.ones((len(tri), 3, 3, 3))), p01, p10, tri)
    assert np.allclose(back.corr, exact, atol=1e-12)


def test_triple_readout_correction_respects_partial_coverage():
    """The XYZ setting covers each of its subproducts, even for zero sample means."""
    triples = np.array([[0, 1, 2]])
    counts = np.zeros((1, 3, 3, 3))
    counts[0, 0, 1, 2] = 8
    # A uniform histogram over eight bit strings has zero nonidentity means.
    measured = np.zeros((1, 4, 4, 4))
    measured[0, 0, 0, 0] = 1
    p01, p10 = np.full(3, 0.05), np.full(3, 0.15)
    result = readout_mitigated_triples(TripleEstimates(measured, counts), p01, p10, triples)
    expected = np.zeros_like(measured)
    for axes in itertools.product((0, 1), (0, 2), (0, 3)):
        expected[(0, *axes)] = (-0.1 / 0.8) ** np.count_nonzero(axes)
    np.testing.assert_allclose(result.corr, expected, atol=1e-14)


def test_noisy_triple_target_matches_explicit_channel():
    L, pl, pg = 4, 0.07, 0.03
    psi = _random_state(L, 3)
    rho = np.outer(psi, psi.conj())
    for q in range(L):
        t = rho.reshape((2,) * (2 * L))
        red = np.trace(t, axis1=q, axis2=L + q)
        full = np.moveaxis(np.einsum("...,ij->...ij", red, np.eye(2) / 2), [2 * L - 2, 2 * L - 1], [q, L + q])
        rho = ((1 - pl) * t + pl * full).reshape(2**L, 2**L)
    rho = (1 - pg) * rho + pg * np.eye(2**L) / 2**L
    t = rho.reshape((2,) * (2 * L))
    perm = [0, 2, 3, 1]
    ref = np.einsum("iaja->ij", np.transpose(t, perm + [L + q for q in perm]).reshape(8, 2, 8, 2))
    assert np.allclose(noisy_state_rdm3(pl, pg, states.rdm3(psi, 0, 2, 3, L)), ref, atol=1e-12)


def small_dataset(n=12, L=5, seed=0):
    return generate_dataset(
        complete(L),
        ensembles.get_sampler("generic"),
        n,
        MeasurementConfig(30, 10),
        NOISE_PRESETS["paper"],
        seed=seed,
        device_graph=chain(L),
        triples="all",
    )


def test_dataset_with_triples_is_physical_and_consistent(tmp_path):
    ds = small_dataset()
    assert ds.triple_x.shape == (12, 6 * 10, 118) and ds.rho3_target.shape == (12, 10, 8, 8)
    assert np.allclose(np.trace(ds.rho3_target, axis1=2, axis2=3), 1.0, atol=1e-5)
    assert np.linalg.eigvalsh(ds.rho3_raw.astype(complex)).min() > -1e-6
    k = ds.triples.tolist().index([0, 1, 2])
    pair = ds.graph.pairs.tolist().index([0, 1])
    assert np.allclose(
        paulis.partial_trace_3q(ds.rho3_target[:, k], (0, 1)), ds.rho2_target[:, pair], atol=1e-6
    )
    ds.save(tmp_path / "d.npz")
    back = GraphDataset.load(tmp_path / "d.npz")
    assert np.array_equal(back.triples, ds.triples) and np.array_equal(back.triple_x, ds.triple_x)


def test_triple_features_orientations():
    ds = small_dataset(n=1)
    T = len(ds.triples)
    x = ds.triple_x[0]
    for k, p in enumerate(paulis.PERMS3):
        block = x[k * T : (k + 1) * T]
        three = x[:T, :27].reshape(T, 3, 3, 3)
        assert np.allclose(
            block[:, :27].reshape(T, 3, 3, 3), np.transpose(three, (0,) + tuple(1 + q for q in p))
        )
    nodes = oriented_triple_nodes(ds.triples)
    assert nodes.shape == (6 * T, 3) and np.array_equal(nodes[:T], ds.triples)


def test_triples_off_leaves_the_pair_network_unchanged():
    a = QubitGNN(GNNConfig(hidden=16, n_layers=2, triples=False))
    assert a.triple_enc is None and count_parameters(a) == count_parameters(
        QubitGNN(GNNConfig(hidden=16, n_layers=2))
    )
    assert (
        count_parameters(QubitGNN(GNNConfig(hidden=64, n_layers=3))) == 117472
    )  # 11 node and 34 edge inputs


@pytest.mark.parametrize("context", ["attention", "graph", "local"])
def test_untrained_triple_network_returns_raw_and_is_physical(context):
    ds = small_dataset(n=4)
    model = QubitGNN(GNNConfig(hidden=16, n_layers=2, context=context, triples=True))
    _, p2, p3 = predict_all(model, ds)
    assert hs2(p3, ds.rho3_raw).max() < 1e-5 and hs2(p2, ds.rho2_raw).max() < 1e-5
    assert np.linalg.eigvalsh(p3.astype(complex)).min() > 0
    assert np.allclose(np.trace(p3, axis1=2, axis2=3), 1.0, atol=1e-5)


def test_triple_network_is_permutation_equivariant():
    L = 5
    ds = small_dataset(n=1, L=L)
    model = QubitGNN(GNNConfig(hidden=16, n_layers=2, context="attention", triples=True, seed=2))
    model = jax.tree_util.tree_map(lambda v: v + 0.05 if isinstance(v, jax.Array) else v, model)
    g = ds.graph
    perm = np.array([3, 0, 4, 1, 2])  # new qubit q holds old qubit perm[q]
    pairs = g.pairs.tolist()
    pidx = {(i, j): k for k, (i, j) in enumerate(pairs)}
    pidx.update({(j, i): k + len(pairs) for k, (i, j) in enumerate(pairs)})
    esrc = [pidx[(perm[i], perm[j])] for i, j in pairs] + [pidx[(perm[j], perm[i])] for i, j in pairs]
    tri = ds.triples.tolist()
    # Match each relabelled triple to the same orientation in the original data.
    old_nodes = oriented_triple_nodes(ds.triples).tolist()
    old_row = {tuple(r): k for k, r in enumerate(old_nodes)}
    new_nodes = oriented_triple_nodes(ds.triples)
    tsrc = [old_row[tuple(perm[q] for q in r)] for r in new_nodes.tolist()]
    tn = jnp.asarray(new_nodes)
    s, r = jnp.asarray(g.senders), jnp.asarray(g.receivers)
    nx_, ex, tx = ds.node_x[0], ds.edge_x[0], ds.triple_x[0]
    r1, r2, r3 = model(jnp.asarray(nx_), jnp.asarray(ex), s, r, None, jnp.asarray(tx), tn)
    q1, q2, q3 = model(jnp.asarray(nx_[perm]), jnp.asarray(ex[esrc]), s, r, None, jnp.asarray(tx[tsrc]), tn)
    assert np.allclose(np.asarray(q1), np.asarray(r1)[perm], atol=1e-5)
    for k, (a, b, c) in enumerate(tri):
        old = (perm[a], perm[b], perm[c])
        order = tuple(int(i) for i in np.argsort(old))  # sorted old triple = old[order]
        k0 = tri.index(sorted(old))
        # RDM of old triple sorted, reordered to (old[0], old[1], old[2])
        expect = paulis.permute_qubits3(np.asarray(r3)[k0], tuple(int(i) for i in np.argsort(order)))
        assert np.allclose(np.asarray(q3)[k], expect, atol=1e-5)


def test_training_with_triples_lowers_the_loss():
    ds = small_dataset(n=24)
    tr, va = ds.split(0.75)
    model = QubitGNN(GNNConfig(hidden=16, n_layers=1, context="attention", triples=True))
    _, hist = train(model, [tr], [va], TrainConfig(epochs=3, batch_size=6, learning_rate=3e-3), verbose=False)
    assert hist.train_loss[-1] < hist.train_loss[0]
    pair_only = QubitGNN(GNNConfig(hidden=16, n_layers=1, triples=True))
    with pytest.raises(ValueError):
        no_tri = generate_dataset(
            complete(4),
            ensembles.get_sampler("generic"),
            4,
            MeasurementConfig(20, 10),
            NOISE_PRESETS["paper"],
            seed=0,
        )
        train(pair_only, [no_tri], [no_tri.subset([0])], TrainConfig(epochs=1), verbose=False)


def test_shrinkage_closed_form_matches_grid_search():
    from gnn_qst.evaluation.baselines import fit_shrinkage, shrink

    ds = small_dataset(n=10)
    for raw, tgt in ((ds.rho2_raw, ds.rho2_target), (ds.rho3_raw, ds.rho3_target)):
        lam = fit_shrinkage(raw, tgt)
        grid = np.linspace(-0.5, 1.0, 3001)
        errs = [hs2(shrink(raw, g), tgt).mean() for g in grid]
        assert abs(min(max(grid[int(np.argmin(errs))], 0.0), 1.0) - lam) < 1e-3
        assert hs2(shrink(raw, lam), tgt).mean() <= hs2(raw, tgt).mean() + 1e-12


def test_stored_measurement_record_reproduces_the_features(tmp_path):
    from gnn_qst.measurement.estimators import estimate_local

    ds = small_dataset(n=3)
    ds.save(tmp_path / "d.npz")
    back = GraphDataset.load(tmp_path / "d.npz")
    for k in range(3):
        settings, bits = back.measurement_record(k)
        assert settings.shape == (30, 5) and bits.shape == (30, 10, 5)
        est = estimate_local(bits, settings, back.graph.pairs)
        te = estimate_triples(bits, settings, back.triples, est.node_mean)
        assert np.allclose(est.node_mean, back.node_x[k][:, :3], atol=1e-6)
        assert np.allclose(est.pair_mean.reshape(-1, 9), back.edge_x[k][: back.graph.n_pairs, :9], atol=1e-6)
        assert np.allclose(
            te.corr[:, 1:, 1:, 1:].reshape(-1, 27), back.triple_x[k][: len(back.triples), :27], atol=1e-6
        )
    assert back.device_p01.shape == (3, 5) and np.all(back.device_p10 <= 0.1)


def test_concatenated_datasets_keep_a_readable_measurement_record():
    from gnn_qst.data.dataset import concatenate

    a = small_dataset(n=2, seed=1)
    b = small_dataset(n=2, seed=2)
    c = concatenate([a, b])
    settings, bits = c.measurement_record(3)
    assert np.array_equal(settings, b.measurement_record(1)[0]) and np.array_equal(
        bits, b.measurement_record(1)[1]
    )
    wider = generate_dataset(
        complete(5),
        ensembles.get_sampler("generic"),
        2,
        MeasurementConfig(40, 10),
        NOISE_PRESETS["paper"],
        seed=3,
        device_graph=chain(5),
        triples="all",
    )
    mixed = concatenate([a, wider])
    assert mixed.settings.shape[1] == 40
    with pytest.raises(ValueError):
        mixed.measurement_record(0)


def test_mixture_sampler_rejects_keyword_arguments():
    s = ensembles.mixture({"generic": 0.5, "tfim": 0.5})
    assert s(chain(4), np.random.default_rng(0)).shape == (16,)
    with pytest.raises(TypeError):
        s(chain(4), np.random.default_rng(0), depth=3)


def test_flat_mlp_reference_architecture():
    from gnn_qst.model.flat import FlatConfig, FlatMLP

    ds = generate_dataset(complete(4), ensembles.get_sampler("generic"), 16, MeasurementConfig(20, 10),
                          NOISE_PRESETS["paper"], seed=4, device_graph=chain(4))
    model = FlatMLP(FlatConfig(n_qubits=4, n_edges=12, hidden=32, depth=2))
    p1, p2, p3 = predict_all(model, ds)
    assert p3.shape == (16, 0, 8, 8) and hs2(p2, ds.rho2_raw).max() < 1e-5
    tr, va = ds.split(0.75)
    _, hist = train(model, [tr], [va], TrainConfig(epochs=3, batch_size=4, learning_rate=3e-3), verbose=False)
    assert hist.train_loss[-1] < hist.train_loss[0]
    with pytest.raises(ValueError):
        predict_all(model, small_dataset(n=2))
