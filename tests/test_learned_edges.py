"""Tests of the learned-edge contexts (attention, sparse) and of datasets with a separate device graph."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gnn_qst.data.dataset import GraphDataset, MeasurementConfig, generate_dataset
from gnn_qst.evaluation.metrics import hs2
from gnn_qst.measurement.noise import NOISE_PRESETS
from gnn_qst.model.gnn import GNNConfig, QubitGNN, count_parameters
from gnn_qst.model.layers import MODES, top_m_mask
from gnn_qst.quantum import ensembles
from gnn_qst.quantum.graphs import chain, complete
from gnn_qst.training import TrainConfig, predict, train


def all_pairs_dataset(L=5, n=12, seed=0):
    return generate_dataset(
        complete(L),
        ensembles.get_sampler("circuit"),
        n,
        MeasurementConfig(n_settings=20, shots=10, calibration_shots=200),
        NOISE_PRESETS["correlated"],
        seed=seed,
        device_graph=chain(L),
    )


def _weights(model, ds, k=0):
    g = ds.graph
    return np.asarray(
        model.message_weights(
            jnp.asarray(ds.node_x[k]),
            jnp.asarray(ds.edge_x[k]),
            jnp.asarray(g.senders),
            jnp.asarray(g.receivers),
            jnp.asarray(ds.message_mask),
        )
    )


def test_device_graph_dataset_mask_and_storage(tmp_path):
    ds = all_pairs_dataset()
    assert ds.rho2_target.shape[1] == 10
    mask = ds.message_mask
    fwd = mask[:10]
    expected = [float(j == i + 1) for i, j in ds.graph.pairs.tolist()]
    assert np.array_equal(fwd, expected) and np.array_equal(mask[10:], fwd)
    ds.save(tmp_path / "d.npz")
    back = GraphDataset.load(tmp_path / "d.npz")
    assert back.device_graph.edges == chain(5).edges
    assert np.array_equal(back.message_mask, mask)
    assert ds.subset([0, 1]).device_graph is ds.device_graph
    assert ds.meta["device_graph"] == "chain"


def test_device_graph_must_match_size():
    with pytest.raises(ValueError):
        generate_dataset(
            complete(4),
            ensembles.get_sampler("circuit"),
            2,
            MeasurementConfig(20, 10),
            NOISE_PRESETS["realistic"],
            seed=0,
            device_graph=chain(5),
        )


@pytest.mark.parametrize("context", MODES)
def test_untrained_model_returns_baseline_in_every_context(context):
    ds = all_pairs_dataset(n=4)
    model = QubitGNN(GNNConfig(hidden=16, n_layers=2, context=context))
    p1, p2 = predict(model, ds)
    assert hs2(p2, ds.rho2_raw).max() < 1e-3


def test_all_contexts_have_equal_parameter_counts():
    counts = {count_parameters(QubitGNN(GNNConfig(hidden=16, n_layers=2, context=c))) for c in MODES}
    assert len(counts) == 1


def test_message_weights_per_context():
    ds = all_pairs_dataset(L=6, n=2)
    rec = ds.graph.receivers
    for context in MODES:
        cfg = GNNConfig(hidden=16, n_layers=2, context=context, top_m=2, seed=3)
        w = _weights(QubitGNN(cfg), ds)  # (layers, E, heads)
        assert w.shape == (2, len(rec), 4)
        sums = np.stack(
            [np.bincount(rec, weights=w[layer, :, h], minlength=6) for layer in range(2) for h in range(4)]
        )
        if context == "local":
            assert np.all(w == 0)
            continue
        assert np.allclose(sums, 1.0, atol=1e-5)
        if context == "graph":
            assert np.allclose(w, 1.0 / 5)  # mean over the 5 other qubits
        if context == "device":
            assert np.all(w[:, ds.message_mask == 0] == 0)
        if context == "sparse":
            kept = (w[0, :, 0] > 0).astype(int)
            assert np.all(np.bincount(rec, weights=kept, minlength=6) == 2)


def test_top_m_mask_breaks_ties_and_respects_segments():
    seg = jnp.array([0, 0, 0, 1, 1])
    s = jnp.array([1.0, 1.0, 0.5, -2.0, 3.0])
    assert np.array_equal(np.asarray(top_m_mask(s, seg, 1)), [1, 0, 0, 0, 1])
    assert np.array_equal(np.asarray(top_m_mask(s, seg, 5)), [1, 1, 1, 1, 1])


@pytest.mark.parametrize("context", ["attention", "sparse"])
def test_learned_contexts_are_permutation_equivariant(context):
    L = 5
    ds = all_pairs_dataset(L=L, n=1)
    g = ds.graph
    model = QubitGNN(GNNConfig(hidden=16, n_layers=2, context=context, seed=1))
    # perturb the zero-initialised decoders so that the output depends on the messages
    model = jax.tree_util.tree_map(lambda x: x + 0.05 if isinstance(x, jax.Array) else x, model)
    perm = np.random.default_rng(0).permutation(L)
    pairs = g.pairs.tolist()
    index = {(i, j): k for k, (i, j) in enumerate(pairs)}
    index.update({(j, i): k + len(pairs) for k, (i, j) in enumerate(pairs)})
    # new qubit q holds old qubit perm[q]; the new pair (i, j) is the old directed edge perm[i] -> perm[j]
    new_edges = pairs
    src = [index[(perm[i], perm[j])] for i, j in new_edges] + [
        index[(perm[j], perm[i])] for i, j in new_edges
    ]
    node_x, edge_x = ds.node_x[0], ds.edge_x[0]
    s, r = jnp.asarray(g.senders), jnp.asarray(g.receivers)
    r1, r2, _ = model(jnp.asarray(node_x), jnp.asarray(edge_x), s, r)
    q1, q2, _ = model(jnp.asarray(node_x[perm]), jnp.asarray(edge_x[src]), s, r)
    assert np.allclose(np.asarray(q1), np.asarray(r1)[perm], atol=1e-5)
    for k, (i, j) in enumerate(new_edges):
        a, b = perm[i], perm[j]
        k0 = index[(min(a, b), max(a, b))]
        expect = np.asarray(r2)[k0]
        if a > b:  # pair stored in the opposite qubit order: swap the two tensor factors
            expect = expect.reshape(2, 2, 2, 2).transpose(1, 0, 3, 2).reshape(4, 4)
        assert np.allclose(np.asarray(q2)[k], expect, atol=1e-5)


@pytest.mark.parametrize("context", ["attention", "sparse", "device"])
def test_learned_contexts_train(context):
    ds = all_pairs_dataset(n=24)
    tr, va = ds.split(0.75)
    model = QubitGNN(GNNConfig(hidden=16, n_layers=1, context=context))
    _, hist = train(model, [tr], [va], TrainConfig(epochs=3, batch_size=6, learning_rate=3e-3), verbose=False)
    assert hist.train_loss[-1] < hist.train_loss[0]


def test_states_are_prepared_on_the_device_graph():
    seen = []

    def sampler(graph, rng):
        seen.append(graph.name)
        return ensembles.random_product(graph, rng)

    generate_dataset(
        complete(4),
        sampler,
        2,
        MeasurementConfig(20, 10),
        NOISE_PRESETS["realistic"],
        seed=0,
        device_graph=chain(4),
    )
    assert seen == ["chain", "chain"]


def test_chain_circuits_leave_distant_pairs_uncorrelated():
    # one brickwork layer (both bond colours) on a chain has a light cone of 3 sites: pairs further apart factorise
    from gnn_qst.quantum.states import local_rdms

    L = 6
    rng = np.random.default_rng(0)
    psi = ensembles.random_circuit(chain(L), rng, depth=(1, 1))
    pairs = complete(L).pairs
    r1, r2 = local_rdms(psi, L, pairs)
    for k, (i, j) in enumerate(pairs.tolist()):
        if j - i > 3:
            assert np.allclose(r2[k], np.kron(r1[i], r1[j]), atol=1e-10)
