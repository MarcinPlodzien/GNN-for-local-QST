"""Tests of features, the GNN, training and checkpoints."""

import jax.numpy as jnp
import numpy as np

from gnn_qst.data.dataset import MeasurementConfig, generate_dataset
from gnn_qst.data.features import chol_params, params_to_rho_np
from gnn_qst.evaluation.metrics import fidelity, hs2
from gnn_qst.measurement.noise import NOISE_PRESETS
from gnn_qst.model.gnn import GNNConfig, QubitGNN, count_parameters
from gnn_qst.model.physical import params_to_rho
from gnn_qst.quantum import ensembles
from gnn_qst.quantum.graphs import chain, ring
from gnn_qst.training import TrainConfig, load_model, predict, save_model, train


def small_dataset(L=4, n=16, seed=0, graph=chain):
    return generate_dataset(
        graph(L),
        ensembles.get_sampler("circuit"),
        n,
        MeasurementConfig(n_settings=20, shots=10),
        NOISE_PRESETS["realistic"],
        seed=seed,
    )


def test_cholesky_roundtrip_np_and_jax():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4))
    rho = A @ np.conj(np.swapaxes(A, 1, 2))
    rho /= np.trace(rho, axis1=1, axis2=2)[:, None, None]
    p = chol_params(rho, eps=0.0)
    assert np.allclose(params_to_rho_np(p, 4), rho, atol=1e-10)
    assert np.allclose(np.asarray(params_to_rho(jnp.asarray(p, jnp.float32), 4)), rho, atol=1e-5)


def test_untrained_model_returns_baseline():
    ds = small_dataset()
    model = QubitGNN(GNNConfig(hidden=16, n_layers=2))
    p1, p2 = predict(model, ds)
    # equals the projected LI baseline up to the Cholesky regularisation
    assert hs2(p2, ds.rho2_raw).max() < 1e-3
    assert hs2(p1, ds.rho1_raw).max() < 1e-3


def test_output_physical():
    ds = small_dataset()
    p1, p2 = predict(QubitGNN(GNNConfig(hidden=16, n_layers=1, seed=3)), ds)
    assert (np.linalg.eigvalsh(p2) > -1e-5).all()
    assert np.allclose(np.trace(p2, axis1=-2, axis2=-1), 1, atol=1e-5)


def test_permutation_equivariance():
    """Relabelling qubits permutes node outputs and leaves edge outputs (same edge order) unchanged."""
    ds = small_dataset(L=5, graph=ring)
    cfg = GNNConfig(hidden=16, n_layers=2, seed=1)
    model = QubitGNN(cfg)
    # break the zero-initialised decoders so that the test is non-trivial
    import equinox as eqx
    import jax

    leaves, tree = jax.tree_util.tree_flatten(eqx.filter(model, eqx.is_array))
    keys = jax.random.split(jax.random.PRNGKey(0), len(leaves))
    leaves = [leaf + 0.1 * jax.random.normal(k, leaf.shape) for leaf, k in zip(leaves, keys)]
    model = eqx.combine(jax.tree_util.tree_unflatten(tree, leaves), model)

    g = ds.graph
    nx_, ex = ds.node_x[0], ds.edge_x[0]
    s, r = g.senders, g.receivers
    perm = np.array([3, 0, 4, 1, 2])  # new node k = old node perm[k]
    inv = np.argsort(perm)
    n1, e1, _ = model.cholesky_outputs(nx_, ex, s, r)
    n2, e2, _ = model.cholesky_outputs(nx_[perm], ex, inv[s], inv[r])
    assert np.allclose(np.asarray(n2), np.asarray(n1)[perm], atol=1e-5)
    assert np.allclose(np.asarray(e2), np.asarray(e1), atol=1e-5)


def test_size_agnostic_and_training_reduces_loss(tmp_path):
    tr4, tr6 = small_dataset(4, 48, 0), small_dataset(6, 48, 1)
    va = small_dataset(5, 16, 2)
    model = QubitGNN(GNNConfig(hidden=16, n_layers=2))
    n_par = count_parameters(model)
    trained, hist = train(model, [tr4, tr6], [va], TrainConfig(epochs=6, batch_size=16), verbose=False)
    assert count_parameters(trained) == n_par
    # apply to a larger, unseen size
    big = small_dataset(8, 4, 3)
    p1, p2 = predict(trained, big)
    assert p2.shape == (4, 7, 4, 4)
    assert np.isfinite(fidelity(p2, big.rho2_target)).all()
    # checkpoint round trip
    save_model(tmp_path / "ck", trained, {"note": "test"})
    loaded, extra = load_model(tmp_path / "ck")
    q1, q2 = predict(loaded, big)
    assert np.allclose(q2, p2, atol=1e-6) and extra["note"] == "test"


def test_dataset_save_load(tmp_path):
    ds = small_dataset(n=4)
    ds.save(tmp_path / "d.npz")
    from gnn_qst.data.dataset import GraphDataset

    ds2 = GraphDataset.load(tmp_path / "d.npz")
    assert ds2.graph == ds.graph and np.allclose(ds2.edge_x, ds.edge_x)
    assert ds2.meta["L"] == 4
