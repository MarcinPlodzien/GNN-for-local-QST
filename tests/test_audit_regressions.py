"""Regression tests for the findings of AUDIT.md (2026-12-13).

Each test names the finding it guards against.
"""

import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gnn_qst.data.dataset import MeasurementConfig, check_disjoint, generate_dataset
from gnn_qst.data.features import params_to_rho_np
from gnn_qst.evaluation.metrics import fidelity, hs2
from gnn_qst.measurement.noise import NOISE_PRESETS, NoiseModel
from gnn_qst.model.gnn import GNNConfig, QubitGNN, count_parameters
from gnn_qst.model.physical import params_to_rho
from gnn_qst.quantum import ensembles, states
from gnn_qst.quantum.graphs import chain, make_graph
from gnn_qst.training import TrainConfig, load_model, predict, save_model, train
from gnn_qst.training.trainer import evaluate_loss

MEAS = MeasurementConfig(n_settings=20, shots=10)


def ds_(L=4, n=16, seed=0, noise="realistic", meas=MEAS):
    return generate_dataset(
        chain(L), ensembles.get_sampler("circuit"), n, meas, NOISE_PRESETS[noise], seed=seed
    )


def perturb(model, scale=0.1, seed=0):
    leaves, tree = jax.tree_util.tree_flatten(eqx.filter(model, eqx.is_array))
    keys = jax.random.split(jax.random.PRNGKey(seed), len(leaves))
    leaves = [leaf + scale * jax.random.normal(k, leaf.shape) for leaf, k in zip(leaves, keys)]
    return eqx.combine(jax.tree_util.tree_unflatten(tree, leaves), model)


# ---------------------------------------------------------------- finding 1
@pytest.mark.parametrize("L", [4, 6, 8, 12, 16])
def test_chain_schedule_is_odd_even_at_every_length(L):
    layers = chain(L).edge_coloring()
    assert len(layers) == 2
    assert layers[0] == [(i, i + 1) for i in range(0, L - 1, 2)]
    assert layers[1] == [(i, i + 1) for i in range(1, L - 1, 2)]


# ---------------------------------------------------------------- finding 2
def test_local_control_has_same_capacity_and_no_cross_pair_flow():
    g = QubitGNN(GNNConfig(hidden=16, n_layers=3, context="graph"))
    loc = perturb(QubitGNN(GNNConfig(hidden=16, n_layers=3, context="local")))
    assert count_parameters(g) == count_parameters(loc)
    d = ds_(L=6, n=1)
    gr = d.graph
    nx_, ex = d.node_x[0].copy(), d.edge_x[0].copy()
    _, e1, _ = loc.cholesky_outputs(nx_, ex, gr.senders, gr.receivers)
    # change the data of pair (3,4) (forward + backward edge): pair (0,1) must not change
    k = list(gr.edges).index((3, 4))
    ex2 = ex.copy()
    ex2[[k, k + gr.n_pairs], :9] += 0.5
    _, e2, _ = loc.cholesky_outputs(nx_, ex2, gr.senders, gr.receivers)
    assert np.allclose(np.asarray(e1)[0], np.asarray(e2)[0], atol=1e-6)
    # the graph model does propagate it
    gp = perturb(g)
    _, f1, _ = gp.cholesky_outputs(nx_, ex, gr.senders, gr.receivers)
    _, f2, _ = gp.cholesky_outputs(nx_, ex2, gr.senders, gr.receivers)
    assert not np.allclose(np.asarray(f1)[0], np.asarray(f2)[0], atol=1e-6)


# ---------------------------------------------------------------- finding 3
def test_covering_records_realised_shots():
    d = ds_(L=4, n=6, meas=MeasurementConfig(n_settings=9, shots=3, scheme="covering"))
    assert (d.shots_used >= 27).all()
    assert d.meta["shots_used_mean"] == pytest.approx(d.shots_used.mean())


# ---------------------------------------------------------------- finding 4
def test_default_seeds_differ_and_overlap_is_rejected():
    a = generate_dataset(chain(4), ensembles.get_sampler("circuit"), 4, MEAS, NoiseModel())
    b = generate_dataset(chain(4), ensembles.get_sampler("circuit"), 4, MEAS, NoiseModel())
    assert a.meta["seed"] != b.meta["seed"] and check_disjoint(a, b) == 0
    tr = ds_(n=8, seed=5)
    va = tr.subset([0, 1])
    with pytest.raises(ValueError, match="also occur"):
        train(QubitGNN(GNNConfig(hidden=8, n_layers=1)), [tr], [va], TrainConfig(epochs=1), verbose=False)


# ---------------------------------------------------------------- finding 6
def test_fidelity_double_precision_on_pure_states():
    rng = np.random.default_rng(0)
    psi = np.stack([states.haar_unitary(4, rng)[:, 0] for _ in range(200)])
    phi = np.stack([states.haar_unitary(4, rng)[:, 0] for _ in range(200)])
    r = np.einsum("ni,nj->nij", psi, psi.conj()).astype(np.complex64)
    t = np.einsum("ni,nj->nij", phi, phi.conj()).astype(np.complex64)
    exact = np.abs(np.einsum("ni,ni->n", psi.conj(), phi)) ** 2
    assert np.max(np.abs(fidelity(r, t) - exact)) < 1e-5


# ---------------------------------------------------------------- finding 7
def test_mixture_metadata_serialised():
    s = ensembles.mixture({"circuit": 0.7, "product": 0.3})
    d = generate_dataset(chain(4), s, 2, MEAS, NoiseModel(), seed=1)
    assert d.meta["sampler"]["mixture"] == {"circuit": 0.7, "product": 0.3}


# ------------------------------------------------------ runtime findings 1-2
def test_empty_split_and_empty_validation_rejected():
    d = ds_(n=4)
    with pytest.raises(ValueError):
        d.split(0.9)
    with pytest.raises(ValueError):
        train(QubitGNN(GNNConfig(hidden=8, n_layers=1)), [d], [], TrainConfig(epochs=1), verbose=False)


def test_edgeless_graph_rejected():
    from gnn_qst.quantum.graphs import QubitGraph

    with pytest.raises(ValueError):
        generate_dataset(QubitGraph(1, ()), ensembles.get_sampler("product"), 2, MEAS, NoiseModel(), seed=0)
    with pytest.raises(ValueError):
        make_graph("chain", 1)


# ---------------------------------------------------------- runtime finding 3
@pytest.mark.parametrize("d", [2, 4])
def test_cholesky_map_finite_for_extreme_inputs(d):
    for v in (np.zeros(d * d), np.full(d * d, 1e-7), np.r_[1e20, np.zeros(d * d - 1)]):
        r = np.asarray(params_to_rho(jnp.asarray(v, jnp.float32), d))
        assert np.isfinite(r).all() and np.isclose(np.trace(r).real, 1, atol=1e-5)
        assert np.isclose(np.trace(params_to_rho_np(v, d)).real, 1)
    g = jax.grad(lambda p: jnp.real(params_to_rho(p, d)[0, 0]))(jnp.zeros(d * d))
    assert np.isfinite(np.asarray(g)).all()


def test_trained_like_outputs_physical():
    d = ds_(n=8)
    p1, p2 = predict(perturb(QubitGNN(GNNConfig(hidden=16, n_layers=2)), scale=0.5), d)
    for r in (p1, p2):
        assert (np.linalg.eigvalsh(r) > -1e-5).all()
        assert np.allclose(np.trace(r, axis1=-2, axis2=-1), 1, atol=1e-5)


# ------------------------------------------------------ runtime findings 4-5
def test_invalid_inputs_rejected():
    with pytest.raises(ValueError):
        make_graph("ladder", 5)
    with pytest.raises(ValueError):
        NoiseModel(local_depolarizing=-0.2)
    with pytest.raises(ValueError):
        NoiseModel(readout_p01=(0.1, 0.0))
    with pytest.raises(ValueError):
        MeasurementConfig(n_settings=10, shots=0)


# ---------------------------------------------------------- runtime finding 6
def test_failed_checkpoint_save_keeps_previous(tmp_path, monkeypatch):
    m = QubitGNN(GNNConfig(hidden=8, n_layers=1))
    save_model(tmp_path / "ck", m, {"v": 1})

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(json, "dump", boom)
    with pytest.raises(RuntimeError):
        save_model(tmp_path / "ck", m, {"v": 2})
    monkeypatch.undo()
    _, extra = load_model(tmp_path / "ck")
    assert extra == {"v": 1}


# ---------------------------------------------------------- runtime finding 7
def test_predict_does_not_need_targets():
    d = ds_(n=4)
    d.rho1_target = None
    d.rho2_target = None
    p1, p2 = predict(QubitGNN(GNNConfig(hidden=8, n_layers=1)), d)
    assert p2.shape == (4, 3, 4, 4)


# ---------------------------------------------------------- lower findings
def test_subset_scalar_keeps_axis_and_counts():
    d = ds_(n=5)
    s = d.subset(0)
    assert len(s) == 1 and s.node_x.ndim == 3 and s.meta["n_samples"] == 1


def test_training_lowers_loss_and_changes_parameters():
    tr, va = ds_(n=64, seed=1), ds_(n=32, seed=2)
    m0 = QubitGNN(GNNConfig(hidden=16, n_layers=1))
    cfg = TrainConfig(epochs=8, batch_size=16, learning_rate=3e-3)
    before = evaluate_loss(m0, va, cfg)
    m1, _ = train(m0, [tr], [va], cfg, verbose=False)
    assert evaluate_loss(m1, va, cfg) < before
    l0 = jax.tree_util.tree_leaves(eqx.filter(m0, eqx.is_array))
    l1 = jax.tree_util.tree_leaves(eqx.filter(m1, eqx.is_array))
    assert any(not np.allclose(a, b) for a, b in zip(l0, l1))


# ---------------------------------------------------------- new baseline
def test_readout_mitigation_improves_readout_only_noise():
    meas = MeasurementConfig(n_settings=100, shots=50, calibration_shots=2000)
    d = generate_dataset(
        chain(4),
        ensembles.get_sampler("circuit"),
        10,
        meas,
        NoiseModel(readout_p01=(0.05, 0.1), readout_p10=(0.05, 0.1)),
        seed=3,
    )
    assert hs2(d.rho2_rem, d.rho2_target).mean() < hs2(d.rho2_raw, d.rho2_target).mean()


def test_mutual_information_uses_both_marginals_of_each_pair():
    from experiments.final import mutual_information

    rho_a = np.diag([0.85, 0.15])
    rho_b = np.diag([0.35, 0.65])
    bell = np.array([1.0, 0.0, 0.0, 1.0]) / np.sqrt(2.0)
    pairs = np.stack([np.kron(rho_a, rho_b), np.outer(bell, bell)])[None, ...]
    np.testing.assert_allclose(mutual_information(pairs), [[0.0, 2.0]], atol=1e-9)
