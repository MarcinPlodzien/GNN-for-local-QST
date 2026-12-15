"""Matrix-product test states agree with the state-vector pipeline."""

import numpy as np
import pytest

pytest.importorskip("quimb", reason="MPS test states need the optional quimb dependency (pip install .[mps])")

from gnn_qst.data import MeasurementConfig, generate_dataset
from gnn_qst.measurement import NOISE_PRESETS
from gnn_qst.quantum import mps
from gnn_qst.quantum.graphs import all_triples, chain, complete
from gnn_qst.quantum.states import local_rdms, triple_rdms

L = 6
PAULI = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1.0, -1.0])]


@pytest.mark.parametrize("name", sorted(mps.MPS_ENSEMBLES))
def test_rdms_match_state_vector(name):
    st = mps.MPS_ENSEMBLES[name](chain(L), np.random.default_rng(0))
    psi = st.to_dense()
    assert np.isclose(np.linalg.norm(psi), 1.0)
    pairs, tri = complete(L).pairs, all_triples(L)
    r1, r2 = st.local_rdms(pairs)
    e1, e2 = local_rdms(psi, L, pairs)
    np.testing.assert_allclose(r1, e1, atol=1e-12)
    np.testing.assert_allclose(r2, e2, atol=1e-12)
    np.testing.assert_allclose(st.triple_rdms(tri), triple_rdms(psi, L, tri), atol=1e-12)


def test_triple_subset_returns_nan_elsewhere():
    st = mps.MPSState(mps.oat_mps(chain(L), np.random.default_rng(1)).tensors, triple_subset=[(0, 2, 4)])
    out = st.triple_rdms(all_triples(L))
    finite = ~np.isnan(out).any(axis=(1, 2))
    assert finite.sum() == 1 and tuple(all_triples(L)[finite][0]) == (0, 2, 4)


def test_sampling_is_unbiased():
    rng = np.random.default_rng(2)
    st = mps.generic_mps(chain(L), rng)
    r1, _ = st.local_rdms(complete(L).pairs)
    settings = rng.integers(0, 3, size=(3, L))
    shots = 40_000
    o = 1.0 - 2.0 * st.sample_bits(settings, shots, np.random.default_rng(3)).astype(float)
    z = []
    for m, s in enumerate(settings):
        for q in range(L):
            ex = np.trace(r1[q] @ PAULI[s[q]]).real
            z.append((o[m, :, q].mean() - ex) / np.sqrt(max(1 - ex**2, 1e-9) / shots))
    assert np.max(np.abs(z)) < 4.5


def test_pipeline_targets_identical_for_mps_and_vector():
    st = mps.ising_quench_mps(chain(L), np.random.default_rng(4))
    psi = st.to_dense()
    meas = MeasurementConfig(n_settings=5, shots=4)
    # one sample per seed: the device is drawn before the bits, so it is identical in both;
    # the two samplers consume the random stream differently, so later samples would differ
    kw = dict(seed=11, device_graph=chain(L), triples="all")
    a = generate_dataset(complete(L), lambda g, rng: st, 1, meas, NOISE_PRESETS["paper"], **kw)
    b = generate_dataset(complete(L), lambda g, rng: psi, 1, meas, NOISE_PRESETS["paper"], **kw)
    for k in (1, 2, 3):
        np.testing.assert_allclose(getattr(a, f"rho{k}_target"), getattr(b, f"rho{k}_target"), atol=1e-6)
    assert a.node_x.shape == b.node_x.shape and a.triple_x.shape == b.triple_x.shape
