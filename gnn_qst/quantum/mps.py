"""Matrix-product states for test devices beyond state-vector sizes.

A state-vector simulation limits the test devices to about twenty qubits. For
chains, the test states of the paper are prepared here as matrix-product states
(MPS) with quimb, and :class:`MPSState` provides what the data pipeline needs
from a state: all single-qubit and pair RDMs, the RDMs of listed triples, and
finite-shot outcome bits in product Pauli bases. ``gnn_qst.data.dataset``
accepts an :class:`MPSState` wherever it accepts a state vector, so features,
noise, targets and baselines are computed by exactly the same code.

Conventions follow the rest of the package: physical index 0 is ``|0>``
(outcome +1), the first qubit of a pair or triple is the first tensor factor,
and the dense state ordering has qubit 0 as the most significant bit.

The MPS is stored in right-canonical form, ``sum_{s, r} A[l, s, r] A*[l', s, r]
= delta_{l l'}``, so the environment to the right of any site is the identity.
States prepared with truncation (circuits and quench dynamics with a maximum
bond dimension) are, as test states, the truncated MPS itself: bits and targets
both come from the same normalised MPS.

Samplers (``sampler(graph, rng) -> MPSState``, chain devices only):
``generic_mps``, ``ising_quench_mps``, ``mfim_mps``, ``oat_mps``, mirroring
``generic``, ``ising_quench``, ``mfim`` and ``oat`` of :mod:`gnn_qst.quantum.ensembles`.
"""

from __future__ import annotations

import numpy as np

from gnn_qst.measurement.sampling import BASIS_CHANGE
from gnn_qst.quantum.graphs import QubitGraph
from gnn_qst.quantum.states import haar_unitary

MAX_BOND = 64  # maximum bond dimension of truncated preparations


class MPSState:
    """Normalised open-boundary MPS of ``L`` qubits in right-canonical form.

    Parameters
    ----------
    tensors : list of arrays, shapes (D_left, 2, D_right)
        Site tensors, with D = 1 at both ends; canonicalised and normalised here.
    triple_subset : int array (T', 3), optional
        If given, :meth:`triple_rdms` evaluates only these triples (sorted
        ``a < b < c``) and returns NaN for all others, which keeps the cost of
        three-qubit targets manageable on large devices.
    """

    def __init__(self, tensors, triple_subset=None):
        self.tensors = _right_canonical([np.asarray(t, np.complex128) for t in tensors])
        self.L = len(self.tensors)
        self.triple_subset = None if triple_subset is None else {tuple(map(int, t)) for t in triple_subset}
        self._left = None

    # ------------------------------------------------------------------ RDMs
    def _left_envs(self):
        """Left environments E_n (D, D) of sites < n; E_0 = [[1]]."""
        if self._left is None:
            envs = [np.ones((1, 1), complex)]
            for A in self.tensors[:-1]:
                envs.append(np.einsum("ab,asc,bsd->cd", envs[-1], A, A.conj(), optimize=True))
            self._left = envs
        return self._left

    def _transfer(self, X, n):
        """Carry X[c, d, K] (K = flattened open indices) through site n with the physical index traced."""
        A = self.tensors[n]
        Dl, d, Dr = A.shape
        K = X.shape[2]
        T = A.reshape(Dl, d * Dr).T @ X.reshape(Dl, -1)  # (s c, b K)
        T = T.reshape(d, Dr, Dl, K).transpose(1, 3, 0, 2).reshape(Dr * K, d * Dl)  # (c K, s b)
        Y = T @ A.conj().transpose(1, 0, 2).reshape(d * Dl, Dr)  # (c K, d)
        return Y.reshape(Dr, K, Dr).transpose(0, 2, 1)

    def _extend(self, X, n):
        """Open site n on X[a, b, K]: returns X'[c, d, K * 4] with the new (s, s') indices last."""
        A = self.tensors[n]
        Dl, d, Dr = A.shape
        K = X.shape[2]
        T = A.reshape(Dl, d * Dr).T @ X.reshape(Dl, -1)  # (s c, b K)
        T = T.reshape(d, Dr, Dl, K).transpose(1, 3, 0, 2).reshape(Dr * K * d, Dl)  # (c K s, b)
        Y = T @ A.conj().reshape(Dl, d * Dr)  # (c K s, t d)
        Y = Y.reshape(Dr, K, d, d, Dr).transpose(0, 4, 1, 2, 3)  # (c, d, K, s, t)
        return Y.reshape(Dr, Dr, K * d * d)

    def _close(self, X, n):
        """Open site n on X[a, b, K] and trace the right bond (right environment = identity): (K, 2, 2)."""
        A = self.tensors[n]
        M = np.einsum("asz,btz->abst", A, A.conj())  # (a, b, s, t)
        return np.tensordot(X, M, axes=([0, 1], [0, 1]))  # (K, s, t)

    def local_rdms(self, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """All single-qubit RDMs (L, 2, 2) and the RDMs (P, 4, 4) of the listed pairs (i < j)."""
        L = self.L
        rho1 = np.empty((L, 2, 2), complex)
        want = {}
        for k, (i, j) in enumerate(np.asarray(pairs).tolist()):
            if not i < j:
                raise ValueError("pairs must be ordered i < j")
            want.setdefault(i, {})[j] = k
        rho2 = np.empty((len(pairs), 4, 4), complex)
        for i in range(L):
            E = self._left_envs()[i][:, :, None]
            rho1[i] = self._close(E, i)[0]
            js = want.get(i, {})
            if not js:
                continue
            Y = self._extend(E, i)  # (c, d, 4): (s_i, s_i')
            for n in range(i + 1, max(js) + 1):
                if n in js:
                    r = self._close(Y, n).reshape(2, 2, 2, 2)  # (s_i, s_i', s_n, s_n')
                    rho2[js[n]] = r.transpose(0, 2, 1, 3).reshape(4, 4)
                Y = self._transfer(Y, n)
        return rho1, rho2

    def triple_rdms(self, triples: np.ndarray) -> np.ndarray:
        """RDMs (T, 8, 8) of the listed triples (a < b < c); NaN outside ``triple_subset``."""
        triples = np.asarray(triples).reshape(-1, 3)
        out = np.full((len(triples), 8, 8), np.nan, complex)
        want = {}
        for k, t in enumerate(triples.tolist()):
            if not t[0] < t[1] < t[2]:
                raise ValueError("triples must be ordered a < b < c")
            if self.triple_subset is None or tuple(t) in self.triple_subset:
                want.setdefault(t[0], {}).setdefault(t[1], {})[t[2]] = k
        for a, by_b in want.items():
            Y = self._extend(self._left_envs()[a][:, :, None], a)  # (., ., 4)
            for b in range(a + 1, max(by_b) + 1):
                if b in by_b:
                    cs = by_b[b]
                    Z = self._extend(Y, b)  # (., ., 16): (sa, sa', sb, sb')
                    for c in range(b + 1, max(cs) + 1):
                        if c in cs:
                            r = self._close(Z, c).reshape(2, 2, 2, 2, 2, 2)  # (sa, sa', sb, sb', sc, sc')
                            out[cs[c]] = r.transpose(0, 2, 4, 1, 3, 5).reshape(8, 8)
                        Z = self._transfer(Z, c)
                Y = self._transfer(Y, b)
        return out

    # ------------------------------------------------------------- sampling
    def sample_bits(self, settings: np.ndarray, shots: int, rng: np.random.Generator,
                    rotations: np.ndarray | None = None) -> np.ndarray:
        """Ideal outcome bits (M, shots, L) in the product bases ``settings`` (0, 1, 2 = x, y, z).

        Exact sequential sampling from left to right, which the right-canonical form
        makes local. ``rotations`` (L, 2, 2), if given, act before the basis change,
        as in :func:`gnn_qst.measurement.sampling.sample_bitstrings`.
        """
        M, L = len(settings), self.L
        bits = np.empty((M, shots, L), np.uint8)
        for m, setting in enumerate(settings):
            v = np.ones((shots, 1), complex)
            for n, b in enumerate(setting):
                U = BASIS_CHANGE[b] if rotations is None else BASIS_CHANGE[b] @ rotations[n]
                B = np.einsum("ts,asc->atc", U, self.tensors[n])  # rotated tensor
                w = np.einsum("ka,atc->ktc", v, B)  # (shots, 2, D_right)
                p = np.sum(np.abs(w) ** 2, axis=2)
                p0 = p[:, 0] / p.sum(axis=1)
                s = (rng.random(shots) >= p0).astype(np.int64)
                bits[m, :, n] = s
                v = w[np.arange(shots), s]
                v /= np.linalg.norm(v, axis=1, keepdims=True)
        return bits

    def to_dense(self) -> np.ndarray:
        """State vector (for tests on small L)."""
        psi = self.tensors[0][0]  # (2, D)
        for A in self.tensors[1:]:
            psi = np.einsum("xa,asb->xsb", psi, A).reshape(-1, A.shape[2])
        return psi[:, 0]


def _right_canonical(tensors):
    """Right-canonical, normalised copy of an open MPS (exact QR sweep from the right)."""
    ts = [t.copy() for t in tensors]
    for n in range(len(ts) - 1, 0, -1):
        Dl, d, Dr = ts[n].shape
        q, r = np.linalg.qr(ts[n].reshape(Dl, d * Dr).T)  # A^T = q r  ->  A = r^T q^T
        k = q.shape[1]
        ts[n] = q.T.reshape(k, d, Dr)
        ts[n - 1] = np.einsum("asb,cb->asc", ts[n - 1], r)
    ts[0] /= np.linalg.norm(ts[0])
    return ts


def from_quimb(psi) -> list[np.ndarray]:
    """Site tensors (D_left, 2, D_right) of a quimb ``MatrixProductState``."""
    import quimb.tensor as qtn

    L, out = psi.L, []
    for n in range(L):
        t = psi[n]
        left = list(qtn.bonds(psi[n - 1], t)) if n > 0 else []
        right = list(qtn.bonds(t, psi[n + 1])) if n < L - 1 else []
        arr = t.transpose(*(left + [psi.site_ind(n)] + right)).data
        if not left:
            arr = arr[None]
        if not right:
            arr = arr[..., None]
        out.append(np.asarray(arr))
    return out


def _product_tensors(singles):
    return [np.asarray(s, complex).reshape(1, 2, 1) for s in singles]


def _random_single(rng):
    return haar_unitary(2, rng)[:, 0]


def _require_chain(graph: QubitGraph):
    expected = {(i, i + 1) for i in range(graph.L - 1)}
    if set(map(tuple, graph.pairs.tolist())) != expected:
        raise ValueError("MPS samplers are implemented for chain devices only")


# ---------------------------------------------------------------- samplers
def generic_mps(graph: QubitGraph, rng: np.random.Generator, max_depth: int = 8, p_product: float = 0.1,
                max_bond: int = MAX_BOND) -> MPSState:
    """MPS analogue of :func:`gnn_qst.quantum.ensembles.generic_local` on a chain.

    With probability ``p_product`` a random product state, otherwise a brickwork
    circuit of Haar-random gates (odd and even bonds alternating, as the edge
    colouring of a chain) of depth uniform in ``1..max_depth`` on a random product
    state, applied with SVD truncation at ``max_bond``.
    """
    import quimb.tensor as qtn

    _require_chain(graph)
    L = graph.L
    singles = [_random_single(rng) for _ in range(L)]
    if rng.random() < p_product:
        return MPSState(_product_tensors(singles))
    depth = int(rng.integers(1, max_depth + 1))
    psi = qtn.MPS_product_state([s for s in singles])
    circ = qtn.CircuitMPS(psi0=psi, max_bond=max_bond, cutoff=1e-12)
    layers = [[(i, i + 1) for i in range(0, L - 1, 2)], [(i, i + 1) for i in range(1, L - 1, 2)]]
    for k in range(depth):
        for i, j in layers[k % 2]:
            circ.apply_gate_raw(haar_unitary(4, rng), (i, j))
    return MPSState(from_quimb(circ.psi))


def _mfim_terms(J, hx, hz):
    """Two-site and one-site terms of H = -J sum Z Z - hx sum X + hz sum Z (Pauli matrices)."""
    X = np.array([[0, 1], [1, 0]], complex)
    Z = np.diag([1.0, -1.0]).astype(complex)
    return -J * np.kron(Z, Z), -hx * X + hz * Z


def ising_quench_mps(graph: QubitGraph, rng: np.random.Generator, J: float = 1.0, hx: float = 1.05,
                     hz: float = 0.5, t_max: float = 5.0, dt: float = 0.05,
                     max_bond: int = MAX_BOND) -> MPSState:
    """MPS analogue of :func:`gnn_qst.quantum.ensembles.ising_quench`: ``|0...0>`` evolved
    with the mixed-field Ising chain for a time uniform in ``[0, t_max]``, by second-order
    TEBD with step ``dt`` and truncation at ``max_bond``."""
    import quimb.tensor as qtn

    _require_chain(graph)
    L = graph.L
    t = float(rng.uniform(0, t_max))
    H2, H1 = _mfim_terms(J, hx, hz)
    psi0 = qtn.MPS_computational_state("0" * L)
    if t == 0:
        return MPSState(from_quimb(psi0))
    tebd = qtn.TEBD(psi0, qtn.LocalHam1D(L, H2=H2, H1=H1), dt=dt, split_opts={"max_bond": max_bond, "cutoff": 1e-12})
    tebd.update_to(t, order=2, progbar=False)
    return MPSState(from_quimb(tebd.pt))


def mfim_mps(graph: QubitGraph, rng: np.random.Generator, J: float = 1.0, hx=(0.2, 2.0), hz=(0.05, 0.5),
             max_bond: int = MAX_BOND) -> MPSState:
    """MPS analogue of :func:`gnn_qst.quantum.ensembles.mfim_ground`, by two-site DMRG."""
    import quimb as qu
    import quimb.tensor as qtn

    _require_chain(graph)
    hx_v = rng.uniform(*hx)
    hz_v = rng.uniform(*hz) * rng.choice([-1.0, 1.0])
    b = qtn.SpinHam1D(S=1 / 2)
    b += -J, qu.pauli("Z"), qu.pauli("Z")
    b += -hx_v, qu.pauli("X")
    b += hz_v, qu.pauli("Z")
    d = qtn.DMRG2(b.build_mpo(graph.L), bond_dims=[16, 32, max_bond], cutoffs=1e-12)
    d.solve(tol=1e-9, max_sweeps=20, verbosity=0)
    return MPSState(from_quimb(d.state))


def oat_mps(graph: QubitGraph, rng: np.random.Generator, t: float | None = None) -> MPSState:
    """One-axis-twisting state ``exp(-i t Jz^2)|+>^L`` as an exact MPS of bond dimension L + 1.

    The bond index counts the qubits in ``|1>`` to the left of the bond, so the
    phase ``exp(-i t (L/2 - n1)^2)`` is applied on the last site.
    """
    L = graph.L
    if t is None:
        t = rng.uniform(0, np.pi)
    ts = []
    for n in range(L):
        Dl, Dr = (1 if n == 0 else n + 1), (1 if n == L - 1 else n + 2)
        A = np.zeros((Dl, 2, Dr), complex)
        for k in range(Dl):
            for s in (0, 1):
                kk = k + s
                if n < L - 1:
                    A[k, s, kk] = 1 / np.sqrt(2)
                else:
                    A[k, s, 0] = np.exp(-1j * t * (L / 2 - kk) ** 2) / np.sqrt(2)
        ts.append(A)
    return MPSState(ts)


MPS_ENSEMBLES = {"generic": generic_mps, "ising_quench": ising_quench_mps, "mfim": mfim_mps, "oat": oat_mps}
