"""Ensembles of random states on a qubit graph.

Haar-random states of many qubits have nearly maximally mixed few-body
marginals (their two-qubit RDMs approach I/4 exponentially fast in L). Apart
from ``haar``, the ensembles below produce states with non-trivial local
structure, built from the couplings of the graph:

``product``   random product states (no entanglement)
``circuit``   random brickwork circuits of Haar two-qubit gates on the graph edges
``tfim``      ground states of disordered transverse-field Ising models
``xxz``       ground states of disordered XXZ models
``mfim``      ground states of the mixed-field Ising model across its phase diagram
``oat``       one-axis-twisting states ``exp(-i t Jz^2)|+>^L`` (all-to-all, permutation invariant)
``ising_quench`` quench dynamics in the mixed-field (non-integrable) Ising model
``generic``   model-agnostic training mix (random circuits of random depth + product states)
``haar``      Haar-random states (nearly maximally mixed marginals at large L)

Every sampler has the signature ``sampler(graph, rng, **params) -> psi`` and
returns a normalised state vector of length ``2**graph.L``. Use
:func:`get_sampler` to obtain one by name and :func:`mixture` to combine several.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from gnn_qst.quantum import hamiltonians as ham
from gnn_qst.quantum.graphs import QubitGraph
from gnn_qst.quantum.states import apply_2q, basis_bits, haar_unitary, product_state, zero_state

Sampler = Callable[..., np.ndarray]


def random_product(graph: QubitGraph, rng: np.random.Generator) -> np.ndarray:
    """Product of independent Haar-random single-qubit states, length ``2**L``."""
    singles = np.stack([haar_unitary(2, rng)[:, 0] for _ in range(graph.L)])
    return product_state(singles)


def haar(graph: QubitGraph, rng: np.random.Generator) -> np.ndarray:
    """Haar-random state on the full Hilbert space (normalised complex Gaussian vector)."""
    v = rng.normal(size=2**graph.L) + 1j * rng.normal(size=2**graph.L)
    return v / np.linalg.norm(v)


def random_circuit(
    graph: QubitGraph,
    rng: np.random.Generator,
    depth: int | tuple[int, int] = (1, 4),
    random_initial: bool = True,
) -> np.ndarray:
    """Brickwork circuit of Haar-random two-qubit gates on the graph edges.

    The edges are partitioned into matchings (``graph.edge_coloring()``); layer
    ``k`` applies an independent Haar gate to every edge of matching
    ``k mod n_colors``. Depth controls how far correlations spread.

    Parameters
    ----------
    graph : QubitGraph
    rng : numpy.random.Generator
    depth : int or (int, int)
        Number of layers, or an inclusive range ``(lo, hi)`` sampled uniformly per state.
    random_initial : bool
        Start from a random product state instead of ``|0...0>``.
    """
    L = graph.L
    if isinstance(depth, tuple):
        depth = int(rng.integers(depth[0], depth[1] + 1))
    psi = random_product(graph, rng) if random_initial else zero_state(L)
    layers = graph.edge_coloring()
    if not layers:
        return psi
    for k in range(depth):
        for i, j in layers[k % len(layers)]:
            psi = apply_2q(psi, haar_unitary(4, rng), i, j, L)
    return psi / np.linalg.norm(psi)


def tfim_ground(
    graph: QubitGraph,
    rng: np.random.Generator,
    J: tuple[float, float] = (0.5, 1.5),
    h: tuple[float, float] = (0.2, 2.0),
    disorder: float = 0.2,
) -> np.ndarray:
    """Ground state of a disordered TFIM.

    A mean coupling ``J0`` and field ``h0`` are drawn uniformly from the given
    ranges (so that both phases and the critical region are covered); each bond
    and site then gets a relative disorder ``1 + disorder * U(-1, 1)``.
    A longitudinal field of strength 1e-3 with random sign breaks the Z2
    degeneracy in the ordered phase.

    Parameters
    ----------
    J, h : (float, float)
        Ranges of the mean coupling and the mean transverse field.
    disorder : float
        Relative disorder strength.
    """
    L, P = graph.L, graph.n_pairs
    J0, h0 = rng.uniform(*J), rng.uniform(*h)
    Jv = J0 * (1 + disorder * rng.uniform(-1, 1, P))
    hv = h0 * (1 + disorder * rng.uniform(-1, 1, L))
    H = ham.tfim(graph, Jv, hv) + ham.xxz(graph, 0.0, 0.0, hz=1e-3 * rng.choice([-1, 1]))
    return ham.ground_state(H, rng)


def mfim_ground(
    graph: QubitGraph,
    rng: np.random.Generator,
    J: float = 1.0,
    hx: tuple[float, float] = (0.2, 2.0),
    hz: tuple[float, float] = (0.05, 0.5),
) -> np.ndarray:
    """Ground state of the mixed-field Ising model on the graph couplings.

    ``H = - J sum_<ij> Z_i Z_j - hx sum_i X_i + hz sum_i Z_i`` with ``hx`` uniform in
    its range and ``|hz|`` uniform in its range with a random sign. On a chain the
    range of ``hx`` covers the ordered phase, the region of the transverse-field
    critical point (``hx = J`` at ``hz = 0``) and the paramagnet. The lower bound on
    ``|hz|`` lifts the ordered-phase degeneracy, so the ground state is not a cat state.
    """
    hx_v = rng.uniform(*hx)
    hz_v = rng.uniform(*hz) * rng.choice([-1.0, 1.0])
    H = ham.tfim(graph, J, hx_v) + ham.xxz(graph, 0.0, 0.0, hz=hz_v)
    return ham.ground_state(H, rng)


def xxz_ground(
    graph: QubitGraph,
    rng: np.random.Generator,
    Delta: tuple[float, float] = (-1.5, 1.5),
    hz: float = 0.5,
    disorder: float = 0.2,
) -> np.ndarray:
    """Ground state of a disordered XXZ model.

    The anisotropy mean ``D0`` is drawn uniformly from ``Delta``; each bond gets
    ``Jxy = 1 + disorder * U(-1, 1)`` and ``Delta = D0 * (1 + disorder * U(-1, 1))``,
    and each site a longitudinal field ``hz * U(-1, 1)`` (conventions of :func:`hamiltonians.xxz`).
    """
    L, P = graph.L, graph.n_pairs
    D0 = rng.uniform(*Delta)
    Jxy = 1 + disorder * rng.uniform(-1, 1, P)
    Dv = D0 * (1 + disorder * rng.uniform(-1, 1, P))
    hv = hz * rng.uniform(-1, 1, L)
    return ham.ground_state(ham.xxz(graph, Jxy, Dv, hv), rng)


def oat(
    graph: QubitGraph,
    rng: np.random.Generator,
    t: float | None = None,
) -> np.ndarray:
    """One-axis-twisting state ``exp(-i t Jz^2) |+>^L`` with ``Jz = sum_q Z_q / 2``.

    ``t`` is drawn uniformly from ``[0, pi)`` if not given. At ``t = pi/2`` and
    even L this is a GHZ (cat) state along x. The graph should be ``complete``
    because OAT correlates all pairs equally.
    """
    L = graph.L
    if t is None:
        t = rng.uniform(0, np.pi)
    jz = 0.5 * (L - 2 * basis_bits(L).astype(np.int64).sum(axis=1))
    return np.exp(-1j * t * jz**2) / np.sqrt(2**L)


#: Cached quench trajectories, keyed by (graph, couplings, initial state, dt); oldest evicted first.
_QUENCH_CACHE: dict = {}
_QUENCH_CACHE_MAX = 4


def _quench_trajectory(graph: QubitGraph, J: float, hx: float, hz: float, initial: str, dt: float):
    """Hamiltonian (complex CSR) and a lazily filled list of states at times 0, dt, 2 dt, ...

    The list is cached per (graph, couplings, initial state, dt), so repeated calls
    with the same parameters share one Hamiltonian and one coarse trajectory. At most
    ``_QUENCH_CACHE_MAX`` trajectories are kept.
    """
    key = (graph.L, graph.edges, J, hx, hz, initial, dt)
    if key not in _QUENCH_CACHE:
        if len(_QUENCH_CACHE) >= _QUENCH_CACHE_MAX:
            _QUENCH_CACHE.pop(next(iter(_QUENCH_CACHE)))
        L = graph.L
        H = (ham.tfim(graph, J, hx) + ham.xxz(graph, 0.0, 0.0, hz=hz)).tocsr().astype(np.complex128)
        H.eliminate_zeros()
        psi0 = zero_state(L) if initial == "zero" else np.full(2**L, 2 ** (-L / 2), dtype=complex)
        _QUENCH_CACHE[key] = (H, [psi0])
    return _QUENCH_CACHE[key]


def ising_quench(
    graph: QubitGraph,
    rng: np.random.Generator,
    t: float | tuple[float, float] = (0.0, 5.0),
    J: float = 1.0,
    hx: float = 1.05,
    hz: float = 0.5,
    initial: str = "zero",
    dt_cache: float = 0.5,
) -> np.ndarray:
    """State after a quench in the mixed-field Ising model.

    ``|psi(t)> = exp(-i H t) |psi_0>`` with
    ``H = - J sum_<ij> Z_i Z_j - hx sum_i X_i + hz sum_i Z_i`` on the graph edges.
    The default fields ``hx = 1.05, hz = 0.5`` are a standard non-integrable point
    (Banuls, Cirac, Hastings, PRL 106, 050405 (2011)). The time is drawn uniformly
    from the range ``t`` if a range is given.

    The evolution is exact (Krylov/Taylor action of the matrix exponential,
    ``scipy.sparse.linalg.expm_multiply``). For the deterministic initial states,
    states on the grid ``0, dt_cache, 2 dt_cache, ...`` are cached and each sample
    is evolved only from the nearest grid time below ``t``, which bounds the
    evolution per sample by ``dt_cache``.

    Parameters
    ----------
    t : float or (float, float)
        Evolution time, or a range from which it is drawn uniformly.
    J, hx, hz : float
        Ising coupling, transverse and longitudinal field.
    initial : str
        ``"zero"`` (all spins up along z), ``"plus"`` (all along x) or ``"random"``
        (a fresh random product state per sample, not cached).
    dt_cache : float
        Spacing of cached grid states (deterministic initial states only).
    """
    import scipy.sparse.linalg as spla

    if isinstance(t, (tuple, list)):
        t = rng.uniform(t[0], t[1])
    if initial == "random":
        H = (ham.tfim(graph, J, hx) + ham.xxz(graph, 0.0, 0.0, hz=hz)).tocsr().astype(np.complex128)
        psi = spla.expm_multiply(-1j * t * H, random_product(graph, rng))
        return psi / np.linalg.norm(psi)
    if initial not in ("zero", "plus"):
        raise ValueError(f"unknown initial state {initial!r}")
    H, grid = _quench_trajectory(graph, J, hx, hz, initial, dt_cache)
    k = int(t // dt_cache)
    while len(grid) <= k:  # extend the cached trajectory on demand
        nxt = spla.expm_multiply(-1j * dt_cache * H, grid[-1])
        grid.append(nxt / np.linalg.norm(nxt))
    rest = t - k * dt_cache
    psi = grid[k] if rest == 0 else spla.expm_multiply(-1j * rest * H, grid[k])
    return psi / np.linalg.norm(psi)


def generic_local(
    graph: QubitGraph,
    rng: np.random.Generator,
    max_depth: int = 8,
    p_product: float = 0.1,
) -> np.ndarray:
    """Model-agnostic ensemble of random local states.

    With probability ``p_product`` a random product state, otherwise a random
    brickwork circuit (:func:`random_circuit`, random initial product state) of
    depth uniform in ``1..max_depth``. Unlike Haar states, whose two-qubit
    marginals concentrate at I/4 as L grows, shallow circuits keep marginals of
    widely varying purity, and the ensemble refers to no Hamiltonian. At L = 2 the
    pair is the whole pure state (purity 1); at L = 3 the pair purity is at least 1/2.
    """
    if rng.random() < p_product:
        return random_product(graph, rng)
    return random_circuit(graph, rng, depth=(1, max_depth))


def longrange_circuit(
    graph: QubitGraph,
    rng: np.random.Generator,
    gates_per_qubit: tuple[float, float] = (0.5, 2.0),
) -> np.ndarray:
    """Random circuit of Haar-random two-qubit gates on uniformly random qubit pairs.

    The pairs ignore the couplings of ``graph``, so correlations do not decay with
    the distance on the device. The number of gates is ``round(g * L)`` with ``g``
    uniform in ``gates_per_qubit``, applied to a random product state.
    """
    L = graph.L
    psi = random_product(graph, rng)
    n_gates = max(1, int(round(rng.uniform(*gates_per_qubit) * L)))
    for _ in range(n_gates):
        i, j = rng.choice(L, size=2, replace=False)
        psi = apply_2q(psi, haar_unitary(4, rng), int(i), int(j), L)
    return psi / np.linalg.norm(psi)


def tfim_mixed_ground(
    graph: QubitGraph,
    rng: np.random.Generator,
    J: tuple[float, float] = (0.5, 1.5),
    h: tuple[float, float] = (0.2, 2.0),
    hz: tuple[float, float] = (-0.5, 0.5),
    disorder: float = 0.2,
) -> np.ndarray:
    """Ground state of a disordered Ising model in transverse and longitudinal fields.

    As :func:`tfim_ground`, with a mean longitudinal field drawn uniformly from
    ``hz`` and the same relative disorder on every site, so that the ensemble
    contains polarized ground states. Field conventions of :func:`hamiltonians.xxz`.
    """
    L, P = graph.L, graph.n_pairs
    J0, h0, z0 = rng.uniform(*J), rng.uniform(*h), rng.uniform(*hz)
    Jv = J0 * (1 + disorder * rng.uniform(-1, 1, P))
    hv = h0 * (1 + disorder * rng.uniform(-1, 1, L))
    zv = z0 * (1 + disorder * rng.uniform(-1, 1, L)) + 1e-3 * rng.choice([-1, 1])
    H = ham.tfim(graph, Jv, hv) + ham.xxz(graph, 0.0, 0.0, hz=zv)
    return ham.ground_state(H, rng)


#: Registry of state samplers by name.
ENSEMBLES: dict[str, Sampler] = {
    "product": random_product,
    "haar": haar,
    "circuit": random_circuit,
    "tfim": tfim_ground,
    "xxz": xxz_ground,
    "mfim": mfim_ground,
    "oat": oat,
    "ising_quench": ising_quench,
    "generic": generic_local,
    "longrange": longrange_circuit,
    "tfim_mixed": tfim_mixed_ground,
}


def get_sampler(name: str) -> Sampler:
    """Return the state sampler registered under ``name`` in :data:`ENSEMBLES`."""
    if name not in ENSEMBLES:
        raise KeyError(f"unknown ensemble {name!r}; choose from {sorted(ENSEMBLES)}")
    return ENSEMBLES[name]


def mixture(names_and_weights: dict[str, float], params: dict[str, dict] | None = None) -> Sampler:
    """Sampler that draws from several ensembles with given weights.

    Parameters
    ----------
    names_and_weights : dict of str to float
        Ensemble names and relative weights (normalised internally).
    params : dict of str to dict, optional
        Keyword arguments passed to each named sampler.

    Returns
    -------
    callable
        ``sampler(graph, rng) -> psi``. It accepts no further keyword arguments;
        its attribute ``spec`` records the normalised weights and parameters.

    Examples
    --------
    >>> s = mixture({"circuit": 0.5, "tfim": 0.3, "xxz": 0.2})
    >>> psi = s(graph, rng)
    """
    names = list(names_and_weights)
    w = np.array([names_and_weights[n] for n in names], dtype=float)
    w /= w.sum()
    params = params or {}

    def sampler(graph: QubitGraph, rng: np.random.Generator, **kwargs) -> np.ndarray:
        """Draw an ensemble name with the given weights, then a state from it.

        Parameters of the component ensembles are fixed by ``params`` when the
        mixture is created; extra keyword arguments are rejected.
        """
        if kwargs:
            raise TypeError(
                f"mixture samplers take no keyword arguments (got {sorted(kwargs)}); "
                "pass component parameters through mixture(..., params=...)"
            )
        n = names[rng.choice(len(names), p=w)]
        return get_sampler(n)(graph, rng, **params.get(n, {}))

    sampler.__name__ = "mixture"
    sampler.spec = {"mixture": dict(zip(names, w.tolist())), "params": params}
    return sampler
