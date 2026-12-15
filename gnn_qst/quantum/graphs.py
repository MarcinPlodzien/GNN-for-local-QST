"""Qubit graphs and graph factories.

A :class:`QubitGraph` fixes the number of qubits ``L`` and an undirected edge
set. The edges serve as

1. the pairs whose two-qubit RDMs are reconstructed (the targets),
2. the message-passing graph of the GNN,
3. the support of local Hamiltonians, random circuits and crosstalk errors.

For the GNN every undirected edge ``(i, j)`` with ``i < j`` is turned into two
directed edges. Directed edge ``k < P`` is ``i -> j`` of pair ``k``; directed
edge ``k + P`` is the reverse ``j -> i``. With this fixed layout, pair
quantities and directed-edge quantities are related by simple index offsets.

Usage::

    g = make_graph("chain", 8)      # or chain(8), ring(8), ladder(4), square_lattice(3, 3)
    g.pairs, g.senders, g.receivers, g.triples
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property

import networkx as nx
import numpy as np


@dataclass(frozen=True)
class QubitGraph:
    """Undirected graph on ``L`` qubits.

    Parameters
    ----------
    L : int
        Number of qubits (nodes 0, ..., L-1).
    edges : tuple of (int, int)
        Edge list. Self-loops are dropped; edges are stored sorted with ``i < j``
        and without duplicates.
    name : str
        Human-readable label, e.g. ``"chain"``.

    Raises
    ------
    ValueError
        If an edge refers to a node outside ``0..L-1``.
    """

    L: int
    edges: tuple[tuple[int, int], ...]
    name: str = "custom"
    _meta: dict = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self):
        clean = sorted({(min(i, j), max(i, j)) for i, j in self.edges if i != j})
        for i, j in clean:
            if not (0 <= i < self.L and 0 <= j < self.L):
                raise ValueError(f"edge {(i, j)} outside 0..{self.L - 1}")
        object.__setattr__(self, "edges", tuple(clean))

    # ------------------------------------------------------------------ basic views
    @property
    def n_pairs(self) -> int:
        """Number of undirected edges P."""
        return len(self.edges)

    @cached_property
    def pairs(self) -> np.ndarray:
        """Undirected edges as int array, shape (P, 2), ``i < j``."""
        return np.array(self.edges, dtype=np.int32).reshape(-1, 2)

    @cached_property
    def senders(self) -> np.ndarray:
        """Sender node of each directed edge, shape (2P,)."""
        p = self.pairs
        return np.concatenate([p[:, 0], p[:, 1]]).astype(np.int32)

    @cached_property
    def receivers(self) -> np.ndarray:
        """Receiver node of each directed edge, shape (2P,)."""
        p = self.pairs
        return np.concatenate([p[:, 1], p[:, 0]]).astype(np.int32)

    @cached_property
    def degree(self) -> np.ndarray:
        """Node degrees, shape (L,)."""
        return np.bincount(self.pairs.reshape(-1), minlength=self.L)

    @cached_property
    def triples(self) -> np.ndarray:
        """Connected triples ``(a, b, c)``: ``b`` is adjacent to both ``a`` and ``c``, ``a < c``.

        Shape (T, 3), sorted by the middle qubit ``b`` and then by ``(a, c)``. On a chain
        these are the ``L - 2`` consecutive triples ``(i, i+1, i+2)``. A triple whose
        three qubits are mutually adjacent appears once for each choice of middle qubit.
        """
        nbrs = [sorted({j for e in self.edges for j in e if q in e and j != q}) for q in range(self.L)]
        out = [(a, b, c) for b in range(self.L) for k, a in enumerate(nbrs[b]) for c in nbrs[b][k + 1 :]]
        return np.array(out, dtype=np.int32).reshape(-1, 3)

    def to_networkx(self) -> nx.Graph:
        """The graph as a ``networkx.Graph`` with nodes 0..L-1."""
        g = nx.Graph()
        g.add_nodes_from(range(self.L))
        g.add_edges_from(self.edges)
        return g

    def edge_coloring(self) -> list[list[tuple[int, int]]]:
        """Partition the edges into matchings (layers of commuting two-qubit gates).

        Deterministic first-fit colouring over the *sorted* edge list: each edge
        gets the smallest colour not used by an adjacent edge already coloured.
        For chains this gives the standard odd/even brickwork (bonds (0,1),(2,3),...
        then (1,2),(3,4),...) at every length, so a depth-d circuit covers the
        same bond pattern for all L.
        """
        color_of: dict[tuple[int, int], int] = {}
        used_at: dict[int, set] = {q: set() for q in range(self.L)}
        for e in self.edges:
            busy = used_at[e[0]] | used_at[e[1]]
            c = 0
            while c in busy:
                c += 1
            color_of[e] = c
            used_at[e[0]].add(c)
            used_at[e[1]].add(c)
        n = max(color_of.values(), default=-1) + 1
        return [sorted(e for e, c in color_of.items() if c == k) for k in range(n)]


def all_triples(L: int) -> np.ndarray:
    """All unordered qubit triples ``(a, b, c)`` with ``a < b < c``, shape (L choose 3, 3)."""
    from itertools import combinations

    return np.array(list(combinations(range(L), 3)), dtype=np.int32).reshape(-1, 3)


# ---------------------------------------------------------------------- factories
def chain(L: int) -> QubitGraph:
    """Open chain 0-1-...-(L-1)."""
    return QubitGraph(L, tuple((i, i + 1) for i in range(L - 1)), name="chain")


def ring(L: int) -> QubitGraph:
    """Periodic chain of L qubits (a single edge for L = 2)."""
    edges = [(i, (i + 1) % L) for i in range(L)] if L > 2 else [(0, 1)]
    return QubitGraph(L, tuple(edges), name="ring")


def complete(L: int) -> QubitGraph:
    """All-to-all graph (e.g. for permutation-invariant states such as OAT)."""
    return QubitGraph(L, tuple((i, j) for i in range(L) for j in range(i + 1, L)), name="complete")


def ladder(n_rungs: int) -> QubitGraph:
    """Two-leg ladder with ``2 * n_rungs`` qubits; qubit ``2r + s`` is leg ``s`` of rung ``r``."""
    if n_rungs < 1:
        raise ValueError("ladder needs at least one rung")
    L = 2 * n_rungs
    edges = [(2 * r, 2 * r + 1) for r in range(n_rungs)]
    edges += [(2 * r + s, 2 * (r + 1) + s) for r in range(n_rungs - 1) for s in (0, 1)]
    return QubitGraph(L, tuple(edges), name="ladder")


def square_lattice(nx_: int, ny: int) -> QubitGraph:
    """Open ``nx_ x ny`` square lattice; site ``(x, y)`` is qubit ``y * nx_ + x``."""
    idx = lambda x, y: y * nx_ + x  # noqa: E731
    edges = [(idx(x, y), idx(x + 1, y)) for y in range(ny) for x in range(nx_ - 1)]
    edges += [(idx(x, y), idx(x, y + 1)) for y in range(ny - 1) for x in range(nx_)]
    return QubitGraph(nx_ * ny, tuple(edges), name="square")


def with_next_nearest(graph: QubitGraph) -> QubitGraph:
    """Add all distance-2 pairs of ``graph`` (useful to also reconstruct next-nearest RDMs)."""
    g = graph.to_networkx()
    extra = {
        (min(i, k), max(i, k)) for i in g.nodes for j in g.neighbors(i) for k in g.neighbors(j) if k != i
    }
    return QubitGraph(graph.L, tuple(set(graph.edges) | extra), name=graph.name + "+nnn")


#: Graph factories addressable by name in :func:`make_graph`; each takes the number of qubits L.
GRAPH_FACTORIES = {
    "chain": chain,
    "ring": ring,
    "complete": complete,
    "ladder": lambda L: ladder(L // 2),
}


def _check_L(name: str, L: int) -> None:
    """Raise ``ValueError`` if ``L`` is invalid for the named graph."""
    if L < 2:
        raise ValueError(f"graph {name!r} needs L >= 2 (got {L}); pair RDMs need at least one edge")
    if name == "ladder" and L % 2:
        raise ValueError(f"ladder needs an even number of qubits (got {L})")


def make_graph(name: str, L: int) -> QubitGraph:
    """Build a graph by name.

    Parameters
    ----------
    name : str
        One of ``"chain"``, ``"ring"``, ``"complete"``, ``"ladder"`` (L even).
    L : int
        Number of qubits, at least 2.

    Returns
    -------
    QubitGraph
    """
    if name not in GRAPH_FACTORIES:
        raise KeyError(f"unknown graph {name!r}; choose from {sorted(GRAPH_FACTORIES)}")
    _check_L(name, L)
    return GRAPH_FACTORIES[name](L)
