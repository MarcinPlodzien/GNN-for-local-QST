"""Quantum primitives for local tomography on qubit graphs.

Submodules
----------
paulis        Pauli matrices and conversions between density matrices and Pauli
              correlators for one, two and three qubits.
states        State-vector utilities (gates, reduced density matrices, Haar unitaries).
graphs        :class:`QubitGraph` and factories for chains, rings, ladders and lattices.
hamiltonians  Sparse spin Hamiltonians (TFIM, XXZ) and exact ground states.
ensembles     Samplers of random states (circuits, ground states, quenches, ...).

All states are dense NumPy vectors of length ``2**L`` with qubit 0 as the most
significant bit.
"""

from gnn_qst.quantum import ensembles, graphs, hamiltonians, paulis, states
from gnn_qst.quantum.graphs import QubitGraph, make_graph

__all__ = ["ensembles", "graphs", "hamiltonians", "paulis", "states", "QubitGraph", "make_graph"]
