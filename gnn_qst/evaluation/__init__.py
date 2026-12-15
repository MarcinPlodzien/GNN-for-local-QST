"""Metrics, baselines and comparison reports.

Modules
-------
metrics    HS distance, fidelity, trace distance, consistency and correlator errors.
report     Tables comparing the stored baselines with the network
           (:func:`compare_on_dataset`, :func:`size_transfer_table`,
           :func:`format_table`, :func:`save_rows`).
baselines  Global shrinkage toward the maximally mixed state.
"""

from gnn_qst.evaluation import metrics
from gnn_qst.evaluation.report import compare_on_dataset, format_table, save_rows, size_transfer_table

__all__ = ["metrics", "compare_on_dataset", "format_table", "save_rows", "size_transfer_table"]
