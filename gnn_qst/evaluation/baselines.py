"""Shrinkage baseline: a uniform pull of the raw estimate toward the maximally mixed state.

For raw RDMs R and targets T of dimension d, the estimator

    S = (1 - lam) R + lam I/d

has squared HS error ||R - T - lam (R - I/d)||^2, which is minimised in closed form by

    lam* = sum <R - T, R - I/d> / sum ||R - I/d||^2,

with the sums running over all RDMs of the fitting data and <A, B> = Re Tr A^dag B.
The parameter is fitted on training data with :func:`fit_shrinkage` and applied
to test data with :func:`shrink`. It measures how much of a learned improvement
a single global shrinkage already achieves. The estimator is a density matrix
for 0 <= lam <= 1, and :func:`fit_shrinkage` clips ``lam`` to this range.
"""

from __future__ import annotations

import numpy as np


def fit_shrinkage(raw: list[np.ndarray] | np.ndarray, target: list[np.ndarray] | np.ndarray) -> float:
    """Optimal shrinkage weight ``lam*`` for raw RDMs and their targets.

    Parameters
    ----------
    raw : np.ndarray or list of np.ndarray, each of shape (..., d, d)
        Raw RDMs; a list may mix arrays of different d (e.g. one- and two-qubit RDMs).
    target : np.ndarray or list of np.ndarray
        Target RDMs, matching ``raw`` element by element.

    Returns
    -------
    float
        ``lam*`` pooled over all arrays and clipped to [0, 1], so that the shrunk
        estimate is a convex combination of density matrices and therefore
        physical; empty arrays are skipped, and 0.0 is returned if every R equals I/d.
    """
    raw = [np.asarray(r, np.complex128) for r in (raw if isinstance(raw, list) else [raw])]
    target = [np.asarray(t, np.complex128) for t in (target if isinstance(target, list) else [target])]
    num = den = 0.0
    for R, T in zip(raw, target):
        if R.size == 0:
            continue
        d = R.shape[-1]
        D = R - np.eye(d) / d
        num += float(np.real(np.sum(np.conj(R - T) * D)))
        den += float(np.real(np.sum(np.conj(D) * D)))
    return float(np.clip(num / den, 0.0, 1.0)) if den > 0 else 0.0


def shrink(raw: np.ndarray, lam: float) -> np.ndarray:
    """Apply the shrinkage estimator ``(1 - lam) raw + lam I/d``.

    Parameters
    ----------
    raw : np.ndarray, shape (..., d, d)
        Raw RDMs.
    lam : float
        Shrinkage weight.

    Returns
    -------
    np.ndarray, shape (..., d, d)
    """
    raw = np.asarray(raw)
    d = raw.shape[-1]
    return (1.0 - lam) * raw + lam * np.eye(d) / d
