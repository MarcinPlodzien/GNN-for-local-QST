"""Pin JAX to the CPU when :mod:`gnn_qst` is imported.

The module sets ``JAX_PLATFORMS=cpu`` in the environment, so that JAX never
initialises a GPU or TPU backend. Set the environment variable
``GNN_QST_ALLOW_GPU=1`` *before* importing :mod:`gnn_qst` to leave the platform
choice to JAX.

If JAX was imported before :mod:`gnn_qst` (e.g. in a notebook), setting the
environment variable is no longer enough, so the JAX configuration is updated
as well. If JAX has already initialised a non-CPU backend, this cannot be
undone and a ``RuntimeWarning`` is issued; in that case restart the process
and import ``gnn_qst`` first, or set ``JAX_PLATFORMS=cpu`` in the shell.
"""

import os
import sys
import warnings

if os.environ.get("GNN_QST_ALLOW_GPU", "0") != "1":
    os.environ["JAX_PLATFORMS"] = "cpu"
    if "jax" in sys.modules:
        import jax

        try:
            jax.config.update("jax_platforms", "cpu")
        except Exception:  # backend already initialised
            pass
        try:
            if jax.default_backend() != "cpu":
                warnings.warn(
                    "JAX was initialised on a non-CPU backend before gnn_qst was imported; "
                    "restart and import gnn_qst first (or export JAX_PLATFORMS=cpu).",
                    RuntimeWarning,
                )
        except Exception:
            pass
