"""Command-line wrapper for running from a source checkout without installing the package.

Equivalent to the installed command ``gnn-qst-generate``; see :mod:`gnn_qst.cli.generate` for the options.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gnn_qst.cli.generate import main  # noqa: E402

if __name__ == "__main__":
    main()
