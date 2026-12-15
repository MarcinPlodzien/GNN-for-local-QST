# Contributing

Bug reports, questions and pull requests are welcome through the issue tracker of the repository.

## Development setup

```bash
pip install -e ".[dev,figures,mps]"
```

Importing `gnn_qst` pins JAX to the CPU, and the tests do the same in [tests/conftest.py](tests/conftest.py), so no GPU is needed or used.

## Before opening a pull request

```bash
ruff check .        # lint and import order (configuration in pyproject.toml, line length 110)
pytest              # the full test suite
```

Every change to the package should keep `ruff check .` and `pytest` passing. New functionality comes with tests in [tests/](tests/); a bug fix comes with a test that fails without it.

## Code and docstring style

- Keep the layers separate: `quantum` and `measurement` use NumPy only and must not import JAX; the network, training and evaluation code live in `model`, `training` and `evaluation`. File paths, run names and reporting belong in `experiments/` or `gnn_qst/cli/`, not in the package.
- Every module starts with a docstring that states what it computes, the conventions it uses (array shapes, orderings, units) and the reference of every method taken from the literature.
- Public functions and classes have NumPy-style docstrings with `Parameters`, `Returns` and, where relevant, `Raises` sections, including array shapes such as `(B, P, 4, 4)`.
- Follow the conventions of [docs/architecture.md](docs/architecture.md): qubit 0 is the most significant bit, bit 0 is the +1 outcome, settings use `0, 1, 2` for `X, Y, Z`.
- Random numbers come from an explicit seed or `numpy.random.Generator`, never from global state, so that every dataset can be regenerated.
