"""Training loop, loss evaluation and prediction for :class:`~gnn_qst.model.gnn.QubitGNN`.

:func:`train` minimises the loss of :func:`gnn_qst.training.losses.rdm_loss` with
AdamW (Loshchilov and Hutter, ICLR 2019, arXiv:1711.05101) from Optax, a cosine
decay of the learning rate to zero over all steps, and clipping of the global
gradient norm. Datasets of different graphs (different L or topology) are
trained jointly: each mini-batch comes from a single dataset, and the order of
the batches of all datasets is shuffled every epoch. JAX compiles one version of
the training step per graph shape and reuses it afterwards. After every epoch
the loss is evaluated on the validation datasets, and the model with the lowest
summed validation loss is returned.

:func:`predict_all` returns the one-, two- and three-qubit RDMs predicted for
every sample of a dataset; :func:`predict` returns only the one- and two-qubit
RDMs. Both read only the measured features, never the targets.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import optax

from gnn_qst.data.dataset import GraphDataset, check_disjoint
from gnn_qst.data.features import oriented_triple_nodes
from gnn_qst.model.gnn import QubitGNN, batched_apply
from gnn_qst.training.losses import rdm_loss


@dataclass
class TrainConfig:
    """Optimisation settings of :func:`train`.

    The optimiser is AdamW (Loshchilov and Hutter, arXiv:1711.05101) from Optax
    with a cosine-decay learning-rate schedule and global-norm gradient clipping.

    Attributes
    ----------
    epochs : int
        Number of passes over all training datasets.
    batch_size : int
        Samples per mini-batch.
    learning_rate : float
        Initial learning rate of the cosine schedule.
    weight_decay : float
        Decoupled weight decay of AdamW.
    grad_clip : float
        Maximum global gradient norm.
    w_node, w_cons, w_triple : float
        Loss weights, see :func:`gnn_qst.training.losses.rdm_loss`.
    seed : int
        Seed of the batch shuffling.
    log_every : int
        Print a progress line every ``log_every`` epochs (and after the last one).
    """

    epochs: int = 50
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    w_node: float = 1.0
    w_cons: float = 0.1
    w_triple: float = 1.0
    seed: int = 0
    log_every: int = 1

    def to_dict(self) -> dict:
        """Plain dict of all fields (for JSON metadata)."""
        return asdict(self)


@dataclass
class TrainHistory:
    """Per-epoch training and validation losses returned by :func:`train`.

    Attributes
    ----------
    train_loss : list of float
        Sample-weighted mean training loss of every epoch.
    val_loss : list of float
        Validation loss of every epoch, summed over the validation datasets.
    val_by_dataset : list of list of float
        Validation loss of every epoch for each validation dataset.
    best_epoch : int
        Zero-based epoch of the returned model; -1 if none was selected.
    seconds : float
        Wall-clock training time.
    """

    train_loss: list = field(default_factory=list)
    val_loss: list = field(default_factory=list)
    val_by_dataset: list = field(default_factory=list)
    best_epoch: int = -1
    seconds: float = 0.0


def _triple_topology(ds: GraphDataset):
    """Return ``(triples, oriented triple nodes, tri_pair_idx, tri_pair_mask)`` of ``ds`` as NumPy arrays."""
    tri = np.asarray(ds.triples, dtype=np.int32).reshape(-1, 3)
    index = {tuple(p): k for k, p in enumerate(ds.graph.pairs.tolist())}
    subs = [(0, 1), (0, 2), (1, 2)]
    idx = np.array([[index.get((t[i], t[j]), 0) for i, j in subs] for t in tri.tolist()], np.int32).reshape(
        -1, 3
    )
    msk = np.array(
        [[float((t[i], t[j]) in index) for i, j in subs] for t in tri.tolist()], np.float32
    ).reshape(-1, 3)
    return tri, oriented_triple_nodes(tri), idx, msk


def _graph_arrays(ds: GraphDataset):
    """Return the topology tuple of ``ds`` as JAX arrays.

    The tuple is ``(senders, receivers, pairs, message_mask, triples, triple_nodes,
    tri_pair_idx, tri_pair_mask)``.
    """
    g = ds.graph
    tri, tnodes, idx, msk = _triple_topology(ds)
    return (
        jnp.asarray(g.senders),
        jnp.asarray(g.receivers),
        jnp.asarray(g.pairs),
        jnp.asarray(ds.message_mask),
        jnp.asarray(tri),
        jnp.asarray(tnodes),
        jnp.asarray(idx),
        jnp.asarray(msk),
    )


def _apply(model, batch, topo):
    """Apply ``model`` to one batch dict with its dataset's topology; returns ``(rho1, rho2, rho3)``."""
    senders, receivers, _, mask, _, tnodes, _, _ = topo
    tx = batch["triple_x"] if model.config.triples else None
    return batched_apply(
        model,
        batch["node_x"],
        batch["edge_x"],
        senders,
        receivers,
        mask,
        tx,
        tnodes if model.config.triples else None,
    )


def _loss_fn(model, batch, topo, w_node, w_cons, w_triple):
    """Return ``rdm_loss`` (total, components) of ``model`` on one batch."""
    _, _, pairs, _, tri, _, idx, msk = topo
    rho1, rho2, rho3 = _apply(model, batch, topo)
    return rdm_loss(
        rho1,
        rho2,
        batch["rho1_target"],
        batch["rho2_target"],
        pairs,
        w_node,
        w_cons,
        rho3,
        batch["rho3_target"],
        (tri, idx, msk),
        w_triple,
    )


def make_step(optimizer: optax.GradientTransformation, w_node: float, w_cons: float, w_triple: float = 1.0):
    """Build the jitted training step.

    Parameters
    ----------
    optimizer : optax.GradientTransformation
        Optimiser whose state is passed to the step.
    w_node, w_cons, w_triple : float
        Loss weights, see :func:`gnn_qst.training.losses.rdm_loss`.

    Returns
    -------
    callable
        ``step(model, opt_state, batch, topo) -> (model, opt_state, loss)``, where
        ``batch`` is a dict of feature and target arrays and ``topo`` is the
        topology tuple of the batch's dataset (see ``_graph_arrays``).
    """

    @eqx.filter_jit
    def step(model, opt_state, batch, topo):
        """One optimiser update on one mini-batch; returns the new model, state and loss."""
        (loss, aux), grads = eqx.filter_value_and_grad(_loss_fn, has_aux=True)(
            model, batch, topo, w_node, w_cons, w_triple
        )
        updates, opt_state = optimizer.update(grads, opt_state, eqx.filter(model, eqx.is_array))
        model = eqx.apply_updates(model, updates)
        return model, opt_state, loss

    return step


@eqx.filter_jit
def _eval_batch(model, batch, topo, w_node, w_cons, w_triple):
    """Return the scalar loss of ``model`` on one batch (no gradients)."""
    loss, aux = _loss_fn(model, batch, topo, w_node, w_cons, w_triple)
    return loss


def evaluate_loss(model: QubitGNN, ds: GraphDataset, config: TrainConfig, batch_size: int = 256) -> float:
    """Mean loss of ``model`` on dataset ``ds``.

    Parameters
    ----------
    model : QubitGNN
        The network.
    ds : GraphDataset
        Dataset with targets.
    config : TrainConfig
        Supplies the loss weights.
    batch_size : int, optional
        Samples per evaluation batch.

    Returns
    -------
    float
        Loss averaged over samples (batch losses weighted by batch size); 0 for an
        empty dataset.
    """
    topo = _graph_arrays(ds)
    tot, n = 0.0, 0
    for batch in ds.batches(batch_size):
        b = len(batch["node_x"])
        tot += float(_eval_batch(model, batch, topo, config.w_node, config.w_cons, config.w_triple)) * b
        n += b
    return tot / max(n, 1)


def train(
    model: QubitGNN,
    train_sets: list[GraphDataset],
    val_sets: list[GraphDataset],
    config: TrainConfig = TrainConfig(),
    verbose: bool = True,
) -> tuple[QubitGNN, TrainHistory]:
    """Train ``model`` on one or several graph datasets.

    Parameters
    ----------
    model : QubitGNN
        Initial network.
    train_sets : list of GraphDataset
        Training datasets, any mix of graphs and sizes.
    val_sets : list of GraphDataset
        Validation datasets; the model with the lowest summed loss on them is
        returned.
    config : TrainConfig, optional
        Optimisation settings.
    verbose : bool, optional
        Print one line every ``config.log_every`` epochs and after the last epoch.

    Returns
    -------
    best_model : QubitGNN
        Model after the epoch with the lowest finite validation loss.
    history : TrainHistory
        Per-epoch losses.

    Raises
    ------
    ValueError
        If no training or no validation dataset is given, if a dataset is empty
        or has no pairs, if the model reconstructs triples but a dataset has none,
        or if a validation sample also occurs in a training set on the same graph
        (checked with :func:`gnn_qst.data.dataset.check_disjoint`).
    FloatingPointError
        If no epoch produced a finite validation loss.
    """
    if not train_sets or not val_sets:
        raise ValueError("need at least one training and one validation dataset")
    for d in list(train_sets) + list(val_sets):
        if len(d) == 0:
            raise ValueError(f"empty dataset (L={d.L}, id={d.dataset_id})")
        if d.graph.n_pairs == 0:
            raise ValueError(f"dataset without pairs (L={d.L}); the pair loss is undefined")
        if model.config.triples and len(d.triples) == 0:
            raise ValueError(f"model reconstructs triples but dataset (L={d.L}) has none")
    for v in val_sets:
        for t in train_sets:
            if t.graph == v.graph:
                n = check_disjoint(t, v)
                if n:
                    raise ValueError(
                        f"{n} validation samples (id={v.dataset_id}) also occur in training set "
                        f"(id={t.dataset_id}); generate splits with different seeds"
                    )
    rng = np.random.default_rng(config.seed)
    steps_per_epoch = sum(int(np.ceil(len(d) / config.batch_size)) for d in train_sets)
    schedule = optax.cosine_decay_schedule(config.learning_rate, config.epochs * steps_per_epoch)
    optimizer = optax.chain(
        optax.clip_by_global_norm(config.grad_clip),
        optax.adamw(schedule, weight_decay=config.weight_decay),
    )
    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    step = make_step(optimizer, config.w_node, config.w_cons, config.w_triple)
    graph_arrays = [_graph_arrays(d) for d in train_sets]

    hist = TrainHistory()
    best_val, best_model = np.inf, model
    t0 = time.time()
    for epoch in range(config.epochs):
        # list of (dataset index, sample indices) per mini-batch; arrays are gathered only when used
        jobs = []
        for k, d in enumerate(train_sets):
            perm = rng.permutation(len(d))
            jobs += [(k, perm[i : i + config.batch_size]) for i in range(0, len(d), config.batch_size)]
        order = rng.permutation(len(jobs))
        tot, n = 0.0, 0
        for j in order:
            k, idx = jobs[j]
            d = train_sets[k]
            batch = {
                "node_x": d.node_x[idx],
                "edge_x": d.edge_x[idx],
                "rho1_target": d.rho1_target[idx],
                "rho2_target": d.rho2_target[idx],
                "triple_x": d.triple_x[idx],
                "rho3_target": d.rho3_target[idx],
            }
            model, opt_state, loss = step(model, opt_state, batch, graph_arrays[k])
            b = len(batch["node_x"])
            tot += float(loss) * b
            n += b
        hist.train_loss.append(tot / n)
        vals = [evaluate_loss(model, d, config) for d in val_sets]
        v = float(np.sum(vals))
        hist.val_loss.append(v)
        hist.val_by_dataset.append(vals)
        if np.isfinite(v) and v < best_val:
            best_val, best_model, hist.best_epoch = v, model, epoch
        if verbose and (epoch % config.log_every == 0 or epoch == config.epochs - 1):
            per = " ".join(f"L{d.L}:{x:.4g}" for d, x in zip(val_sets, vals))
            print(
                f"epoch {epoch + 1:4d}/{config.epochs}  train {hist.train_loss[-1]:.4g}  "
                f"val {v:.4g} [{per}]  ({time.time() - t0:.0f}s)",
                flush=True,
            )
    hist.seconds = time.time() - t0
    if hist.best_epoch < 0:
        raise FloatingPointError("no epoch produced a finite validation loss; no model returned")
    return best_model, hist


def predict_all(
    model: QubitGNN, ds: GraphDataset, batch_size: int = 256
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predicted one-, two- and three-qubit RDMs for every sample of ``ds``.

    Only the measured features and the graph are used; the target arrays are not
    read, so experimental data can be passed with placeholder targets.

    Parameters
    ----------
    model : QubitGNN
        The network.
    ds : GraphDataset
        Dataset of N samples on one graph.
    batch_size : int, optional
        Samples per forward pass.

    Returns
    -------
    rho1 : np.ndarray, shape (N, L, 2, 2)
    rho2 : np.ndarray, shape (N, P, 4, 4)
    rho3 : np.ndarray, shape (N, T, 8, 8), with T = 0 for a model without triples
    """
    topo = _graph_arrays(ds)
    f = eqx.filter_jit(_apply)
    out1, out2, out3 = [], [], []
    for batch in ds.batches(batch_size, with_targets=False):
        r1, r2, r3 = f(model, batch, topo)
        out1.append(np.asarray(r1))
        out2.append(np.asarray(r2))
        out3.append(np.asarray(r3))
    return np.concatenate(out1), np.concatenate(out2), np.concatenate(out3)


def predict(model: QubitGNN, ds: GraphDataset, batch_size: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Predicted single-qubit and pair RDMs, as :func:`predict_all` without the triples.

    Returns
    -------
    rho1 : np.ndarray, shape (N, L, 2, 2)
    rho2 : np.ndarray, shape (N, P, 4, 4)
    """
    r1, r2, _ = predict_all(model, ds, batch_size)
    return r1, r2
