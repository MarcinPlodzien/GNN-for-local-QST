"""Train a QubitGNN on one or more saved datasets and save the checkpoint.

The datasets may differ in size and layout; every mini-batch is drawn from a
single dataset. The checkpoint with the lowest validation loss is kept.

Example
-------
    gnn-qst-train --train data/chain_L4_train.npz data/chain_L6_train.npz \
        --val data/chain_L4_val.npz data/chain_L6_val.npz \
        --context attention --triples --epochs 30 --out runs/attention
"""

import argparse
import json
import os

from gnn_qst.data import GraphDataset
from gnn_qst.model import GNNConfig, QubitGNN, count_parameters
from gnn_qst.training import TrainConfig, save_model, train


def main(argv: list[str] | None = None) -> None:
    """Train across input graphs and save the best validation checkpoint and history."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", nargs="+", required=True, help="training dataset files")
    p.add_argument("--val", nargs="+", required=True, help="validation dataset files")
    p.add_argument(
        "--context",
        default="attention",
        choices=["attention", "sparse", "graph", "device", "local"],
        help="message weights: learned (attention, sparse), uniform (graph), device couplings "
        "only (device, needs the layout), or none (local control)",
    )
    p.add_argument("--triples", action="store_true", help="also reconstruct three-qubit RDMs")
    p.add_argument("--hidden", type=int, default=64, help="dimension of the learned vectors")
    p.add_argument("--layers", type=int, default=3, help="message-passing rounds (0 = no message passing)")
    p.add_argument("--mlp-depth", type=int, default=2, help="affine layers per perceptron")
    p.add_argument("--heads", type=int, default=4, help="attention heads")
    p.add_argument("--top-m", type=int, default=2, help="senders kept per qubit in the sparse variant")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--w-node", type=float, default=1.0, help="weight of the single-qubit loss")
    p.add_argument("--w-triple", type=float, default=1.0, help="weight of the three-qubit loss")
    p.add_argument("--w-cons", type=float, default=0.1, help="weight of the marginal-consistency loss")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True, help="checkpoint directory")
    a = p.parse_args(argv)

    train_sets = [GraphDataset.load(f) for f in a.train]
    val_sets = [GraphDataset.load(f) for f in a.val]
    model = QubitGNN(
        GNNConfig(
            hidden=a.hidden,
            n_layers=a.layers,
            mlp_depth=a.mlp_depth,
            seed=a.seed,
            context=a.context,
            n_heads=a.heads,
            top_m=a.top_m,
            triples=a.triples,
        )
    )
    print(f"{count_parameters(model)} parameters")
    cfg = TrainConfig(
        epochs=a.epochs,
        batch_size=a.batch,
        learning_rate=a.lr,
        weight_decay=a.weight_decay,
        w_node=a.w_node,
        w_cons=a.w_cons,
        w_triple=a.w_triple,
        seed=a.seed,
    )
    model, hist = train(model, train_sets, val_sets, cfg)
    save_model(
        a.out,
        model,
        {
            "train": cfg.to_dict(),
            "best_epoch": hist.best_epoch,
            "train_files": a.train,
            "val_files": a.val,
            "train_ids": [d.dataset_id for d in train_sets],
        },
    )
    with open(os.path.join(a.out, "history.json"), "w") as f:
        json.dump({"train_loss": hist.train_loss, "val_loss": hist.val_loss, "seconds": hist.seconds}, f)
    print(f"saved {a.out} (best epoch {hist.best_epoch + 1})")


if __name__ == "__main__":
    main()
