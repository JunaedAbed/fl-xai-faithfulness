"""Run one federated experiment, or the client-only baseline for the same split.

    python -m src.fl_sim --data-root /kaggle/input --alpha 0.1 --algorithm fedprox

Algorithms: fedavg, fedprox, and local (each client trains alone, nothing is averaged).
"""

import argparse
import csv
import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
from flwr.app import ArrayRecord, ConfigRecord, MetricRecord
from flwr.serverapp import ServerApp
from flwr.serverapp.strategy import FedAvg, FedProx
from flwr.simulation import run_simulation

from src.client import app as client_app
from src.client import local_train
from src.data import cached_splits, explanation_indices
from src.explain import grad_cam
from src.models import SmallCNN
from src.partition import class_counts, partition
from src.train_central import scores, set_seed

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def new_model(seed):
    """The starting weights. Every algorithm with the same seed starts from the same model."""
    set_seed(seed)
    return SmallCNN().to(DEVICE)


def load_model(state):
    model = SmallCNN()
    model.load_state_dict(state)
    return model.to(DEVICE)


def keep_client_models(strategy_class):
    """Extend a Flower strategy to remember each client's weights from the latest round.

    Averaging normally throws the client models away, but they are what we want to explain.
    """

    class Keeping(strategy_class):
        client_states = {}

        def aggregate_train(self, server_round, replies):
            replies = [r for r in replies if not r.has_error()]
            # Replies arrive in any order. Sorting them makes the average repeatable.
            replies.sort(key=lambda r: r.content["metrics"]["client"])
            self.client_states = {
                int(r.content["metrics"]["client"]): r.content["arrays"].to_torch_state_dict()
                for r in replies
            }
            return super().aggregate_train(server_round, replies)

    return Keeping


def run_federated(splits, image_dir, partition_file, args):
    """Train with Flower. Returns (global weights, list of client weights, history)."""
    n = args.clients
    everyone = dict(fraction_train=1.0, min_train_nodes=n, min_available_nodes=n,
                    fraction_evaluate=0.0, min_evaluate_nodes=0)
    if args.algorithm == "fedprox":
        strategy = keep_client_models(FedProx)(**everyone, proximal_mu=args.mu)
    else:
        strategy = keep_client_models(FedAvg)(**everyone)

    history, output = [], {}

    def evaluate(server_round, arrays):
        """The server scores the global model on the validation set after every round."""
        val = scores(load_model(arrays.to_torch_state_dict()), splits["val"])
        history.append({"round": server_round, "val_accuracy": val["accuracy"],
                        "val_macro_f1": val["macro_f1"]})
        print(f"round {server_round:2d}  val acc {val['accuracy']:.3f}  val F1 {val['macro_f1']:.3f}",
              flush=True)
        return MetricRecord(val)

    logging.getLogger("flwr").setLevel(logging.WARNING)  # keep errors, hide progress chatter
    server_app = ServerApp()

    @server_app.main()
    def main(grid, context):
        start = {k: v.cpu() for k, v in new_model(args.seed).state_dict().items()}
        config = ConfigRecord({
            "lr": args.lr, "local-epochs": args.local_epochs,
            "seed": args.seed, "image-dir": str(Path(image_dir).resolve()),
            "partition-file": str(Path(partition_file).resolve()),
        })
        result = strategy.start(grid=grid, initial_arrays=ArrayRecord(start),
                                num_rounds=args.rounds, train_config=config, evaluate_fn=evaluate)
        output["global"] = result.arrays.to_torch_state_dict()

    gpu_share = 0.5 if DEVICE == "cuda" else 0.0
    run_simulation(server_app, client_app, num_supernodes=n,
                   backend_config={"client_resources": {"num_cpus": 1, "num_gpus": gpu_share}})
    if "global" not in output or len(strategy.client_states) != n or len(history) != args.rounds + 1:
        raise RuntimeError("The Flower simulation did not finish; see the log above.")
    return output["global"], [strategy.client_states[i] for i in range(n)], history


def run_local(splits, clients, args):
    """Client-only baseline: the same local training, but the models are never averaged."""
    states, history = [], []
    for client, idx in enumerate(clients):
        model, split = new_model(args.seed), splits["train"].subset(idx)
        for r in range(1, args.rounds + 1):
            local_train(model, split, args.lr, client, r, args.seed, epochs=args.local_epochs)
        val = scores(model, splits["val"])
        history.append({"client": client, "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        print(f"client {client}  {len(idx):5d} photos  val acc {val['accuracy']:.3f}", flush=True)
        states.append({k: v.cpu() for k, v in model.state_dict().items()})
    return states, history


def save_run(out, splits, clients, global_state, client_states, history, args, seconds):
    """Score every model on the test set and save their heatmaps for the same photos."""
    test = splits["test"]
    idx = explanation_indices(test.labels)
    chosen = test.subset(idx)

    def explain(state):
        return grad_cam(load_model(state), chosen.images, chosen.labels)

    arrays = {"test_index": idx, "labels": chosen.labels.numpy(),
              "client_maps": np.stack([explain(s) for s in client_states])}
    summary = {
        "config": vars(args), "seconds": round(seconds),
        "client_class_counts": class_counts(splits["train"].labels, clients).tolist(),
        "client_test": [scores(load_model(s), test) for s in client_states],
    }
    if global_state is not None:
        arrays["global_maps"] = explain(global_state)
        summary["global_test"] = scores(load_model(global_state), test)

    np.savez_compressed(out / "heatmaps.npz", **arrays)
    torch.save({"global": global_state, "clients": client_states}, out / "models.pt")
    with open(out / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    # Written last: if this file exists, the run is complete.
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return summary


def run_name(args):
    split = "iid" if args.alpha is None else f"alpha{args.alpha:g}"
    return f"{split}_{args.algorithm}_{args.background}_seed{args.seed}"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--algorithm", choices=["fedavg", "fedprox", "local"], default="fedavg")
    p.add_argument("--alpha", type=float, default=None, help="Dirichlet alpha; leave out for IID")
    p.add_argument("--background", choices=["original", "removed"], default="original")
    p.add_argument("--seed", type=int, default=0, help="starting weights, client split and batch order")
    p.add_argument("--clients", type=int, default=5)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--local-epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--mu", type=float, default=0.1, help="FedProx strength; used only by fedprox")
    p.add_argument("--results", default="results")
    p.add_argument("--cache", default="cache")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.results) / run_name(args)
    out.mkdir(parents=True, exist_ok=True)
    splits, image_dir = cached_splits(args.data_root, args.cache, args.background)
    clients = partition(splits["train"].labels, args.clients, args.alpha, args.seed)
    partition_file = out / "partition.json"
    partition_file.write_text(json.dumps([idx.tolist() for idx in clients]))
    print(run_name(args), "| photos per client:", [len(idx) for idx in clients], flush=True)

    start = time.time()
    if args.algorithm == "local":
        global_state = None
        client_states, history = run_local(splits, clients, args)
    else:
        global_state, client_states, history = run_federated(splits, image_dir, partition_file, args)
    summary = save_run(out, splits, clients, global_state, client_states, history, args, time.time() - start)

    if global_state is not None:
        print("global model, test:", summary["global_test"])
    print("client models, test accuracy:", [round(s["accuracy"], 3) for s in summary["client_test"]])
    print(f"finished in {summary['seconds']} s -> {out}")


if __name__ == "__main__":
    main()
