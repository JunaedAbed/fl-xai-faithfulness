"""Train the centralised baseline: one model that sees all the training data.

    python -m src.train_central --data-root /kaggle/input --out results/central_original_seed0
"""

import argparse
import copy
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, f1_score

from src.data import CLASSES, batches, cached_splits, explanation_indices, save_split_manifest
from src.explain import grad_cam
from src.models import SmallCNN


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every GPU
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_epoch(model, split, optimizer, batch_size, rng, mu=0.0, anchor=None):
    """One pass over the data. Returns the mean cross-entropy loss.

    With mu > 0, FedProx's term (mu / 2) * ||w - anchor||^2 is added to the loss. It
    pulls the weights back towards `anchor`, the global model this client started from.
    """
    device = next(model.parameters()).device
    model.train()
    total = 0.0
    for x, y in batches(split, batch_size, device, rng):
        loss = objective = F.cross_entropy(model(x), y)
        if mu > 0:
            distance = sum(((w - g) ** 2).sum() for w, g in zip(model.parameters(), anchor))
            objective = loss + mu / 2 * distance
        optimizer.zero_grad()
        objective.backward()
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(split)


@torch.no_grad()
def predict(model, split, batch_size=256):
    device = next(model.parameters()).device
    model.eval()
    return torch.cat([model(x).argmax(1).cpu() for x, _ in batches(split, batch_size, device)]).numpy()


def scores(model, split):
    y, pred = split.labels.numpy(), predict(model, split)
    return {
        "accuracy": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=range(len(CLASSES)), zero_division=0)),
    }


def train_model(splits, epochs=20, lr=0.02, batch_size=64, seed=0, device=None, log=print):
    """Train, and return the model from the epoch with the best validation macro-F1."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    model = SmallCNN(len(CLASSES)).to(device)
    # Plain SGD with momentum, because the federated clients will use it too.
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    rng = torch.Generator().manual_seed(seed)

    history, best_f1, best_state = [], -1.0, None
    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, splits["train"], optimizer, batch_size, rng)
        scheduler.step()
        val = scores(model, splits["val"])
        history.append({"epoch": epoch, "train_loss": loss,
                        "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"]})
        log(f"epoch {epoch:2d}  loss {loss:.3f}  val acc {val['accuracy']:.3f}  val F1 {val['macro_f1']:.3f}")
        if val["macro_f1"] > best_f1:
            best_f1, best_state = val["macro_f1"], copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, history


def save_run(out, model, history, splits, config):
    """Write everything later stages need, and return the test scores."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    test = splits["test"]
    result = scores(model, test)

    torch.save(model.state_dict(), out / "model.pt")
    with open(out / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=history[0])
        writer.writeheader()
        writer.writerows(history)
    np.savetxt(out / "confusion.csv", fmt="%d", delimiter=",",
               X=confusion_matrix(test.labels.numpy(), predict(model, test), labels=range(len(CLASSES))))
    save_split_manifest(splits, out / "split.json")

    idx = explanation_indices(test.labels)
    chosen = test.subset(idx)
    np.savez_compressed(out / "heatmaps.npz", test_index=idx, labels=chosen.labels.numpy(),
                        maps=grad_cam(model, chosen.images, chosen.labels))
    sizes = {name: len(split) for name, split in splits.items()}
    summary = {"config": config, "split_sizes": sizes, "test": result}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", required=True)
    p.add_argument("--out", default="results/central_original_seed0")
    p.add_argument("--background", choices=["original", "removed"], default="original")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-per-class", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0, help="model initialisation and batch order")
    p.add_argument("--split-seed", type=int, default=0, help="keep fixed so every run shares a test set")
    p.add_argument("--cache", default="cache")
    args = p.parse_args()

    splits, _ = cached_splits(args.data_root, args.cache, args.background,
                              max_per_class=args.max_per_class, seed=args.split_seed)
    print({name: len(split) for name, split in splits.items()})
    model, history = train_model(splits, args.epochs, args.lr, args.batch_size, args.seed)
    print("test", save_run(args.out, model, history, splits, vars(args)))


if __name__ == "__main__":
    main()
