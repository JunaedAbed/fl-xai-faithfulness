"""Turn the saved heatmaps of every run into tables of agreement and accuracy."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.background import leaf_masks
from src.data import cached_splits
from src.explain import grad_cam
from src.metrics import agreement
from src.models import SmallCNN
from src.run_all import BACKGROUNDS, FEDERATED, split_name
from src.train_central import set_seed

SEEN = 10  # a client "has seen" a class if it holds at least this many of its photos


def compare(maps_a, maps_b, masks, keep=None):
    """Mean agreement on leaf cells and on the whole photo, over the images in `keep`."""
    keep = np.ones(len(maps_a), bool) if keep is None else keep
    row = {"images": int(keep.sum())}
    for region, m in (("leaf", masks), ("photo", None)):
        rho, iou = agreement(maps_a[keep], maps_b[keep], None if m is None else m[keep])
        valid = ~np.isnan(rho)
        row[f"spearman_{region}"] = rho[valid].mean() if valid.any() else np.nan
        row[f"iou_{region}"] = iou[valid].mean() if valid.any() else np.nan
        row[f"skipped_{region}"] = int((~valid).sum())
    return row


def analyse(data_root, results="results", cache="cache", seeds=(0, 1, 2)):
    """Return (agreement table, accuracy table). Runs that don't exist yet are left out."""
    results = Path(results)
    folder = lambda name, bg, seed: results / f"{name}_{bg}_seed{seed}"
    tests = {bg: cached_splits(data_root, cache, bg)[0]["test"] for bg in BACKGROUNDS}
    agree, accuracy = [], []

    for bg in BACKGROUNDS:
        central = {}
        for seed in seeds:
            if (folder("central", bg, seed) / "metrics.json").exists():
                central[seed] = np.load(folder("central", bg, seed) / "heatmaps.npz")
                score = json.loads((folder("central", bg, seed) / "metrics.json").read_text())["test"]
                accuracy.append({"background": bg, "split": "all data", "algorithm": "central",
                                 "seed": seed, "model": "global", **score})

        for seed in seeds:
            for alpha, algorithm in FEDERATED:
                split = split_name(alpha)
                run = folder(f"{split}_{algorithm}", bg, seed)
                partner = folder(f"{split}_fedavg", bg, seed)  # client-only has no global model
                if not (run / "metrics.json").exists() or not (partner / "metrics.json").exists():
                    continue
                key = {"background": bg, "split": split, "algorithm": algorithm, "seed": seed}
                info = json.loads((run / "metrics.json").read_text())
                saved = np.load(run / "heatmaps.npz")
                reference = saved if "global_maps" in saved else np.load(partner / "heatmaps.npz")
                assert np.array_equal(saved["test_index"], reference["test_index"])
                idx, labels, maps = saved["test_index"], saved["labels"], reference["global_maps"]
                masks = leaf_masks(tests["removed"].subset(idx))
                counts = np.array(info["client_class_counts"])

                for client, client_maps in enumerate(saved["client_maps"]):
                    seen = counts[client, labels] >= SEEN
                    for classes, keep in (("all", None), ("seen", seen), ("unseen", ~seen)):
                        if keep is None or keep.any():
                            agree.append({**key, "client": client, "classes": classes,
                                          **compare(maps, client_maps, masks, keep)})
                    accuracy.append({**key, "model": f"client {client}", **info["client_test"][client]})

                if "global_test" in info:
                    accuracy.append({**key, "model": "global", **info["global_test"]})
                    # Sanity check: an untrained model should agree far less.
                    set_seed(1000 + seed)
                    photos = tests[bg].subset(idx)
                    untrained = grad_cam(SmallCNN(), photos.images, photos.labels)
                    agree.append({**key, "algorithm": f"{algorithm} vs untrained", "client": -1,
                                  "classes": "all", **compare(maps, untrained, masks)})

        # Reference: two centralised models that differ only in their random seed.
        for a in central:
            for b in central:
                if a < b:
                    masks = leaf_masks(tests["removed"].subset(central[a]["test_index"]))
                    agree.append({"background": bg, "split": "all data", "algorithm": "central pair",
                                  "seed": a * 10 + b, "client": -1, "classes": "all",
                                  **compare(central[a]["maps"], central[b]["maps"], masks)})
    return pd.DataFrame(agree), pd.DataFrame(accuracy)


def over_seeds(table, values, by=("background", "split", "algorithm")):
    """Average over clients within a seed, then give the mean and spread over seeds."""
    per_seed = table.groupby([*by, "seed"])[list(values)].mean().reset_index()
    return per_seed.groupby(list(by))[list(values)].agg(["mean", "std", "count"])
