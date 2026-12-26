import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import spearmanr

from src.analyse import analyse, over_seeds
from src.data import cached_splits, explanation_indices
from src.metrics import agreement, spearman, top_k_iou
from src.run_all import BACKGROUNDS, FEDERATED, all_jobs, finished, split_name
from tests.fake_plantvillage import make

rng = np.random.default_rng(0)


def test_spearman_matches_scipy_and_ignores_scale():
    a, b = rng.normal(size=(2, 256))
    b = b + a
    a[:20] = 0  # ties
    assert spearman(a, b) == pytest.approx(spearmanr(a, b).statistic)
    assert spearman(a, np.exp(a) * 50) == pytest.approx(1)
    assert spearman(a, -a) == pytest.approx(-1)
    assert np.isnan(spearman(a, np.zeros(256)))


def test_top_k_iou():
    a = np.arange(100.0)
    assert top_k_iou(a, a * 3 + 1) == 1
    assert top_k_iou(a, -a) == 0
    # 20 hottest cells each, 10 shared: 10 / 30.
    b = a.copy()
    b[80:90] = -1
    b[:10] = 200
    assert top_k_iou(a, b) == pytest.approx(1 / 3)
    chance = np.mean([top_k_iou(*rng.normal(size=(2, 256))) for _ in range(500)])
    assert chance == pytest.approx(0.11, abs=0.01)


def test_agreement_can_look_at_the_leaf_only():
    a, b = rng.normal(size=(2, 1, 16, 16))
    mask = np.zeros((1, 16, 16))
    mask[:, 4:12, 4:12] = 1
    b[mask == 1] = a[mask == 1]  # same on the leaf, unrelated elsewhere
    assert agreement(a, b, mask)[0][0] == pytest.approx(1)
    assert agreement(a, b)[0][0] < 0.6
    assert np.isnan(agreement(a, b, np.zeros((1, 16, 16)))[0][0])


def test_job_list(tmp_path):
    jobs = all_jobs([0, 1, 2], tmp_path)
    assert len(jobs) == len({folder for folder, _ in jobs}) == 48
    trained_together = [c for _, c in jobs if "fedavg" in c or "fedprox" in c]
    assert len(trained_together) == 24
    (tmp_path / "metrics.json").write_text(json.dumps({"config": {"rounds": 20}}))
    assert finished(tmp_path, 20) and not finished(tmp_path, 5)


def test_analyse_on_made_up_heatmaps(tmp_path):
    """Client maps are the global map plus noise, so the right answer is known."""
    root = make(tmp_path / "in", per_class=60, size=64)
    splits, _ = cached_splits(root, tmp_path / "cache")
    labels = splits["test"].labels.numpy()
    idx = explanation_indices(labels)
    noise = {"fedavg": 0.2, "fedprox": 0.05, "local": 2.0}
    score = {"accuracy": 0.5, "macro_f1": 0.5}
    counts = np.full((5, 10), 30)
    counts[0, 3] = 0  # client 0 never saw class 3
    for seed in (0, 1):
        for bg in BACKGROUNDS:
            shared = rng.normal(size=(len(idx), 16, 16))
            names = [("central", None, "central")] + [(split_name(a), a, alg) for a, alg in FEDERATED]
            for split, _, alg in names:
                name = "central" if alg == "central" else f"{split}_{alg}"
                out = tmp_path / "results" / f"{name}_{bg}_seed{seed}"
                out.mkdir(parents=True)
                arrays = {"test_index": idx, "labels": labels[idx]}
                info = {"test": score, "client_class_counts": counts.tolist(), "client_test": [score] * 5}
                if alg == "central":
                    arrays["maps"] = shared
                else:
                    arrays["client_maps"] = shared + noise[alg] * rng.normal(size=(5, *shared.shape))
                    if alg != "local":
                        arrays["global_maps"] = shared
                        info["global_test"] = score
                np.savez(out / "heatmaps.npz", **arrays)
                (out / "metrics.json").write_text(json.dumps(info))

    agree, accuracy = analyse(root, tmp_path / "results", tmp_path / "cache", seeds=(0, 1, 2))
    table = over_seeds(agree[agree.classes == "all"], ["spearman_leaf"])["spearman_leaf"]["mean"]
    prox, avg, local, untrained = (
        table["original", "alpha0.1", a] for a in ("fedprox", "fedavg", "local", "fedavg vs untrained"))
    assert prox > avg > local > abs(untrained)
    unseen = agree[(agree.classes == "unseen") & (agree.algorithm == "fedavg")]
    assert set(unseen.client) == {0} and set(unseen.images) == {int((labels[idx] == 3).sum())}
    assert (agree.algorithm == "central pair").sum() == 2  # one pair of seeds per background
    assert isinstance(accuracy, pd.DataFrame) and len(accuracy) == 2 * 2 * (1 + 7 * 5 + 4)
