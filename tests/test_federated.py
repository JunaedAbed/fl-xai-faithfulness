import json

import numpy as np
import pytest
import torch

from src.client import local_train
from src.data import cached_splits
from src.fl_sim import main, new_model
from src.models import SmallCNN
from src.partition import class_counts, partition
from src.train_central import train_epoch
from tests.fake_plantvillage import make

LABELS = np.repeat(np.arange(10), 700)


@pytest.mark.parametrize("alpha", [None, 0.5, 0.1])
def test_partition_gives_every_photo_to_one_client(alpha):
    clients = partition(LABELS, 5, alpha, seed=1)
    assert np.array_equal(np.sort(np.concatenate(clients)), np.arange(len(LABELS)))
    assert min(map(len, clients)) >= 50
    again = partition(LABELS, 5, alpha, seed=1)
    assert all(np.array_equal(a, b) for a, b in zip(clients, again))


def test_smaller_alpha_is_more_uneven():
    def largest_share(alpha):
        """Average share of a class held by its biggest client; 0.2 is perfectly even."""
        return np.mean([
            (c.max(axis=0) / c.sum(axis=0)).mean()
            for c in (class_counts(LABELS, partition(LABELS, 5, alpha, s)) for s in range(10))
        ])

    assert 0.2 <= largest_share(None) < 0.25 < largest_share(0.5) < largest_share(0.1)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("fl")
    root = make(folder / "input", per_class=60, size=64)
    splits, _ = cached_splits(root, folder / "cache")
    return root, folder, splits


def test_fedprox_term_matches_the_formula(data):
    """One SGD step must equal the plain gradient plus mu * (w - w_global)."""
    split = data[2]["train"].subset(range(16))
    torch.manual_seed(0)
    model, anchor_model = SmallCNN(), SmallCNN()
    anchor = [p.detach().clone() for p in anchor_model.parameters()]
    before = [p.detach().clone() for p in model.parameters()]

    def step(mu):
        with torch.no_grad():
            for p, b in zip(model.parameters(), before):
                p.copy_(b)
        sgd = torch.optim.SGD(model.parameters(), lr=0.1)
        train_epoch(model, split, sgd, 16, torch.Generator().manual_seed(0), mu, anchor)
        return [p.detach().clone() for p in model.parameters()]

    for plain, prox, b, a in zip(step(0.0), step(0.5), before, anchor):
        torch.testing.assert_close(prox, plain - 0.1 * 0.5 * (b - a), atol=1e-5, rtol=1e-4)


def run(data, *extra):
    root, folder, _ = data
    args = ["--data-root", str(root), "--results", str(folder / "results"), "--cache", str(folder / "cache"),
            "--rounds", "2", "--clients", "3", *extra]
    main(args)
    return folder / "results"


def test_flower_matches_fedavg_written_by_hand(data):
    out = run(data, "--alpha", "0.5") / "alpha0.5_fedavg_original_seed0"
    clients = [np.array(c) for c in json.loads((out / "partition.json").read_text())]
    train = data[2]["train"]

    model = new_model(0)
    for r in (1, 2):
        start = {k: v.clone() for k, v in model.state_dict().items()}
        states = []
        for c, idx in enumerate(clients):
            model.load_state_dict(start)
            local_train(model, train.subset(idx), 0.02, c, r, seed=0)
            states.append({k: v.clone() for k, v in model.state_dict().items()})
        shares = [len(idx) / len(train) for idx in clients]
        model.load_state_dict({k: sum(w * s[k] for w, s in zip(shares, states)) for k in start})

    saved = torch.load(out / "models.pt")
    for k, v in model.state_dict().items():
        torch.testing.assert_close(saved["global"][k], v.cpu(), atol=1e-4, rtol=1e-3)
    for mine, flower in zip(states, saved["clients"]):
        for k in mine:
            torch.testing.assert_close(flower[k], mine[k].cpu(), atol=1e-4, rtol=1e-3)

    maps = np.load(out / "heatmaps.npz")
    assert maps["client_maps"].shape == (3, *maps["global_maps"].shape)


def test_fedprox_and_local_runs_finish(data):
    results = run(data, "--alpha", "0.5", "--algorithm", "fedprox", "--mu", "1.0")
    run(data, "--alpha", "0.5", "--algorithm", "local")
    fedavg, fedprox, local = (results / f"alpha0.5_{a}_original_seed0" for a in ("fedavg", "fedprox", "local"))
    assert (fedprox / "partition.json").read_text() == (local / "partition.json").read_text()
    assert not (local / "history.csv").read_text().startswith("round")
    if fedavg.exists():  # the FedProx pull must change the result
        a, b = (torch.load(p / "models.pt")["global"]["head.weight"] for p in (fedavg, fedprox))
        assert not torch.equal(a, b)
