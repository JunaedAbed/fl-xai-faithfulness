import numpy as np
import pytest
import torch

from src.background import background_only_accuracy, heat_on_leaf, leaf_masks
from src.data import CLASSES, batches, explanation_indices, leaf_group, load_splits, to_float
from src.explain import for_display, grad_cam, overlay
from src.models import SmallCNN
from src.train_central import save_run, scores, train_model
from tests.fake_plantvillage import make


@pytest.fixture(scope="session")
def root(tmp_path_factory):
    return make(tmp_path_factory.mktemp("input"))


@pytest.fixture(scope="session")
def splits(root):
    return load_splits(root, size=64)


@pytest.fixture(scope="session")
def removed(root):
    return load_splits(root, size=64, background="removed")


@pytest.fixture(scope="session")
def trained(splits):
    return train_model(splits, epochs=6, lr=0.02, batch_size=32, seed=0, log=lambda _: None)


def test_leaf_group_uses_photo_number():
    a, b, c = (leaf_group(f"color/T/ab12___RS_HL {n}.JPG") for n in (1230, 1239, 1240))
    assert a == b != c
    # Digits inside the source name are not the photo number.
    assert leaf_group("color/T/ab___AB2 Leaf 57.JPG") != leaf_group("color/T/ab___AB2 Leaf 81.JPG")
    # A rotated copy stays with its original, and an unknown name is not grouped.
    assert leaf_group("color/T/ff___RS_HL 1230_new30degFlipLR.JPG") == a
    assert leaf_group("color/T/photo1.jpg") != leaf_group("color/T/photo2.jpg")


def test_splits_cover_classes_and_never_share_a_leaf_group(splits):
    groups = {name: {leaf_group(p) for p in s.paths} for name, s in splits.items()}
    assert not groups["train"] & groups["test"]
    assert not groups["train"] & groups["val"]
    assert not groups["val"] & groups["test"]
    for split in splits.values():
        assert set(split.labels.tolist()) == set(range(len(CLASSES)))


def test_class_cap(tmp_path):
    small = load_splits(make(tmp_path, per_class=120), size=32, max_per_class=100)
    assert sum(len(s) for s in small.values()) == 100 * len(CLASSES)


def test_unshuffled_batches_keep_order_and_values(splits):
    x, y = next(batches(splits["test"], 8, "cpu"))
    assert torch.equal(x, to_float(splits["test"].images[:8]))
    assert torch.equal(y, splits["test"].labels[:8])


def test_explanation_set_is_fixed_and_balanced(splits):
    labels = splits["test"].labels
    a, b = (explanation_indices(labels, per_class=5) for _ in range(2))
    assert np.array_equal(a, b)
    assert np.bincount(labels[a]).tolist() == [5] * len(CLASSES)


def test_grad_cam_matches_the_formula():
    """Captum's result against Grad-CAM written out by hand."""
    torch.manual_seed(0)
    model = SmallCNN().eval()
    images = torch.randint(0, 256, (4, 3, 128, 128), dtype=torch.uint8)
    targets = torch.tensor([0, 3, 3, 9])

    features = model.last_conv(model.stem(to_float(images)))
    logits = model.head(model.pool(features).flatten(1))
    score = logits[torch.arange(4), targets].sum()
    grads = torch.autograd.grad(score, features)[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    by_hand = (weights * features).sum(1).detach().numpy()

    maps = grad_cam(model, images, targets)
    assert maps.shape == (4, 16, 16)
    np.testing.assert_allclose(maps, by_hand, atol=1e-7)
    shown = for_display(maps)
    assert shown.shape == (4, 128, 128) and shown.min() >= 0 and shown.max() <= 1


def test_training_learns_and_repeats(splits, trained):
    model, history = trained
    assert scores(model, splits["test"])["accuracy"] > 0.8
    _, again = train_model(splits, epochs=1, lr=0.02, batch_size=32, seed=0, log=lambda _: None)
    _, other = train_model(splits, epochs=1, lr=0.02, batch_size=32, seed=1, log=lambda _: None)
    assert again[0]["train_loss"] != other[0]["train_loss"]
    _, repeat = train_model(splits, epochs=1, lr=0.02, batch_size=32, seed=0, log=lambda _: None)
    assert again == repeat


def test_both_backgrounds_use_the_same_photos(splits, removed):
    for name in splits:
        assert splits[name].paths == removed[name].paths
        assert torch.equal(splits[name].labels, removed[name].labels)
    corner = lambda split: split.images[:, :, 0, 0].float().mean()
    assert corner(removed["test"]) < 5 < 100 < corner(splits["test"])


def test_overlay_shows_photo_where_there_is_no_heat():
    images = torch.full((1, 3, 32, 32), 128, dtype=torch.uint8)
    maps = np.zeros((1, 16, 16), dtype=np.float32)
    maps[0, :4, :4] = 1
    out = overlay(images, maps)[0]
    np.testing.assert_allclose(out[-1, -1], 128 / 255, atol=1e-6)
    assert out[0, 0, 0] > out[0, 0, 1] + 0.3  # red where the heat is


def test_background_checks(splits, removed, trained):
    test = splits["test"]
    masks = leaf_masks(removed["test"], grid=8)
    on_leaf, area = heat_on_leaf(grad_cam(trained[0], test.images, test.labels), masks)
    assert 0.2 < area.mean() < 0.5
    assert np.nanmean(on_leaf) > area.mean()  # the spots are on the leaf
    # The fake backgrounds carry no class information, so this must stay near chance.
    assert background_only_accuracy(splits["train"], test) < 0.3


def test_heat_on_leaf_by_hand():
    maps = np.array([[[3.0, 1.0], [-5.0, 0.0]], [[-1.0, -1.0], [-1.0, -1.0]]])
    masks = np.array([[[1.0, 0.0], [1.0, 0.0]]] * 2)
    on_leaf, area = heat_on_leaf(maps, masks)
    assert on_leaf[0] == 0.75 and np.isnan(on_leaf[1])
    assert area.tolist() == [0.5, 0.5]


def test_save_run_writes_every_output(tmp_path, splits, trained):
    model, history = trained
    save_run(tmp_path, model, history, splits, {"seed": 0})
    assert {p.name for p in tmp_path.iterdir()} == {
        "model.pt", "history.csv", "confusion.csv", "split.json", "heatmaps.npz", "metrics.json"}
    maps = np.load(tmp_path / "heatmaps.npz")
    assert len(maps["maps"]) == len(maps["test_index"]) == len(maps["labels"])
