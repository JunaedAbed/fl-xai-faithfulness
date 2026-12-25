"""Does the model use the leaf, or the photo background?

PlantVillage photos of one class often share a background, so a model can score well
without looking at the disease. The dataset also ships 'segmented' copies with the
background painted black, which gives us leaf masks.
"""

import numpy as np
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier

from src.data import Split
from src.explain import positive


def leaf_masks(removed, grid=16, threshold=20):
    """Share of each heatmap cell that is leaf: (N, grid, grid), values in [0, 1].

    `removed` is a split loaded with background="removed", where non-leaf is black.
    """
    is_leaf = (removed.images.amax(dim=1, keepdim=True) > threshold).float()
    return F.adaptive_avg_pool2d(is_leaf, grid)[:, 0].numpy()


def heat_on_leaf(maps, masks):
    """For each image: (share of positive heat on the leaf, share of the area that is leaf).

    Equal shares mean the heatmap ignores the leaf. Heat above area means it prefers it.
    Images with no positive heat are NaN.
    """
    heat = positive(maps)
    total = heat.sum(axis=(1, 2))
    on_leaf = np.divide(
        (heat * masks).sum(axis=(1, 2)), total, out=np.full(len(heat), np.nan), where=total > 0
    )
    return on_leaf, masks.mean(axis=(1, 2))


def background_pixels(split: Split):
    """Eight pixels per photo: the four corners and the middle of each edge."""
    n = split.images.shape[-1] - 1
    m = n // 2
    points = [(0, 0), (0, m), (0, n), (m, 0), (m, n), (n, 0), (n, m), (n, n)]
    return np.stack([split.images[:, :, r, c].numpy() for r, c in points], 1).reshape(len(split), -1)


def background_only_accuracy(train, test, seed=0):
    """Accuracy of a classifier that sees only those eight pixels. Chance is about 10%."""
    forest = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    forest.fit(background_pixels(train), train.labels.numpy())
    return float(forest.score(background_pixels(test), test.labels.numpy()))
