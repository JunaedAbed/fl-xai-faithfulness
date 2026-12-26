"""How much do two models' heatmaps agree?"""

import numpy as np
from scipy.stats import rankdata


def spearman(a, b):
    """Rank correlation of two lists of cells: 1 = same order, 0 = unrelated, -1 = reversed.

    Ranks are used because two models can produce heat on very different scales.
    Returns NaN if either map is completely flat, since it then has no order.
    """
    a, b = rankdata(a), rankdata(b)
    a, b = a - a.mean(), b - b.mean()
    size = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / size) if size > 0 else np.nan


def top_k_iou(a, b, share=0.2):
    """Overlap of the hottest 20% of cells: shared cells / cells in either set.

    Two unrelated maps score about 0.11, not 0, because some overlap happens by chance.
    """
    k = max(1, round(share * len(a)))
    top_a, top_b = (set(np.argsort(-m, kind="stable")[:k].tolist()) for m in (a, b))
    return len(top_a & top_b) / len(top_a | top_b)


def agreement(maps_a, maps_b, masks=None, min_cells=20):
    """Compare two sets of maps image by image: (Spearman values, IoU values).

    With `masks` (the share of each cell that is leaf), only cells that are at least half
    leaf are compared. Images with fewer than `min_cells` such cells become NaN.
    """
    rho, iou = [], []
    for i, (a, b) in enumerate(zip(maps_a, maps_b)):
        keep = np.ones(a.shape, bool) if masks is None else masks[i] >= 0.5
        if keep.sum() < min_cells:
            rho.append(np.nan)
            iou.append(np.nan)
            continue
        rho.append(spearman(a[keep], b[keep]))
        # A flat map has no hottest cells, so its overlap would be meaningless.
        iou.append(np.nan if np.isnan(rho[-1]) else top_k_iou(a[keep], b[keep]))
    return np.array(rho), np.array(iou)
