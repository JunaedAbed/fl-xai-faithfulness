"""Grad-CAM heatmaps through Captum."""

import numpy as np
import torch
import torch.nn.functional as F
from captum.attr import LayerGradCam

from src.data import to_float


def grad_cam(model, images, targets, batch_size=64):
    """Return signed Grad-CAM maps at the conv layer's own resolution, (N, 16, 16).

    `targets` is the class being explained. When two models are compared, pass the
    same targets (the true labels) to both; otherwise the maps answer different
    questions. The ReLU step of Grad-CAM is left to `positive`, because it turns many
    cells into tied zeros, which would distort a rank correlation.
    """
    device = next(model.parameters()).device
    model.eval()
    explainer = LayerGradCam(model, model.last_conv)
    maps = []
    for start in range(0, len(images), batch_size):
        x = to_float(images[start:start + batch_size].to(device))
        y = targets[start:start + batch_size].to(device)
        maps.append(explainer.attribute(x, target=y).detach().squeeze(1).cpu())
    return torch.cat(maps).numpy()


def positive(maps):
    """The usual Grad-CAM ReLU: keep only evidence in favour of the class."""
    return np.maximum(maps, 0)


def for_display(maps, size=128):
    """Upsample and scale each map to [0, 1]. For pictures only, never for metrics."""
    x = torch.from_numpy(positive(maps))[:, None]
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)[:, 0]
    peak = x.amax(dim=(1, 2), keepdim=True).clamp_min(1e-8)
    return (x / peak).numpy()


def overlay(images, maps, strength=0.75):
    """Blend red heat over grey photos: (N, H, W, 3), values in [0, 1]."""
    grey = images.float().mean(dim=1).div(255).numpy()[..., None]
    alpha = strength * for_display(maps, images.shape[-1])[..., None]
    return grey * (1 - alpha) + np.array([0.80, 0.05, 0.05]) * alpha
