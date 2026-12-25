"""Write a tiny fake dataset with PlantVillage's folder layout and file names.

Each class has its own spot colour on a green leaf, so a working pipeline can learn it.
It checks the code only. Its scores say nothing about the real dataset.
"""

import colorsys
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

from src.data import CLASSES


def make(root, per_class=60, size=96, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    base = Path(root) / "plantvillage-dataset" / "plantvillage dataset"
    for label, name in enumerate(CLASSES):
        for kind in ("color", "segmented"):
            (base / kind / name).mkdir(parents=True)
        spot = np.array(colorsys.hsv_to_rgb(label / len(CLASSES), 1, 1)) * 255
        for i in range(per_class):
            leaf = ((xx - size / 2) / (size * 0.38)) ** 2 + ((yy - size / 2) / (size * 0.3)) ** 2 < 1
            img = np.full((size, size, 3), 150.0)
            img[leaf] = (60, 130, 50)
            for _ in range(4):
                cx, cy = rng.uniform(0.35, 0.65, 2) * size
                img[(xx - cx) ** 2 + (yy - cy) ** 2 < (size * 0.06) ** 2] = spot
            img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255)
            stem = f"{uuid.UUID(bytes=rng.bytes(16))}___RS_Fake {1000 + i}"
            Image.fromarray(img.astype(np.uint8)).save(base / "color" / name / f"{stem}.JPG")
            Image.fromarray((img * leaf[..., None]).astype(np.uint8)).save(
                base / "segmented" / name / f"{stem}_final_masked.jpg")
    return root
