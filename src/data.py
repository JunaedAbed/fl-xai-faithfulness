"""Load a PlantVillage subset and split it into train / val / test."""

import json
import os
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

# All ten tomato classes. Using a single crop means the model cannot score well
# just by recognising the plant species: it has to separate the diseases.
CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]
SHORT_NAMES = [
    "Bacterial spot", "Early blight", "Late blight", "Leaf mold", "Septoria",
    "Spider mites", "Target spot", "Yellow curl virus", "Mosaic virus", "Healthy",
]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass
class Split:
    """Images as one uint8 tensor (N, 3, H, W), with labels and colour-photo paths.

    `paths` always names the original colour photo, even when `images` holds the copies
    with the background removed. That makes it a stable id for matching the two.
    """

    images: torch.Tensor
    labels: torch.Tensor
    paths: list

    def __len__(self):
        return len(self.labels)

    def subset(self, idx):
        idx = torch.as_tensor(idx, dtype=torch.long)
        return Split(self.images[idx], self.labels[idx], [self.paths[i] for i in idx.tolist()])


def find_color_dir(root, max_depth=6):
    """Find the folder of colour images, wherever Kaggle mounted the dataset.

    Class folders hold thousands of files, so the search never goes inside them.
    """
    queue = [(Path(root), 0)]
    while queue:
        folder, depth = queue.pop(0)
        children = [Path(e.path) for e in os.scandir(folder) if e.is_dir()]
        if folder.name == "color" and CLASSES[0] in {c.name for c in children}:
            return folder
        if depth < max_depth:
            queue += [(c, depth + 1) for c in sorted(children) if "___" not in c.name]
    raise FileNotFoundError(
        f"No 'color' folder with '{CLASSES[0]}' under {root}. "
        "Add the Kaggle dataset abdallahalidev/plantvillage-dataset to the notebook."
    )


def leaf_group(path, block=10):
    """Name the group of photos that `path` was probably taken with.

    PlantVillage has several photos of the same leaf. A file is named like
    '<uuid>___RS_HL 1234.JPG', where 1234 is a running photo number, so photos of
    one leaf should have close numbers. Photos whose numbers fall in the same block
    of ten form one group. This is an approximation of the true leaf ids.
    """
    path = Path(path)
    source = path.stem.split("___", 1)
    # Prefer a number after a space, because a source name can hold digits itself:
    # in 'AB2 Leaf 57' the photo number is 57, not 2.
    match = None
    if len(source) == 2:
        match = re.match(r"(.*?\s)(\d+)", source[1]) or re.match(r"(.*?)(\d+)", source[1])
    if match is None:
        return f"{path.parent.name}/{path.stem}"  # unknown pattern: a group of its own
    return f"{path.parent.name}/{match[1].strip()}/{int(match[2]) // block}"


def segmented_copies(class_dir):
    """Map each colour photo's stem to its copy with the background painted black."""
    folder = Path(class_dir).parent.parent / "segmented" / Path(class_dir).name
    if not folder.is_dir():
        raise FileNotFoundError(f"No segmented images at {folder}")
    return {f.stem.removesuffix("_final_masked"): f for f in folder.iterdir()}


def split_paths(color_dir, max_per_class=1000, fractions=(0.70, 0.15, 0.15), seed=0):
    """Split every class into train / val / test without breaking up a leaf group."""
    rng = np.random.default_rng(seed)
    splits = {"train": [], "val": [], "test": []}
    for label, name in enumerate(CLASSES):
        has_copy = segmented_copies(Path(color_dir) / name)
        groups = defaultdict(list)
        for path in sorted((Path(color_dir) / name).iterdir()):
            # Skip a photo with no segmented copy, so both versions hold the same images.
            if path.suffix.lower() in IMAGE_SUFFIXES and path.stem in has_copy:
                groups[leaf_group(path)].append(path)
        keys = sorted(groups)
        rng.shuffle(keys)

        # Take whole groups until the class reaches its cap.
        chosen, total = [], 0
        for key in keys:
            if total >= max_per_class:
                break
            chosen.append(groups[key])
            total += len(groups[key])

        # Fill test first, then val; everything left is training data.
        targets = {"test": fractions[2] * total, "val": fractions[1] * total}
        counts = {"test": 0, "val": 0}
        for group in chosen:
            part = next((p for p in ("test", "val") if counts[p] < targets[p]), "train")
            if part != "train":
                counts[part] += len(group)
            splits[part] += [(path, label) for path in group]
    return splits


def read_image(path, size=128):
    with Image.open(path) as img:
        img = img.convert("RGB").resize((size, size), Image.BILINEAR)
        return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def load_images(items, size=128, background="original", workers=8):
    """Decode every image once and keep it in memory, so epochs are fast."""
    files = [path for path, _ in items]
    if background == "removed":
        copies = {folder: segmented_copies(folder) for folder in {path.parent for path in files}}
        files = [copies[path.parent][path.stem] for path in files]
    with ThreadPoolExecutor(workers) as pool:
        arrays = list(pool.map(lambda file: read_image(file, size), files))
    return Split(
        images=torch.from_numpy(np.stack(arrays)),
        labels=torch.tensor([label for _, label in items]),
        paths=[str(path) for path, _ in items],
    )


def load_splits(data_root, size=128, max_per_class=1000, seed=0, background="original"):
    """Load train / val / test. The same photos land in the same split for both backgrounds."""
    paths = split_paths(find_color_dir(data_root), max_per_class, seed=seed)
    return {name: load_images(items, size, background) for name, items in paths.items()}


def cached_splits(data_root, cache_dir="cache", background="original", size=128,
                  max_per_class=1000, seed=0):
    """Decode the photos once, save them as arrays, and return the splits and their folder.

    Every simulated client runs in its own process. Reading these arrays is much faster
    than decoding thousands of JPEGs in each one.
    """
    folder = Path(cache_dir) / f"{background}_{size}px_{max_per_class}max_split{seed}"
    done = folder / "paths.json"  # written last, so an interrupted save is never reused
    if not done.exists():
        folder.mkdir(parents=True, exist_ok=True)
        splits = load_splits(data_root, size, max_per_class, seed, background)
        for part, split in splits.items():
            np.save(folder / f"{part}_images.npy", split.images.numpy())
            np.save(folder / f"{part}_labels.npy", split.labels.numpy())
        done.write_text(json.dumps({part: split.paths for part, split in splits.items()}))
    paths = json.loads(done.read_text())
    splits = {
        part: Split(torch.from_numpy(np.load(folder / f"{part}_images.npy")),
                    torch.from_numpy(np.load(folder / f"{part}_labels.npy")), paths[part])
        for part in ("train", "val", "test")
    }
    return splits, folder


def to_float(images):
    """uint8 [0, 255] -> float roughly in [-1, 1]. Fixed constants, so no statistics
    about one client's data ever need to be shared."""
    return images.float().div(127.5).sub(1.0)


def batches(split, batch_size, device, rng=None):
    """Yield normalised mini-batches. Passing `rng` shuffles and augments them."""
    n = len(split)
    order = torch.randperm(n, generator=rng) if rng is not None else torch.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start:start + batch_size]
        x, y = to_float(split.images[idx].to(device)), split.labels[idx].to(device)
        if rng is not None:
            # A leaf has no natural "up", so flips give realistic new images.
            for dim in (2, 3):
                flip = (torch.rand(len(idx), generator=rng) < 0.5).to(device)
                x = torch.where(flip[:, None, None, None], x.flip(dim), x)
        yield x, y


def explanation_indices(labels, per_class=20, seed=0):
    """Choose the fixed test images whose heatmaps every later run will compare."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    chosen = []
    for label in range(len(CLASSES)):
        pool = np.flatnonzero(labels == label)
        chosen.append(rng.choice(pool, min(per_class, len(pool)), replace=False))
    return np.sort(np.concatenate(chosen))


def save_split_manifest(splits, path):
    """Record which file went where, so any run can be traced and repeated."""
    names = {
        part: ["/".join(Path(p).parts[-2:]) for p in split.paths] for part, split in splits.items()
    }
    Path(path).write_text(json.dumps(names, indent=0))
