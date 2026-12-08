"""Shared helpers: class list, image loading, dataset, split file, metrics."""
import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()  # lets PIL open iPhone .HEIC photos
except ImportError:
    pass

REPO = Path(__file__).resolve().parent
DATA = REPO / "data"
SPLITS = DATA / "splits"
RUNS = REPO / "runs"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp"}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_class_info():
    return json.loads((REPO / "classes.json").read_text())


def load_classes():
    """Class keys from classes.json, sorted so label indices never change."""
    return sorted(load_class_info())


def open_image(path, max_side=1024):
    """Open a photo as an upright RGB image.

    Applies the EXIF rotation that phones store, reads HEIC, and shrinks very
    large photos (models only see 224 px, and this keeps data loading fast).
    """
    im = Image.open(path)
    if im.format == "JPEG":
        im.draft("RGB", (max_side, max_side))  # decode big JPEGs at reduced scale
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.BICUBIC)
    return im


class ImageDataset(Dataset):
    """(transformed image, label index) for rows of a split file.

    cache_max_side: decode every photo once up front (shrunk to this size) and keep
    it in memory, so each epoch only pays for augmentation, not for decoding.
    """

    def __init__(self, rows, classes, transform, cache_max_side=None):
        index = {c: i for i, c in enumerate(classes)}
        self.paths = [REPO / r["path"] for r in rows]
        self.labels = [index[r["label"]] for r in rows]
        self.transform = transform
        self.cache = None
        if cache_max_side:
            with ThreadPoolExecutor(16) as ex:
                self.cache = list(ex.map(lambda p: open_image(p, cache_max_side), self.paths))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        im = self.cache[i] if self.cache is not None else open_image(self.paths[i])
        return self.transform(im), self.labels[i]


def read_split(classes, split_csv=SPLITS / "train_val.csv"):
    """Return (train_rows, val_rows) from a split file (prepare_data.py or a CV fold)."""
    split_csv = Path(split_csv)
    if not split_csv.exists():
        raise SystemExit(f"{split_csv} not found: run `python prepare_data.py` first.")
    with open(split_csv, newline="") as f:
        rows = list(csv.DictReader(f))
    unknown = {r["label"] for r in rows} - set(classes)
    if unknown:
        raise SystemExit(f"Split has labels not in classes.json: {sorted(unknown)}. "
                         "Re-run `python prepare_data.py`.")
    return ([r for r in rows if r["split"] == "train"],
            [r for r in rows if r["split"] == "val"])


def cv_folds(rows, n_folds=5, seed=0):
    """Group-aware, class-stratified K-fold split of rows -> [(train_rows, val_rows), ...].

    Rows are sorted by path first, so every script gets the same folds.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    rows = sorted(rows, key=lambda r: r["path"])
    folds = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    split = folds.split(np.zeros(len(rows)), [r["label"] for r in rows], [r["group"] for r in rows])
    return [([rows[i] for i in tr], [rows[i] for i in va]) for tr, va in split]


def write_split(path, train_rows, val_rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "group", "split"])
        w.writeheader()
        for split, rows in (("train", train_rows), ("val", val_rows)):
            w.writerows({"path": r["path"], "label": r["label"], "group": r["group"], "split": split}
                        for r in rows)


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def classification_metrics(y_true, scores, num_classes):
    """Accuracy, top-3 accuracy, macro-F1 and balanced accuracy from class scores."""
    from sklearn.metrics import balanced_accuracy_score, f1_score, top_k_accuracy_score

    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=np.float64)
    y_pred = scores.argmax(1)
    labels = np.arange(num_classes)
    return {
        "accuracy": float(np.mean(y_pred == y_true)),
        "top3_accuracy": float(top_k_accuracy_score(y_true, scores, k=3, labels=labels)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
    }


def format_metrics(m):
    return (f"acc {m['accuracy']:.3f} | top3 {m['top3_accuracy']:.3f} | "
            f"macro-F1 {m['macro_f1']:.3f} | bal-acc {m['balanced_accuracy']:.3f}")


def save_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
