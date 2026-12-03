"""Remove broken, tiny and duplicate images from data/raw.

Rejected files are moved (not deleted) to data/rejected/<reason>/<class>/,
so nothing is lost and you can check the decisions.
Near-duplicates are detected with a perceptual hash (also across classes).
"""
import os
import shutil

import imagehash
from PIL import Image

RAW = "data/raw"
REJECTED = "data/rejected"
MAX_HASH_DIST = 4   # phash distance <= this counts as duplicate
MIN_SIDE = 200      # images smaller than this (px) are rejected


def reject(path, reason):
    cls = os.path.basename(os.path.dirname(path))
    dest = os.path.join(REJECTED, reason, cls)
    os.makedirs(dest, exist_ok=True)
    shutil.move(path, os.path.join(dest, os.path.basename(path)))


kept = []  # (hash, path)
counts = {"broken": 0, "too_small": 0, "duplicate": 0}

for cls in sorted(os.listdir(RAW)):
    cls_dir = os.path.join(RAW, cls)
    if not os.path.isdir(cls_dir):
        continue
    for f in sorted(os.listdir(cls_dir)):
        p = os.path.join(cls_dir, f)
        try:
            with Image.open(p) as im:
                im.load()
                if min(im.size) < MIN_SIDE:
                    reject(p, "too_small"); counts["too_small"] += 1
                    continue
                h = imagehash.phash(im.convert("RGB"))
        except Exception:
            reject(p, "broken"); counts["broken"] += 1
            continue
        if any(h - kh <= MAX_HASH_DIST for kh, _ in kept):
            reject(p, "duplicate"); counts["duplicate"] += 1
        else:
            kept.append((h, p))

print("moved to data/rejected:", counts)
for cls in sorted(os.listdir(RAW)):
    d = os.path.join(RAW, cls)
    if os.path.isdir(d):
        print(f"{cls:25s} {len(os.listdir(d))}")
