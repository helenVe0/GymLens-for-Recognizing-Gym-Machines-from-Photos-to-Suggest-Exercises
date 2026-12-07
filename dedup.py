"""Remove broken, tiny and duplicate images from a scraped folder.

Rejected files are moved (not deleted) to <rejected>/<reason>/<class>/, so
nothing is lost and you can check the decisions. Near-duplicates are found with
a perceptual hash, across classes and optionally against other folders.
Rows of files that are no longer there are removed from <folder>/manifest.csv.

Examples:
    python dedup.py data/raw
    python dedup.py data/raw_phone --against data/raw --rejected data/rejected_phone

    # after deleting or moving images by hand: only clean up the manifest
    python dedup.py data/raw_phone --prune-only
"""
import argparse
import csv
import os
import shutil

import imagehash
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def images(root):
    for cls in sorted(os.listdir(root)):
        d = os.path.join(root, cls)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                if os.path.splitext(f)[1].lower() in IMAGE_EXTS:
                    yield cls, os.path.join(d, f)


def phash(path, min_side):
    """Perceptual hash, or "too_small" / "broken"."""
    try:
        with Image.open(path) as im:
            im.load()
            if min(im.size) < min_side:
                return "too_small"
            return imagehash.phash(im.convert("RGB"))
    except Exception:
        return "broken"


def prune_manifest(folder):
    path = os.path.join(folder, "manifest.csv")
    if not os.path.exists(path):
        return
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        fields, rows = reader.fieldnames, list(reader)
    kept = [r for r in rows if os.path.exists(os.path.join(folder, r["path"]))]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(kept)
    print(f"manifest: {len(rows) - len(kept)} rows removed, {len(kept)} left")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default="data/raw", help="folder with <class>/ subfolders")
    ap.add_argument("--against", nargs="*", default=[],
                    help="other folders: images already there count as duplicates")
    ap.add_argument("--rejected", default="data/rejected", help="where rejected files are moved")
    ap.add_argument("--max-dist", type=int, default=4, help="phash distance <= this is a duplicate")
    ap.add_argument("--min-side", type=int, default=200, help="smaller images (px) are rejected")
    ap.add_argument("--prune-only", action="store_true", help="only remove manifest rows of missing files")
    args = ap.parse_args()

    if not args.prune_only:
        kept = []
        for other in args.against:
            for _, p in images(other):
                h = phash(p, 0)
                if not isinstance(h, str):
                    kept.append(h)

        counts = {"broken": 0, "too_small": 0, "duplicate": 0}
        for cls, p in images(args.folder):
            h = phash(p, args.min_side)
            reason = h if isinstance(h, str) else None
            if reason is None and any(h - k <= args.max_dist for k in kept):
                reason = "duplicate"
            if reason:
                dest = os.path.join(args.rejected, reason, cls)
                os.makedirs(dest, exist_ok=True)
                shutil.move(p, os.path.join(dest, os.path.basename(p)))
                counts[reason] += 1
            else:
                kept.append(h)
        print(f"moved to {args.rejected}:", counts)

    prune_manifest(args.folder)
    for cls in sorted(os.listdir(args.folder)):
        d = os.path.join(args.folder, cls)
        if os.path.isdir(d):
            print(f"{cls:25s} {len(os.listdir(d))}")


if __name__ == "__main__":
    main()
