"""Unzip the Google Drive downloads and make the train/validation split.

    python prepare_data.py

Reads   data/Training Data*.zip, data/Testing Data*.zip   (the Drive downloads)
Writes  data/train/...               training images; the label is the folder an image is in
        data/test/...                test images (only listed here, never used for training)
        data/splits/train_val.csv    path,label,group,split   (split = train | val)
        data/splits/test.csv         path,label
        data/splits/excluded.csv     images left out, with the reason

Split rules (proposal 4a and README):
  * only classes in classes.json are used; other folders are reported and skipped
  * exact duplicate files are dropped (e.g. the stray copy leg_extension/vertical_climber/)
  * training images that are (near-)copies of a test photo are dropped
  * images in the same manifest.csv related_image_group, and near-duplicates
    (perceptual hash), form one group, and a group never spans train and val
  * about 20% of the images go to validation, stratified by class, with every class present
"""
import argparse
import csv
import hashlib
import shutil
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import PurePosixPath

import imagehash
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from tqdm import tqdm

from common import DATA, IMAGE_EXTS, REPO, SPLITS, load_classes, open_image


def rel(path):
    return path.relative_to(REPO).as_posix()


def extract_if_needed(zips, dest, classes):
    """Unzip Drive zips into dest, dropping their shared top folder ("Training Data/")."""
    if dest.exists() and any(dest.iterdir()):
        print(f"{rel(dest)}/ already exists: not unzipping again (delete it to re-unzip).")
        return
    for z in zips:
        print(f"Unzipping {z.name} -> {rel(dest)}/")
        with zipfile.ZipFile(z) as zf:
            infos = [i for i in zf.infolist()
                     if not i.is_dir() and "__MACOSX" not in PurePosixPath(i.filename).parts]
            tops = {PurePosixPath(i.filename).parts[0] for i in infos}
            strip = 1 if len(tops) == 1 and next(iter(tops)) not in classes else 0
            for info in infos:
                parts = PurePosixPath(info.filename).parts[strip:]
                parts = [p for p in parts if p not in ("/", "..")]
                if not parts:
                    continue
                target = dest.joinpath(*parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def scan(root, classes):
    """Image files under root whose folder name is a class; count the rest per folder."""
    found, skipped = [], Counter()
    if not root.exists():
        return found, skipped
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS or p.name.startswith("._"):
            continue
        if p.parent.name in classes:
            found.append(p)
        else:
            skipped[p.parent.relative_to(root).as_posix()] += 1
    return found, skipped


def inspect(path):
    """(sha256 of file, 64-bit perceptual hash, error message)."""
    try:
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        bits = imagehash.phash(open_image(path, max_side=512)).hash.flatten()
        return sha, bits, None
    except Exception as e:  # broken / unsupported file
        return None, None, f"{type(e).__name__}: {e}"


def load_records(paths, workers, excluded, desc):
    with ThreadPoolExecutor(workers) as ex:
        results = list(tqdm(ex.map(inspect, paths), total=len(paths), desc=desc))
    records = []
    for p, (sha, bits, err) in zip(paths, results):
        if err:
            excluded.append((p, "unreadable", err))
        else:
            records.append({"path": p, "label": p.parent.name, "sha": sha, "bits": bits})
    return records


def read_manifest_groups(train_dir):
    """Absolute image path -> related_image_group, from any manifest.csv under data/train."""
    groups = {}
    for m in train_dir.rglob("manifest.csv"):
        with open(m, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                g = (row.get("related_image_group") or "").strip()
                if g and row.get("path"):
                    groups[(m.parent / row["path"]).resolve()] = f"{m.parent.name}:{g}"
    return groups


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def choose_val(y, groups, val_frac, seed, num_classes):
    """Boolean val mask: the StratifiedGroupKFold fold closest to val_frac in every class."""
    n_splits = max(2, round(1 / val_frac))
    folds = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    totals = np.bincount(y, minlength=num_classes)
    present = totals > 0
    best_idx, best_key = None, None
    for _, val_idx in folds.split(np.zeros(len(y)), y, groups):
        counts = np.bincount(y[val_idx], minlength=num_classes)
        missing = int(((counts == 0) & (totals >= 2)).sum())
        worst = float(np.max(np.abs(counts[present] / totals[present] - val_frac)))
        if best_key is None or (missing, worst) < best_key:
            best_idx, best_key = val_idx, (missing, worst)
    if best_key[0]:
        print(f"WARNING: {best_key[0]} class(es) have no validation image (too few images).")
    mask = np.zeros(len(y), dtype=bool)
    mask[best_idx] = True
    return mask


def write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hash-dist", type=int, default=4,
                    help="perceptual-hash distance counted as near-duplicate (same as dedup.py)")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    classes = load_classes()
    train_dir, test_dir = DATA / "train", DATA / "test"
    extract_if_needed(sorted(DATA.glob("Training Data*.zip")), train_dir, classes)
    extract_if_needed(sorted(DATA.glob("Testing Data*.zip")), test_dir, classes)

    train_paths, skipped_train = scan(train_dir, classes)
    test_paths, skipped_test = scan(test_dir, classes)
    if not train_paths:
        raise SystemExit("No training images found. Put the 'Training Data' zip from Google Drive "
                         "in data/ (or images in data/train/<class>/) and run again.")
    for name, skipped in (("train", skipped_train), ("test", skipped_test)):
        for folder, n in sorted(skipped.items()):
            print(f"Skipping data/{name}/{folder}/ ({n} images): not a class in classes.json")
    if not test_paths:
        print("WARNING: no test images found; cannot check training images against the test set.")

    excluded = []
    train = load_records(train_paths, args.workers, excluded, "check train images")
    test = load_records(test_paths, args.workers, excluded, "check test images")

    # 1) exact duplicate files: keep the copy closest to the top of data/train
    train.sort(key=lambda r: (len(r["path"].parts), str(r["path"])))
    first = {}
    kept = []
    for r in train:
        if r["sha"] in first:
            excluded.append((r["path"], "exact duplicate", f"copy of {rel(first[r['sha']])}"))
        else:
            first[r["sha"]] = r["path"]
            kept.append(r)
    train = kept

    # 2) training images that are copies of a test photo (test leakage)
    if test:
        test_bits = np.stack([r["bits"] for r in test])
        test_shas = {r["sha"] for r in test}
        kept = []
        for r in train:
            if r["sha"] in test_shas or (test_bits != r["bits"]).sum(1).min() <= args.hash_dist:
                excluded.append((r["path"], "copy of a test photo", "same or near-identical"))
            else:
                kept.append(r)
        train = kept

    # 3) groups that must stay on one side of the split
    uf = UnionFind(len(train))
    manifest_groups = read_manifest_groups(train_dir)
    group_head = {}
    for i, r in enumerate(train):
        g = manifest_groups.get(r["path"].resolve())
        if g:
            uf.union(i, group_head.setdefault(g, i))
    bits = np.stack([r["bits"] for r in train])
    near_pairs, cross_class = 0, []
    for i in range(len(train)):
        for j in np.nonzero((bits[i + 1:] != bits[i]).sum(1) <= args.hash_dist)[0] + i + 1:
            uf.union(i, j)
            near_pairs += 1
            if train[i]["label"] != train[j]["label"]:
                cross_class.append((train[i]["path"], train[j]["path"]))
    roots = [uf.find(i) for i in range(len(train))]
    group_no = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    groups = np.array([group_no[r] for r in roots])

    # 4) stratified, group-aware validation split
    y = np.array([classes.index(r["label"]) for r in train])
    is_val = choose_val(y, groups, args.val_frac, args.seed, len(classes))

    # 5) write split files
    rows = sorted(({"path": rel(r["path"]), "label": r["label"], "group": f"g{g:04d}",
                    "split": "val" if v else "train"} for r, g, v in zip(train, groups, is_val)),
                  key=lambda row: row["path"])
    write_csv(SPLITS / "train_val.csv", ["path", "label", "group", "split"], rows)
    write_csv(SPLITS / "test.csv", ["path", "label"],
              sorted(({"path": rel(r["path"]), "label": r["label"]} for r in test),
                     key=lambda row: row["path"]))
    write_csv(SPLITS / "excluded.csv", ["path", "reason", "detail"],
              [{"path": rel(p), "reason": why, "detail": d} for p, why, d in excluded])

    # summary
    n_tr = Counter(r["label"] for r in rows if r["split"] == "train")
    n_va = Counter(r["label"] for r in rows if r["split"] == "val")
    n_te = Counter(r["label"] for r in test)
    print(f"\n{'class':25s} {'train':>6s} {'val':>5s} {'test':>5s}")
    for c in classes:
        print(f"{c:25s} {n_tr[c]:6d} {n_va[c]:5d} {n_te[c]:5d}")
    print(f"{'total':25s} {sum(n_tr.values()):6d} {sum(n_va.values()):5d} {sum(n_te.values()):5d}")
    print(f"\n{len(set(groups))} groups ({len(group_head)} from manifest.csv, "
          f"{near_pairs} near-duplicate pairs merged)")
    reasons = Counter(why for _, why, _ in excluded)
    print(f"Excluded {len(excluded)} images: {dict(reasons)} -> {rel(SPLITS / 'excluded.csv')}")
    for a, b in cross_class[:10]:
        print(f"WARNING: near-duplicates with different labels: {rel(a)} <-> {rel(b)}")
    print(f"Wrote {rel(SPLITS / 'train_val.csv')} and {rel(SPLITS / 'test.csv')}")


if __name__ == "__main__":
    main()
