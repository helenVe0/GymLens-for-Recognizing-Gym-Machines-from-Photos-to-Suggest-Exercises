"""Cross-validated grid search for the ResNet-50 fine-tuning settings.

    python tune_resnet.py                          # both GPUs, 4 runs per GPU at a time
    python tune_resnet.py --gpus 0 --jobs-per-gpu 2

Why cross-validation: the validation split is small (under 10 photos for some
classes), too small to tell apart settings that differ by a few points. Instead,
all train+val photos are cut into 5 folds (stratified by class, related
photos kept together; the same folds as tune_baselines.py). Every setting is
trained 5 times, each time validated on a different fold, and settings are
ranked by the mean macro-F1 at the last epoch (no early stopping, so the
number of epochs is part of the setting). The test set is not used.

Finished runs are skipped when the script is started again. Results:
runs/tune/resnet50_cv.csv (all settings, ranked) and runs/tune/resnet50_best.json.
"""
import argparse
import csv
import itertools
import json
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from common import REPO, RUNS, SPLITS, cv_folds, load_classes, read_split, save_json, write_split

GRID = {
    "lr": [5e-5, 1e-4, 3e-4],
    "epochs": [15, 30],
    "img_size": [224, 320],
    "class_weights": [True, False],
}
PREVIOUS_DEFAULTS = {"lr": 1e-4, "epochs": 40, "img_size": 224, "class_weights": True}
METRICS = ["accuracy", "top3_accuracy", "macro_f1", "balanced_accuracy"]


def config_name(c):
    return f"lr{c['lr']:g}_ep{c['epochs']}_img{c['img_size']}_{'cw' if c['class_weights'] else 'nocw'}"


def train_args(c):
    args = ["--lr", str(c["lr"]), "--epochs", str(c["epochs"]), "--img-size", str(c["img_size"])]
    return args + ([] if c["class_weights"] else ["--no-class-weights"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gpus", default="0,1", help="comma-separated GPU ids")
    ap.add_argument("--jobs-per-gpu", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4, help="data-loading workers per run")
    args = ap.parse_args()

    classes = load_classes()
    train_rows, val_rows = read_split(classes)
    fold_files = []
    for k, (tr, va) in enumerate(cv_folds(train_rows + val_rows, args.folds, args.seed)):
        fold_files.append(SPLITS / "cv" / f"fold{k}.csv")
        write_split(fold_files[-1], tr, va)
    print(f"{len(train_rows) + len(val_rows)} photos in {args.folds} folds -> {SPLITS / 'cv'}/")

    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())] + [PREVIOUS_DEFAULTS]
    tune_dir = RUNS / "tune" / "resnet50"
    jobs = [(c, k) for c in configs for k in range(args.folds)]
    todo = [(c, k) for c, k in jobs if not (tune_dir / config_name(c) / f"fold{k}" / "config.json").exists()]
    print(f"{len(configs)} settings x {args.folds} folds = {len(jobs)} runs ({len(todo)} still to do)")

    slots = queue.Queue()
    for gpu in args.gpus.split(","):
        for _ in range(args.jobs_per_gpu):
            slots.put(gpu.strip())
    done = [0]
    start = time.time()

    def run(job):
        c, k = job
        out = tune_dir / config_name(c) / f"fold{k}"
        out.mkdir(parents=True, exist_ok=True)
        gpu = slots.get()
        try:
            cmd = [sys.executable, str(REPO / "train_resnet.py"), *train_args(c), "--split", str(fold_files[k]),
                   "--patience", "0", "--keep", "last", "--no-checkpoint", "--workers", str(args.workers),
                   "--out", str(out)]
            t0 = time.time()
            with open(out / "log.txt", "w") as log:
                code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                      env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu}).returncode
        finally:
            slots.put(gpu)
        done[0] += 1
        if code:
            print(f"[{done[0]}/{len(todo)}] FAILED {config_name(c)} fold{k} (exit {code}), see {out / 'log.txt'}")
        else:
            f1 = json.loads((out / "config.json").read_text())["val_metrics"]["macro_f1"]
            print(f"[{done[0]}/{len(todo)}] {config_name(c)} fold{k}: macro-F1 {f1:.3f} "
                  f"({time.time() - t0:.0f}s, {(time.time() - start) / 60:.1f} min elapsed)", flush=True)

    with ThreadPoolExecutor(slots.qsize()) as ex:
        list(ex.map(run, todo))

    # rank settings by mean last-epoch metrics over the folds
    rows = []
    for c in configs:
        results = [json.loads(p.read_text())["val_metrics"]
                   for k in range(args.folds)
                   if (p := tune_dir / config_name(c) / f"fold{k}" / "config.json").exists()]
        if len(results) < args.folds:
            print(f"WARNING: {config_name(c)} has only {len(results)}/{args.folds} finished folds; not ranked")
            continue
        row = {"setting": config_name(c), **c,
               "reference": "previous defaults" if c is PREVIOUS_DEFAULTS else ""}
        for m in METRICS:
            vals = [r[m] for r in results]
            row[f"{m}_mean"], row[f"{m}_std"] = round(float(np.mean(vals)), 4), round(float(np.std(vals)), 4)
        rows.append(row)
    rows.sort(key=lambda r: -r["macro_f1_mean"])
    with open(RUNS / "tune" / "resnet50_cv.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'rank':>4s}  {'setting':32s} {'macro-F1':>15s} {'accuracy':>15s} {'top-3':>7s}")
    for i, r in enumerate(rows, 1):
        print(f"{i:4d}  {r['setting']:32s} {r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f} "
              f"  {r['accuracy_mean']:.3f} ± {r['accuracy_std']:.3f}  {r['top3_accuracy_mean']:.3f}"
              + (f"   <- {r['reference']}" if r["reference"] else ""))
    best = rows[0]
    best_cfg = {k: best[k] for k in GRID}
    save_json({"setting": best["setting"], **best_cfg, "cv_folds": args.folds,
               "cv_metrics": {m: {"mean": best[f"{m}_mean"], "std": best[f"{m}_std"]} for m in METRICS}},
              RUNS / "tune" / "resnet50_best.json")
    print(f"\nBest: {best['setting']}. Train the final model with:\n"
          f"  python train_resnet.py {' '.join(train_args(best_cfg))} --patience 0 --keep last")


if __name__ == "__main__":
    main()
