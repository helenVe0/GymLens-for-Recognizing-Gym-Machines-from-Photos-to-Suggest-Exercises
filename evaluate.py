"""Score the trained models on the test set (our own gym photos).

    python evaluate.py                              # final models (runs/final/) on the test set
    python evaluate.py --models runs --split val    # check: train-split models on the val split

Run it on the test set only once the models and their settings are final
(proposal 4b): the test photos must never be used to choose anything.

Every model folder found in --models is scored: zeroshot_clip, knn_clip,
linear_regression_clip (tune_baselines.py; with ViT-L/14), the same three with
ViT-B/32 (*_vitb32) and resnet50 (train_resnet.py).
Reported: accuracy, top-3 accuracy, macro-F1 and balanced accuracy. The classes
have very different numbers of test photos, so macro-F1 and balanced accuracy
are the main scores. Because the test set is small, every score comes with a 95%
bootstrap interval (test photos resampled within each class), and every
baseline is compared with ResNet-50 on the same resamples.

Output in runs/eval/<split>/:
  summary.csv        one row per model
  per_class_f1.csv   F1 of every class (rows) for every model (columns)
  metrics.json       everything above in one file
  <model>/per_class.csv, confusion.csv (rows = true, columns = predicted), predictions.csv

--resnet-views center-and-full averages two ResNet-50 predictions per image
and writes to runs/eval/<split>_resnet_two_view/ by default.
"""
import argparse
import csv
import json
import re
from datetime import datetime
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import open_clip
import torch
from PIL import Image, ImageOps
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch.utils.data import DataLoader
from torchvision import models, transforms as T

from common import (IMAGENET_MEAN, IMAGENET_STD, RUNS, SPLITS, ImageDataset, classification_metrics,
                    format_metrics, load_classes, pick_device, read_split, save_json)
from train_baselines import image_features, knn_scores, linear_scores
from train_resnet import build_transforms, predict

MODELS = {  # method -> (name in the report, short column label), in report order
    "zeroshot_clip": ("Zero-shot CLIP", "zero-shot"),
    "knn_clip": ("CLIP + kNN", "kNN"),
    "linear_regression_clip": ("CLIP + linear regression", "lin-reg"),
    "logistic_regression_clip": ("CLIP + logistic regression", "log-reg"),
    "resnet50": ("ResNet-50 (fine-tuned)", "ResNet-50"),
}
REFERENCE = "resnet50"  # the proposed model; baselines are compared against it


def method_of(cfg):
    return "resnet50" if cfg["method"].startswith("resnet50") else cfg["method"]


def model_names(cfg):
    """(report name, column label), e.g. ("CLIP + kNN (ViT-L/14)", "kNN L/14")."""
    name, label = MODELS[method_of(cfg)]
    if "clip_model" not in cfg:
        return name, label
    m = re.match(r"ViT-(\w)-(\d+)", cfg["clip_model"])
    clip = f"{m[1]}/{m[2]}" if m else cfg["clip_model"]
    return f"{name} (ViT-{clip})", f"{label} {clip}"


def load_rows(split, classes):
    if split == "val":
        return read_split(classes)[1]
    path = SPLITS / "test.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python prepare_data.py` first.")
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    unknown = {r["label"] for r in rows} - set(classes)
    if unknown:
        raise SystemExit(f"Test labels not in classes.json: {sorted(unknown)}. Re-run `python prepare_data.py`.")
    return rows


def clip_scores(found, rows, classes, device, args):
    """Scores of the CLIP baselines; photos are encoded once per CLIP model."""
    C, scores, y = len(classes), {}, None
    for clip_key in sorted({(cfg["clip_model"], cfg["clip_pretrained"]) for cfg, _ in found.values()}):
        model, _, preprocess = open_clip.create_model_and_transforms(*clip_key, device=device)
        model.eval()
        X, y = image_features(model, preprocess, rows, classes, device, args.batch_size, args.workers,
                              f"{clip_key[0]} features")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        for name, (cfg, folder) in found.items():
            if (cfg["clip_model"], cfg["clip_pretrained"]) != clip_key:
                continue
            if method_of(cfg) == "zeroshot_clip":
                scores[name] = X @ np.load(folder / "text_weights.npy").T
            elif method_of(cfg) == "knn_clip":
                train = np.load(folder / "train_features.npz")
                vote = "uniform" if cfg.get("vote") == "uniform" else "similarity"
                scores[name] = knn_scores(train["features"], train["labels"], X, int(cfg["k"]), C, vote)
            else:
                scores[name] = linear_scores(joblib.load(folder / "model.joblib"), X, C)
    return scores, y


def full_frame_transform(img_size):
    """Resize to fit the checkpoint's input and pad with the ImageNet RGB mean."""
    fill = tuple(round(channel * 255) for channel in IMAGENET_MEAN)
    return T.Compose([
        partial(ImageOps.pad, size=(img_size, img_size), method=Image.Resampling.BILINEAR, color=fill),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def resnet_scores(folder, rows, classes, device, args):
    ckpt = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
    if ckpt["classes"] != classes:
        raise SystemExit(f"{folder / 'model.pt'} was trained with other classes than classes.json.")
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    amp = device.type == "cuda"
    memory_format = torch.channels_last if amp else torch.contiguous_format
    model.to(device, memory_format=memory_format)
    # the same preprocessing as validation during training (photo shrunk to cache size, resize, centre crop)
    img_size = ckpt["img_size"]
    ds = ImageDataset(rows, classes, build_transforms(img_size)[1],
                      cache_max_side=ckpt["args"].get("cache_max_side") or 1024)
    loader = DataLoader(ds, batch_size=64, num_workers=args.workers)
    logits, labels = predict(model, loader, device, amp, memory_format)
    probabilities = logits.softmax(1)
    if args.resnet_views == "center-and-full":
        ds.transform = full_frame_transform(img_size)
        full_logits, _ = predict(model, loader, device, amp, memory_format)
        probabilities = (probabilities + full_logits.softmax(1)) / 2
    return probabilities.numpy(), labels.numpy()


def macro_f1(y, pred, C):
    """Same as sklearn's f1_score(average="macro", labels=range(C), zero_division=0), but fast."""
    cm = np.bincount(y * C + pred, minlength=C * C).reshape(C, C)
    denom = cm.sum(0) + cm.sum(1)  # predicted + true count of each class
    return float(np.mean(np.where(denom > 0, 2 * np.diag(cm) / np.maximum(denom, 1), 0.0)))


def bootstrap(y, preds, C, n, seed):
    """Resample the photos of each class with replacement (every class keeps its
    count); the same resamples for every model, so differences are paired."""
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in range(C) if (y == c).any()]
    draws = [np.concatenate([rng.choice(ix, len(ix)) for ix in by_class]) for _ in range(n)]
    return {name: {"accuracy": np.array([np.mean(p[i] == y[i]) for i in draws]),
                   "macro_f1": np.array([macro_f1(y[i], p[i], C) for i in draws])}
            for name, p in preds.items()}


def interval(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=str(RUNS / "final"), help="folder with the model folders")
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--out", help="output folder (default runs/eval/<split> or <split>_resnet_two_view)")
    ap.add_argument("--resnet-views", choices=["center", "center-and-full"], default="center",
                    help="ResNet-50 center crop or probability average of center crop and padded full frame")
    ap.add_argument("--bootstrap", type=int, default=2000, help="number of bootstrap resamples")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    classes = load_classes()
    C = len(classes)
    rows = load_rows(args.split, classes)
    models_dir = Path(args.models)
    output_name = f"{args.split}_resnet_two_view" if args.resnet_views == "center-and-full" else args.split
    out = Path(args.out or RUNS / "eval" / output_name)

    found = {}
    for folder in sorted(p for p in models_dir.iterdir() if (p / "config.json").exists()):
        name, cfg = folder.name, json.loads((folder / "config.json").read_text())
        if method_of(cfg) not in MODELS:
            continue
        if cfg["classes"] != classes:
            raise SystemExit(f"{folder} was trained with other classes than classes.json.")
        if args.split == "val" and cfg.get("fit_on", "train") != "train":
            print(f"Skipping {name}: it was trained on the validation photos too.")
            continue
        found[name] = (cfg, folder)
    if not found:
        raise SystemExit(f"No models in {models_dir}/. Train them first (see README).")
    found = dict(sorted(found.items(), key=lambda kv: (list(MODELS).index(method_of(kv[1][0])), kv[0])))
    counts = np.bincount([classes.index(r["label"]) for r in rows], minlength=C)
    print(f"{len(rows)} {args.split} photos, models from {models_dir}/: {', '.join(found)}, device {device}")

    scores, y = clip_scores({k: v for k, v in found.items() if "clip_model" in v[0]}, rows, classes, device, args)
    if REFERENCE in found:
        print(f"ResNet-50 views: {args.resnet_views}")
        scores[REFERENCE], y_resnet = resnet_scores(found[REFERENCE][1], rows, classes, device, args)
        assert y is None or np.array_equal(y, y_resnet)
        y = y_resnet
    scores = {name: scores[name] for name in found}  # report order
    preds = {name: s.argmax(1) for name, s in scores.items()}
    boot = bootstrap(y, preds, C, args.bootstrap, args.seed)

    summary, per_class_f1, report = [], {c: {"class": c, "photos": int(n)} for c, n in zip(classes, counts)}, {}
    for name, s in scores.items():
        cfg, folder = found[name]
        m = classification_metrics(y, s, C)
        row = {"model": name, "name": model_names(cfg)[0], "fit_on": cfg.get("fit_on", "train"),
               "train_images": cfg.get("train_images", ""), "photos": len(y), **m}
        for key in ("accuracy", "macro_f1"):
            row[f"{key}_ci_low"], row[f"{key}_ci_high"] = interval(boot[name][key])
        if REFERENCE in scores and name != REFERENCE:
            diff = boot[REFERENCE]["macro_f1"] - boot[name]["macro_f1"]
            row["resnet_minus_this_macro_f1"] = macro_f1(y, preds[REFERENCE], C) - macro_f1(y, preds[name], C)
            row["resnet_minus_this_ci_low"], row["resnet_minus_this_ci_high"] = interval(diff)
            row["resnet_better_share"] = float(np.mean(diff > 0))
        summary.append(row)

        top3 = np.argsort(-s, axis=1)[:, :3]
        prec, rec, f1, support = precision_recall_fscore_support(y, preds[name], labels=range(C), zero_division=0)
        in_top3 = (top3 == y[:, None]).any(1)
        classes_rows = [{"class": c, "photos": int(support[i]), "precision": float(prec[i]),
                         "recall": float(rec[i]), "f1": float(f1[i]),
                         "top3_recall": float(in_top3[y == i].mean()) if support[i] else 0.0}
                        for i, c in enumerate(classes)]
        cm = confusion_matrix(y, preds[name], labels=range(C))
        write_csv(out / name / "per_class.csv", classes_rows)
        write_csv(out / name / "confusion.csv",
                  [{"true \\ predicted": c, **dict(zip(classes, map(int, cm[i])))} for i, c in enumerate(classes)])
        write_csv(out / name / "predictions.csv",
                  [{"path": r["path"], "label": r["label"], "predicted": classes[preds[name][i]],
                    "correct": int(preds[name][i] == y[i]), "top3": " ".join(classes[j] for j in top3[i])}
                   for i, r in enumerate(rows)])
        for r in classes_rows:
            per_class_f1[r["class"]][name] = round(r["f1"], 4)
        report[name] = {"summary": row, "per_class": classes_rows, "confusion": cm.tolist(),
                        "config": {k: v for k, v in cfg.items() if k not in ("classes", "prompts_used", "prompts")}}

    write_csv(out / "summary.csv", summary)
    write_csv(out / "per_class_f1.csv", list(per_class_f1.values()))
    save_json({"split": args.split, "models_dir": str(models_dir), "photos": len(y), "classes": classes,
               "resnet_views": args.resnet_views if REFERENCE in scores else None,
               "bootstrap": args.bootstrap, "seed": args.seed, "date": datetime.now().isoformat(timespec="seconds"), "models": report}, out / "metrics.json")

    print(f"\n{args.split} set, {len(y)} photos (95% bootstrap intervals in brackets)")
    for r in summary:
        print(f"  {r['name']:36s} {format_metrics(r)}\n  {'':36s} acc [{r['accuracy_ci_low']:.3f}, "
              f"{r['accuracy_ci_high']:.3f}]  macro-F1 [{r['macro_f1_ci_low']:.3f}, {r['macro_f1_ci_high']:.3f}]")
    if REFERENCE in scores and len(scores) > 1:
        print("\nResNet-50 macro-F1 minus each baseline (same resamples):")
        for r in summary:
            if r["model"] != REFERENCE:
                print(f"  {r['name']:36s} {r['resnet_minus_this_macro_f1']:+.3f} "
                      f"[{r['resnet_minus_this_ci_low']:+.3f}, {r['resnet_minus_this_ci_high']:+.3f}], "
                      f"ResNet ahead in {r['resnet_better_share']:.0%} of resamples")
    names = list(scores)
    labels = [model_names(found[n][0])[1] for n in names]
    print(f"\nPer-class F1\n  {'class':22s} {'photos':>6s} " + " ".join(f"{n:>13s}" for n in labels))
    for r in per_class_f1.values():
        print(f"  {r['class']:22s} {r['photos']:6d} " + " ".join(f"{r[n]:13.3f}" for n in names))
    print(f"\nSaved to {out}/")


if __name__ == "__main__":
    main()
