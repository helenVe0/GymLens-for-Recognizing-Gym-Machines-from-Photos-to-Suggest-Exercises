"""Fit the CLIP baselines on the train split; choose their settings on validation.

    python train_baselines.py                      # zeroshot, knn and linear
    python train_baselines.py --methods linear     # only one of them

  zeroshot  Zero-shot CLIP (no training). Each class is described by text prompts
            ("a photo of a leg press machine.", plus the search queries in
            classes.json); a photo gets the class whose prompts are most similar.
  knn       k-nearest neighbours on CLIP image features: similarity-weighted vote
            of the k most similar training photos. k is chosen on validation.
  linear    Linear regression on CLIP image features (TA baseline): a least-squares
            fit from the features to the one-hot class labels, with an L2 (ridge)
            penalty; the predicted class is the output with the largest value.
            The penalty strength is chosen on validation (the smallest value is
            practically plain least squares). --linear-kind logistic fits
            logistic regression instead.

This is the quick version: settings are picked on the single validation split.
tune_baselines.py picks them by cross-validation (and also tries a larger CLIP)
and writes the final models to runs/. This script writes to runs/untuned/<method>_clip/
(zeroshot_clip, knn_clip, linear_regression_clip or logistic_regression_clip):
config.json with settings and validation scores, plus the model weights.
The test set is not used.
"""
import argparse

import joblib
import numpy as np
import open_clip
import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from torch.utils.data import DataLoader
from tqdm import tqdm

from common import (RUNS, ImageDataset, classification_metrics, format_metrics, load_class_info,
                    load_classes, pick_device, read_split, save_json, set_seed)

TEMPLATES = (
    "a photo of a {}.",
    "a photo of a {} in a gym.",
    "a photo of a {}, a type of gym equipment.",
    "a cropped photo of a {}.",
    "a dark photo of a {}.",
)
KNN_KS = (1, 3, 5, 7, 9, 11, 15, 21)
RIDGE_ALPHAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
LOGISTIC_CS = (0.1, 1.0, 10.0, 100.0, 1000.0)
OUT = RUNS / "untuned"  # tune_baselines.py writes the tuned, final models to runs/


@torch.no_grad()
def image_features(model, preprocess, rows, classes, device, batch_size, workers, desc):
    loader = DataLoader(ImageDataset(rows, classes, preprocess), batch_size=batch_size,
                        num_workers=workers, pin_memory=device.type == "cuda")
    feats, labels = [], []
    for x, y in tqdm(loader, desc=desc):
        feats.append(model.encode_image(x.to(device), normalize=True).float().cpu())
        labels.append(y)
    return torch.cat(feats).numpy(), torch.cat(labels).numpy()


def class_prompts(info, prompt_set="ensemble"):
    """simple: "a photo of a <name>." | names: 5 templates x name |
    ensemble: 5 templates x (name + the class's search queries in classes.json)."""
    name = info["display_name"].lower()
    if "machine" not in name:
        name += " machine"
    if prompt_set == "simple":
        return [f"a photo of a {name}."]
    phrases = [name] if prompt_set == "names" else [name] + list(info.get("search_queries", []))
    return [t.format(p) for p in phrases for t in TEMPLATES]


@torch.no_grad()
def text_classifier(model, tokenizer, classes, device, prompt_set="ensemble"):
    """One unit-length text embedding per class (average over all its prompts)."""
    info = load_class_info()
    weights, prompts = [], {}
    for c in classes:
        texts = class_prompts(info[c], prompt_set)
        emb = model.encode_text(tokenizer(texts).to(device), normalize=True).float().mean(0)
        weights.append(emb / emb.norm())
        prompts[c] = texts
    return torch.stack(weights).cpu().numpy(), prompts


def knn_scores(train_x, train_y, query_x, k, num_classes, vote="similarity"):
    """Votes of the k nearest training photos (cosine similarity), each vote
    weighted by its similarity (vote="similarity") or counted once ("uniform").

    A tiny bonus for each class's single most similar photo breaks ties and ranks
    the classes outside the k neighbours, so top-3 accuracy is meaningful.
    """
    sims = query_x @ train_x.T
    top = np.argsort(-sims, axis=1)[:, :k]
    rows = np.arange(len(query_x))[:, None]
    votes = np.zeros((len(query_x), num_classes))
    weights = sims[rows, top] if vote == "similarity" else np.ones(top.shape)
    np.add.at(votes, (np.broadcast_to(rows, top.shape), train_y[top]), weights)
    nearest = np.full((len(query_x), num_classes), -1.0)
    for c in np.unique(train_y):
        nearest[:, c] = sims[:, train_y == c].max(1)
    return votes + 1e-3 * nearest


def linear_scores(model, x, num_classes):
    """Class scores in classes.json order (columns of sklearn models follow model.classes_)."""
    raw = model.predict_proba(x) if hasattr(model, "predict_proba") else model.decision_function(x)
    scores = np.full((len(x), num_classes), -np.inf)
    scores[:, model.classes_] = raw
    return scores


def report(name, results, key):
    for value, m in results:
        print(f"  {key}={value:<8g} {format_metrics(m)}")
    best_value, best = max(results, key=lambda r: r[1]["macro_f1"])  # ties: earlier grid value wins
    print(f"  -> {name}: {key}={best_value:g} (best validation macro-F1)")
    return best_value, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--methods", nargs="+", default=["zeroshot", "knn", "linear"],
                    choices=["zeroshot", "knn", "linear"])
    ap.add_argument("--clip-model", default="ViT-B-32-quickgelu",
                    help="open_clip model name (e.g. ViT-L-14-quickgelu for a larger CLIP)")
    ap.add_argument("--clip-pretrained", default="openai")
    ap.add_argument("--linear-kind", default="ridge", choices=["ridge", "logistic"],
                    help="ridge = linear regression (least squares + L2), logistic = logistic regression")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    classes = load_classes()
    C = len(classes)
    train_rows, val_rows = read_split(classes)
    print(f"{len(train_rows)} train / {len(val_rows)} val images, {C} classes, device {device}")

    model, _, preprocess = open_clip.create_model_and_transforms(
        args.clip_model, pretrained=args.clip_pretrained, device=device)
    model.eval()
    clip_cfg = {"clip_model": args.clip_model, "clip_pretrained": args.clip_pretrained}

    xva, yva = image_features(model, preprocess, val_rows, classes, device,
                              args.batch_size, args.workers, "CLIP features (val)")
    if {"knn", "linear"} & set(args.methods):
        xtr, ytr = image_features(model, preprocess, train_rows, classes, device,
                                  args.batch_size, args.workers, "CLIP features (train)")
    summary = {}

    if "zeroshot" in args.methods:
        weights, prompts = text_classifier(model, open_clip.get_tokenizer(args.clip_model), classes, device)
        m = classification_metrics(yva, xva @ weights.T, C)
        out = OUT / "zeroshot_clip"
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "text_weights.npy", weights)
        save_json({"method": "zeroshot_clip", **clip_cfg, "classes": classes,
                   "logit_scale": float(model.logit_scale.detach().exp()), "prompts": prompts,
                   "val_metrics": m}, out / "config.json")
        print(f"zero-shot CLIP: {format_metrics(m)}")
        summary["zero-shot CLIP"] = m

    if "knn" in args.methods:
        print("CLIP + kNN:")
        results = [(k, classification_metrics(yva, knn_scores(xtr, ytr, xva, k, C), C))
                   for k in KNN_KS if k <= len(ytr)]
        k, m = report("CLIP + kNN", results, "k")
        out = OUT / "knn_clip"
        out.mkdir(parents=True, exist_ok=True)
        np.savez(out / "train_features.npz", features=xtr, labels=ytr)
        save_json({"method": "knn_clip", **clip_cfg, "classes": classes, "k": int(k),
                   "vote": "cosine-similarity weighted", "val_metrics": m,
                   "val_search": {str(v): r for v, r in results}}, out / "config.json")
        summary[f"CLIP + kNN (k={k})"] = m

    if "linear" in args.methods:
        label = "linear regression" if args.linear_kind == "ridge" else "logistic regression"
        print(f"CLIP + {label}:")
        if args.linear_kind == "ridge":
            grid, key = RIDGE_ALPHAS, "alpha"
            make = lambda a: RidgeClassifier(alpha=a, class_weight="balanced")
        else:
            grid, key = LOGISTIC_CS, "C"
            make = lambda c: LogisticRegression(C=c, max_iter=5000, class_weight="balanced")
        fitted, results = {}, []
        for v in grid:
            fitted[v] = make(v).fit(xtr, ytr)
            results.append((v, classification_metrics(yva, linear_scores(fitted[v], xva, C), C)))
        v, m = report(f"CLIP + {label}", results, key)
        name = label.replace(" ", "_") + "_clip"
        out = OUT / name
        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(fitted[v], out / "model.joblib")
        save_json({"method": name, "kind": args.linear_kind, **clip_cfg, "classes": classes,
                   key: v, "class_weight": "balanced", "val_metrics": m,
                   "val_search": {str(g): r for g, r in results}}, out / "config.json")
        summary[f"CLIP + {label} ({key}={v:g})"] = m

    print("\nValidation summary")
    for name, m in summary.items():
        print(f"  {name:38s} {format_metrics(m)}")
    print(f"Saved to {OUT}/")


if __name__ == "__main__":
    main()
