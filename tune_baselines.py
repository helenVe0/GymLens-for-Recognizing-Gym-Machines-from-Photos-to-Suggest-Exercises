"""Cross-validated tuning of the CLIP baselines, then the final fits.

    python tune_baselines.py

Uses the same 5 folds over all train+val photos as tune_resnet.py (stratified
by class, related photos kept together) and ranks settings by mean macro-F1:

  CLIP model         ViT-B/32 and ViT-L/14 (OpenAI weights), for every method
  zero-shot CLIP     prompt set: simple | names | ensemble (train_baselines.class_prompts)
  CLIP + kNN         k = 1..21, votes similarity-weighted | uniform
  linear regression  alpha = 13 values from 0.001 to 10, class weights balanced | none

The best setting of each method is then fit twice, in the same format as
train_baselines.py:
  runs/<method>/        on the train split; config.json also has the scores on
                        the validation split
  runs/final/<method>/  on all train+val photos: the final model for evaluate.py
The best setting with each other CLIP model (ViT-B/32) is saved the same way to
<method>_vitb32/, so the report can show the baselines with the small CLIP too.
All results: runs/tune/baselines_cv.csv. The test set is not used.
"""
import argparse
import csv
import json

import joblib
import numpy as np
import open_clip
import torch
from sklearn.linear_model import RidgeClassifier

from common import (RUNS, classification_metrics, cv_folds, format_metrics, load_classes, pick_device,
                    read_split, save_json, set_seed)
from train_baselines import KNN_KS, image_features, knn_scores, linear_scores, text_classifier

CLIP_MODELS = [("ViT-B-32-quickgelu", "openai"), ("ViT-L-14-quickgelu", "openai")]
PROMPT_SETS = ["simple", "names", "ensemble"]
KNN_VOTES = ["similarity", "uniform"]
ALPHAS = [float(a) for a in np.logspace(-3, 1, 13)]
CLASS_WEIGHTS = ["balanced", None]
METRICS = ["accuracy", "top3_accuracy", "macro_f1", "balanced_accuracy"]
# what train_baselines.py used before tuning, marked in the printout for comparison
PREVIOUS = {"zeroshot": ("ViT-B-32-quickgelu", {"prompts": "ensemble"}),
            "knn": ("ViT-B-32-quickgelu", {"k": 15, "vote": "similarity"}),
            "linear": ("ViT-B-32-quickgelu", {"alpha": 0.1, "class_weight": "balanced"})}
NAMES = {"zeroshot": "zero-shot CLIP", "knn": "CLIP + kNN", "linear": "CLIP + linear regression"}
RUN_DIRS = {"zeroshot": "zeroshot_clip", "knn": "knn_clip", "linear": "linear_regression_clip"}


def same_params(a, b):
    return a.keys() == b.keys() and all(
        np.isclose(a[k], b[k]) if isinstance(a[k], float) else a[k] == b[k] for k in a)


def clip_tag(clip_name):
    return clip_name.split("-quickgelu")[0].replace("-", "").lower()  # ViT-B-32-quickgelu -> vitb32


def params_text(p):
    return ", ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in p.items())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    classes = load_classes()
    C = len(classes)
    train_rows, val_rows = read_split(classes)
    pool = sorted(train_rows + val_rows, key=lambda r: r["path"])
    at = {r["path"]: i for i, r in enumerate(pool)}
    folds = [([at[r["path"]] for r in tr], [at[r["path"]] for r in va])
             for tr, va in cv_folds(pool, args.folds, args.seed)]
    train_idx = [at[r["path"]] for r in train_rows]
    val_idx = [at[r["path"]] for r in val_rows]
    print(f"{len(pool)} photos, {args.folds} folds, device {device}")

    results, clip_data = [], {}
    for clip_name, pretrained in CLIP_MODELS:
        model, _, preprocess = open_clip.create_model_and_transforms(clip_name, pretrained=pretrained, device=device)
        model.eval()
        X, y = image_features(model, preprocess, pool, classes, device, args.batch_size, args.workers,
                              f"{clip_name} features")
        tokenizer = open_clip.get_tokenizer(clip_name)
        texts = {ps: text_classifier(model, tokenizer, classes, device, ps) for ps in PROMPT_SETS}
        clip_data[clip_name] = {"pretrained": pretrained, "X": X, "y": y, "texts": texts,
                                "logit_scale": float(model.logit_scale.detach().exp())}
        del model
        torch.cuda.empty_cache()

        def add(method, params, score_fn):
            per_fold = [classification_metrics(y[va], score_fn(tr, va), C) for tr, va in folds]
            row = {"method": method, "clip_model": clip_name, "params": params}
            for m in METRICS:
                row[f"{m}_mean"] = float(np.mean([f[m] for f in per_fold]))
                row[f"{m}_std"] = float(np.std([f[m] for f in per_fold]))
            results.append(row)

        for ps in PROMPT_SETS:
            W = texts[ps][0]
            add("zeroshot", {"prompts": ps}, lambda tr, va: X[va] @ W.T)
        for vote in KNN_VOTES:
            for k in KNN_KS:
                add("knn", {"k": k, "vote": vote},
                    lambda tr, va: knn_scores(X[tr], y[tr], X[va], k, C, vote))
        for cw in CLASS_WEIGHTS:
            for a in ALPHAS:
                add("linear", {"alpha": a, "class_weight": cw},
                    lambda tr, va: linear_scores(RidgeClassifier(alpha=a, class_weight=cw).fit(X[tr], y[tr]),
                                                 X[va], C))

    out_dir = RUNS / "tune"
    out_dir.mkdir(parents=True, exist_ok=True)
    results.sort(key=lambda r: (r["method"], -r["macro_f1_mean"]))
    with open(out_dir / "baselines_cv.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows({**r, "params": params_text(r["params"])} for r in results)

    summary = {}
    for method in ("zeroshot", "knn", "linear"):
        ranked = [r for r in results if r["method"] == method]
        print(f"\n{NAMES[method]}: {len(ranked)} settings, top 5 by mean macro-F1 over {args.folds} folds")
        prev_clip, prev_params = PREVIOUS[method]
        for i, r in enumerate(ranked, 1):
            is_prev = r["clip_model"] == prev_clip and same_params(r["params"], prev_params)
            if i <= 5 or is_prev:
                print(f"  {i:3d}. {r['clip_model']:20s} {params_text(r['params']):38s} "
                      f"macro-F1 {r['macro_f1_mean']:.3f} ± {r['macro_f1_std']:.3f}  "
                      f"acc {r['accuracy_mean']:.3f}  top3 {r['top3_accuracy_mean']:.3f}"
                      + ("   <- previous default" if is_prev else ""))

        # fit the best setting on the train split (scored on the val split) and on all photos (final model);
        # the same for the best setting with each other CLIP model
        best = ranked[0]
        picks = [(best, RUN_DIRS[method])] + [
            (next(r for r in ranked if r["clip_model"] == name), f"{RUN_DIRS[method]}_{clip_tag(name)}")
            for name, _ in CLIP_MODELS if name != best["clip_model"]]
        for row, run_dir in picks:
            d = clip_data[row["clip_model"]]
            X, y, p = d["X"], d["y"], row["params"]
            base = {"method": RUN_DIRS[method], "clip_model": row["clip_model"], "clip_pretrained": d["pretrained"],
                    "classes": classes, **p, "overall_best": row is best,
                    "cv_metrics": {m: {"mean": row[f"{m}_mean"], "std": row[f"{m}_std"]} for m in METRICS}}
            for fit_on, idx, out in (("train", train_idx, RUNS / run_dir),
                                     ("train+val", list(range(len(pool))), RUNS / "final" / run_dir)):
                out.mkdir(parents=True, exist_ok=True)
                config = {**base, "fit_on": fit_on, "train_images": len(idx)}
                if method == "zeroshot":  # nothing to fit: the same text weights in both folders
                    W, prompts = d["texts"][p["prompts"]]
                    np.save(out / "text_weights.npy", W)
                    config.update(logit_scale=d["logit_scale"], prompts_used=prompts)
                    score = lambda Q: Q @ W.T
                elif method == "knn":
                    np.savez(out / "train_features.npz", features=X[idx], labels=y[idx])
                    score = lambda Q: knn_scores(X[idx], y[idx], Q, p["k"], C, p["vote"])
                else:
                    clf = RidgeClassifier(alpha=p["alpha"], class_weight=p["class_weight"]).fit(X[idx], y[idx])
                    joblib.dump(clf, out / "model.joblib")
                    score = lambda Q: linear_scores(clf, Q, C)
                if fit_on == "train":
                    config["val_metrics"] = val_m = classification_metrics(y[val_idx], score(X[val_idx]), C)
                    if row is best:
                        summary[method] = config
                save_json(config, out / "config.json")
            print(f"  -> saved {run_dir}/ and final/{run_dir}/ ({row['clip_model']}, {params_text(p)}); "
                  f"val split: {format_metrics(val_m)}")

    save_json({m: {k: v for k, v in c.items() if k not in ("classes", "prompts_used")}
               for m, c in summary.items()}, out_dir / "baselines_best.json")
    print(f"\nAll settings: {out_dir / 'baselines_cv.csv'}")


if __name__ == "__main__":
    main()
