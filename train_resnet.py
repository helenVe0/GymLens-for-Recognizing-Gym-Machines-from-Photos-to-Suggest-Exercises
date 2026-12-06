"""Fine-tune an ImageNet-pretrained ResNet-50 on the train split (proposed model).

    python train_resnet.py               # full run with the defaults below
    python train_resnet.py --epochs 1    # quick check that everything works

The last layer is replaced by one output per class in classes.json and the whole
network is fine-tuned (backbone at --lr, new layer at --lr x --head-lr-mult) with
the augmentations from the proposal: random crops, rotations, flips and
brightness/colour changes. Validation is used only to pick the epoch: the
checkpoint with the best validation macro-F1 is saved to runs/resnet50/best.pt,
and training stops early after --patience epochs without improvement.
The test set is not used.
"""
import argparse
import csv
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models
from torchvision import transforms as T

from common import (IMAGENET_MEAN, IMAGENET_STD, RUNS, ImageDataset, classification_metrics,
                    format_metrics, load_classes, pick_device, read_split, save_json, set_seed)


def build_transforms(img_size):
    train = T.Compose([
        T.RandomApply([T.RandomRotation(15, interpolation=T.InterpolationMode.BILINEAR)], p=0.5),
        T.RandomResizedCrop(img_size, scale=(0.35, 1.0)),  # framing / distance
        T.RandomHorizontalFlip(),
        T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),  # dim / odd lighting
        T.RandomGrayscale(p=0.05),
        T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.2),  # slight camera shake
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    val = T.Compose([
        T.Resize(round(img_size * 256 / 224)),
        T.CenterCrop(img_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train, val


def build_model(num_classes):
    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def warmup_cosine(warmup_steps, total_steps):
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return factor


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device, amp, memory_format):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=memory_format)
        y = y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
            loss = criterion(logits, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        seen += len(y)
    return total_loss / seen, correct / seen


@torch.no_grad()
def predict(model, loader, device, amp, memory_format):
    model.eval()
    all_logits, all_labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True, memory_format=memory_format)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            all_logits.append(model(x).float().cpu())
        all_labels.append(y)
    return torch.cat(all_logits), torch.cat(all_labels)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=40, help="maximum epochs")
    ap.add_argument("--patience", type=int, default=10, help="stop after this many epochs without val improvement")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4, help="learning rate for the pretrained backbone")
    ap.add_argument("--head-lr-mult", type=float, default=10.0, help="new last layer learns this much faster")
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.1)
    ap.add_argument("--warmup-epochs", type=int, default=2)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--no-class-weights", action="store_true",
                    help="plain cross-entropy instead of weighting rare classes up")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--device", default="auto", help="auto | cuda | cuda:1 | mps | cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(RUNS / "resnet50"))
    args = ap.parse_args()

    set_seed(args.seed)
    device = pick_device(args.device)
    amp = device.type == "cuda"  # bfloat16 mixed precision on NVIDIA GPUs
    memory_format = torch.channels_last if device.type == "cuda" else torch.contiguous_format
    torch.backends.cudnn.benchmark = True
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    classes = load_classes()
    C = len(classes)
    train_rows, val_rows = read_split(classes)
    train_tf, val_tf = build_transforms(args.img_size)
    train_ds = ImageDataset(train_rows, classes, train_tf)
    val_ds = ImageDataset(val_rows, classes, val_tf)
    loader_kw = dict(num_workers=args.workers, pin_memory=device.type == "cuda",
                     persistent_workers=args.workers > 0)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=len(train_ds) > args.batch_size,
                              generator=torch.Generator().manual_seed(args.seed), **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=64, **loader_kw)

    counts = np.bincount(train_ds.labels, minlength=C)
    print(f"{len(train_ds)} train / {len(val_ds)} val images, {C} classes, device {device}"
          f"{' (bf16 mixed precision)' if amp else ''}")
    print("train images per class: " + ", ".join(f"{c} {n}" for c, n in zip(classes, counts)))

    model = build_model(C).to(device, memory_format=memory_format)
    class_weights = None
    if not args.no_class_weights:  # weight = N / (C * n_class): every class counts the same in the loss
        class_weights = torch.tensor(counts.sum() / (C * np.maximum(counts, 1)),
                                     dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)

    head_params = list(model.fc.parameters())
    head_ids = {id(p) for p in head_params}
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if id(p) not in head_ids], "lr": args.lr},
        {"params": head_params, "lr": args.lr * args.head_lr_mult},
    ], weight_decay=args.weight_decay)
    steps = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(args.warmup_epochs * steps, args.epochs * steps))

    history, best, bad_epochs = [], None, 0
    start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, scheduler,
                                                device, amp, memory_format)
        logits, labels = predict(model, val_loader, device, amp, memory_format)
        val_loss = F.cross_entropy(logits, labels).item()
        m = classification_metrics(labels.numpy(), logits.numpy(), C)
        secs = time.time() - t0

        improved = best is None or m["macro_f1"] > best["val_metrics"]["macro_f1"] + 1e-4 or (
            abs(m["macro_f1"] - best["val_metrics"]["macro_f1"]) <= 1e-4 and val_loss < best["val_loss"])
        if improved:
            best = {"epoch": epoch, "val_loss": val_loss, "val_metrics": m}
            torch.save({"arch": "resnet50", "classes": classes, "img_size": args.img_size,
                        "mean": IMAGENET_MEAN, "std": IMAGENET_STD, **best, "args": vars(args),
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}},
                       out / "best.pt")
            bad_epochs = 0
        else:
            bad_epochs += 1

        history.append({"epoch": epoch, "seconds": round(secs, 1),
                        "lr_backbone": optimizer.param_groups[0]["lr"],
                        "train_loss": train_loss, "train_acc": train_acc, "val_loss": val_loss, **m})
        with open(out / "history.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(history[0]))
            w.writeheader()
            w.writerows(history)

        eta = (time.time() - start) / epoch * (args.epochs - epoch)
        print(f"epoch {epoch:3d}/{args.epochs} | train loss {train_loss:.3f} acc {train_acc:.3f} | "
              f"val loss {val_loss:.3f} {format_metrics(m)} | {secs:.1f}s, at most {eta / 60:.1f} min left"
              + ("  * saved" if improved else ""))
        if bad_epochs >= args.patience:
            print(f"No validation improvement for {args.patience} epochs: stopping early.")
            break

    minutes = (time.time() - start) / 60
    save_json({"method": "resnet50_finetune", "classes": classes, "best_epoch": best["epoch"],
               "epochs_run": len(history), "minutes": round(minutes, 2), "val_loss": best["val_loss"],
               "val_metrics": best["val_metrics"], "train_counts": dict(zip(classes, counts.tolist())),
               "args": vars(args)}, out / "config.json")
    print(f"\nDone in {minutes:.1f} min. Best epoch {best['epoch']}: {format_metrics(best['val_metrics'])}")
    print(f"Checkpoint: {out / 'best.pt'}")


if __name__ == "__main__":
    main()
