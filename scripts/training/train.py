"""Step 2: train the GRU sign classifier.

    python scripts/training/train.py --out-dir runs/gru_baseline

Saves to --out-dir:
    best.pt      checkpoint with the best validation accuracy (use this one)
    last.pt      latest epoch (for resuming / inspection)
    history.csv  per-epoch loss and accuracy
    config.json  the arguments used

AdamW + cross-entropy with label smoothing, linear warmup then cosine decay,
gradient clipping, early stopping on validation top-1 accuracy.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils import (Normalizer, as_np, batch_xy, build_vocab, feature_stats,  # noqa: E402
                        looks_normalized, make_dataset, preprocess_config_dict, read_labels,
                        split_names, unpack)
from model import build_model, count_params, save_checkpoint  # noqa: E402


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(model, loader, norm, device, loss_fn, optimizer=None, clip=1.0):
    train = optimizer is not None
    model.train(train)
    tot_loss, n, top1, top5 = 0.0, 0, 0, 0
    with torch.set_grad_enabled(train):
        for batch in loader:
            x, y = batch_xy(batch, device)
            logits = model(norm(x))
            loss = loss_fn(logits, y)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), clip)
                optimizer.step()
            k = min(5, logits.size(1))
            pred = logits.topk(k, dim=1).indices
            top1 += (pred[:, 0] == y).sum().item()
            top5 += (pred == y[:, None]).any(1).sum().item()
            tot_loss += loss.item() * len(y)
            n += len(y)
    return tot_loss / n, top1 / n, top5 / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default="scripts/training/artifacts/labels.csv")
    p.add_argument("--root", default=".")
    p.add_argument("--out-dir", default="runs/gru_baseline")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=5, help="warmup epochs")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--class-weights", action="store_true",
                   help="weight the loss by inverse class frequency (if glosses are imbalanced)")
    p.add_argument("--no-normalize", action="store_true",
                   help="skip per-feature z-scoring (auto-skipped if the dataset already does it)")
    # model size
    p.add_argument("--proj-dim", type=int, default=128)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--num-workers", type=int,
                   default=min(4, int(os.environ.get("SLURM_CPUS_PER_TASK", 4))))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "config.json"), "w") as fh:
        json.dump(vars(args), fh, indent=2)

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    print(f"device: {device}")

    rows = read_labels(args.labels)
    train_split, val_split, _ = split_names(rows)
    vocab = build_vocab(rows)

    train_ds = make_dataset(args.labels, train_split, args.root, augment=True)
    train_plain = make_dataset(args.labels, train_split, args.root, augment=False)
    val_ds = make_dataset(args.labels, val_split, args.root, augment=False)
    seq_len, feat_dim = as_np(unpack(val_ds[0])[0]).shape
    print(f"train {len(train_ds)} | val {len(val_ds)} | {len(vocab)} glosses | "
          f"input {seq_len}x{feat_dim}")

    # Normalization stats from un-augmented training clips only
    norm = Normalizer()
    if not args.no_normalize:
        mean, std = feature_stats(train_plain)
        if looks_normalized(mean, std):
            print("dataset output is already normalized; skipping extra z-scoring")
        else:
            norm = Normalizer(mean, std)
            print("z-scoring features with training-set mean/std (saved in the checkpoint)")
    norm.to(device)

    model = build_model(feature_dim=feat_dim, num_classes=len(vocab), proj_dim=args.proj_dim,
                        hidden=args.hidden, layers=args.layers, dropout=args.dropout).to(device)
    print(f"model parameters: {count_params(model):,}")

    weight = None
    if args.class_weights:
        counts = np.bincount([int(r["label"]) for r in rows if r["split"] == train_split],
                             minlength=len(vocab)).astype(np.float32)
        w = counts.sum() / (len(vocab) * np.maximum(counts, 1))
        weight = torch.tensor(w, dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weight, label_smoothing=args.label_smoothing)
    eval_loss_fn = nn.CrossEntropyLoss()

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                     pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(epoch):
        if epoch < args.warmup:
            return (epoch + 1) / args.warmup
        t = (epoch - args.warmup) / max(1, args.epochs - args.warmup)
        return 0.5 * (1 + math.cos(math.pi * min(t, 1.0)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    extra = {
        "seq_len": int(seq_len),
        "normalizer": norm.to_extra(),
        "preprocess_config": preprocess_config_dict(),
        "labels_csv": args.labels,
        "train_args": vars(args),
    }

    hist_path = os.path.join(args.out_dir, "history.csv")
    with open(hist_path, "w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "lr", "train_loss", "train_acc",
                                 "val_loss", "val_top1", "val_top5", "seconds"])

    best_acc, best_loss, best_epoch, bad = -1.0, float("inf"), -1, 0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr_loss, tr_acc, _ = run_epoch(model, train_loader, norm, device, loss_fn, optimizer)
        va_loss, va_top1, va_top5 = run_epoch(model, val_loader, norm, device, eval_loss_fn)
        scheduler.step()
        dt = time.time() - t0

        with open(hist_path, "a", newline="") as fh:
            csv.writer(fh).writerow([epoch, f"{lr:.2e}", f"{tr_loss:.4f}", f"{tr_acc:.4f}",
                                     f"{va_loss:.4f}", f"{va_top1:.4f}", f"{va_top5:.4f}", f"{dt:.1f}"])

        improved = va_top1 > best_acc or (va_top1 == best_acc and va_loss < best_loss)
        metrics = {"val_top1": va_top1, "val_top5": va_top5, "val_loss": va_loss,
                   "train_acc": tr_acc}
        save_checkpoint(os.path.join(args.out_dir, "last.pt"), model, vocab,
                        optimizer=optimizer, epoch=epoch, metrics=metrics, extra=extra)
        if improved:
            best_acc, best_loss, best_epoch, bad = va_top1, va_loss, epoch, 0
            save_checkpoint(os.path.join(args.out_dir, "best.pt"), model, vocab,
                            epoch=epoch, metrics=metrics, extra=extra)
        else:
            bad += 1

        print(f"epoch {epoch:3d} | lr {lr:.1e} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
              f"val loss {va_loss:.3f} top1 {va_top1:.3f} top5 {va_top5:.3f} | {dt:.0f}s"
              f"{'  *' if improved else ''}", flush=True)

        if bad >= args.patience:
            print(f"no improvement for {args.patience} epochs, stopping early")
            break

    print(f"\nbest val top-1 {best_acc:.3f} at epoch {best_epoch}")
    print(f"checkpoint: {os.path.join(args.out_dir, 'best.pt')}")
    print(f"next: python scripts/training/evaluate.py --ckpt {os.path.join(args.out_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
