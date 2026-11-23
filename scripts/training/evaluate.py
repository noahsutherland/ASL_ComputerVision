"""Step 4: evaluate a trained checkpoint on the held-out test signers.

    python scripts/training/evaluate.py --ckpt runs/gru_baseline/best.pt

Writes to <ckpt dir>/eval_test/:
    metrics.json            top-1, top-5, macro accuracy, counts
    per_gloss.csv           accuracy per gloss, worst first
    per_participant.csv     accuracy per test signer
    confusion_matrix.csv    rows = true gloss, columns = predicted gloss
    confusion_matrix.png    (if matplotlib is installed)
    predictions.csv         every clip with its true and top-5 predicted glosses
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils import (Normalizer, batch_xy, build_vocab, make_dataset, read_labels,  # noqa: E402
                        split_names)
from model import load_checkpoint  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--labels", default=None, help="defaults to the labels.csv used in training")
    p.add_argument("--root", default=".")
    p.add_argument("--split", default="test")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.ckpt, map_location=str(device))
    model.to(device)
    vocab = ckpt["vocab"]
    extra = ckpt.get("extra", {})
    norm = Normalizer.from_extra(extra.get("normalizer")).to(device)
    labels_csv = args.labels or extra.get("labels_csv", "scripts/training/artifacts/labels.csv")
    out_dir = args.out_dir or os.path.join(os.path.dirname(args.ckpt), f"eval_{args.split}")
    os.makedirs(out_dir, exist_ok=True)

    rows = read_labels(labels_csv)
    if build_vocab(rows) != vocab:
        print("WARNING: labels.csv glosses differ from the checkpoint vocab; results may be wrong")
    split = args.split if args.split != "val" else split_names(rows)[1]
    split_rows = [r for r in rows if r["split"] == split]

    ds = make_dataset(labels_csv, split, args.root, augment=False)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)

    ys, top5s = [], []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            x, y = batch_xy(batch, device)
            logits = model(norm(x))
            top5s.append(logits.topk(min(5, logits.size(1)), dim=1).indices.cpu())
            ys.append(y.cpu())
    y = torch.cat(ys).numpy()
    top5 = torch.cat(top5s).numpy()
    pred = top5[:, 0]
    n_cls = len(vocab)

    top1_acc = float((pred == y).mean())
    top5_acc = float((top5 == y[:, None]).any(1).mean())

    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p_ in zip(y, pred):
        cm[t, p_] += 1
    support = cm.sum(1)
    per_cls = np.divide(np.diag(cm), support, out=np.zeros(n_cls), where=support > 0)
    macro = float(per_cls[support > 0].mean())

    # per-gloss
    with open(os.path.join(out_dir, "per_gloss.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["gloss", "accuracy", "n_clips", "most_confused_with", "times"])
        for i in np.argsort(per_cls):
            off = cm[i].copy()
            off[i] = 0
            j = int(off.argmax())
            w.writerow([vocab[i], f"{per_cls[i]:.3f}", int(support[i]),
                        vocab[j] if off[j] else "", int(off[j])])

    # confusion matrix
    with open(os.path.join(out_dir, "confusion_matrix.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["true \\ pred"] + vocab)
        for i in range(n_cls):
            w.writerow([vocab[i]] + cm[i].tolist())
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        norm_cm = cm / np.maximum(support[:, None], 1)
        fig, ax = plt.subplots(figsize=(12, 11))
        im = ax.imshow(norm_cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(n_cls), vocab, rotation=90, fontsize=7)
        ax.set_yticks(range(n_cls), vocab, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{split}: top-1 {top1_acc:.1%}, top-5 {top5_acc:.1%}")
        fig.colorbar(im, fraction=0.046)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150)
    except ImportError:
        print("matplotlib not installed; skipped confusion_matrix.png")

    # per-participant + predictions (only if dataset order matches labels.csv)
    aligned = len(split_rows) == len(y) and all(int(r["label"]) == t for r, t in zip(split_rows, y))
    if aligned:
        by_p = {}
        for r, t, p_ in zip(split_rows, y, pred):
            c = by_p.setdefault(r["participant"], [0, 0])
            c[0] += int(t == p_)
            c[1] += 1
        with open(os.path.join(out_dir, "per_participant.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["participant", "accuracy", "n_clips"])
            for k, (c, n) in sorted(by_p.items(), key=lambda kv: kv[1][0] / kv[1][1]):
                w.writerow([k, f"{c / n:.3f}", n])
        with open(os.path.join(out_dir, "predictions.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["video_file", "participant", "true", "pred", "correct", "top5"])
            for r, t, t5 in zip(split_rows, y, top5):
                w.writerow([r["video_file"], r["participant"], vocab[t], vocab[t5[0]],
                            int(t == t5[0]), " | ".join(vocab[k] for k in t5)])
    else:
        print("dataset order doesn't match labels.csv; skipped per-participant and predictions files")

    metrics = {"split": split, "n_clips": int(len(y)), "top1": top1_acc, "top5": top5_acc,
               "macro_accuracy": macro, "checkpoint": args.ckpt,
               "checkpoint_epoch": ckpt.get("epoch"), "checkpoint_val": ckpt.get("metrics")}
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)

    print(f"{split}: {len(y)} clips | top-1 {top1_acc:.1%} | top-5 {top5_acc:.1%} | "
          f"macro {macro:.1%}  (chance {1 / n_cls:.1%})")
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1], off.shape))[0]
    print("most confused (true -> predicted):")
    for i, j in pairs[:8]:
        if off[i, j] == 0:
            break
        print(f"  {vocab[i]:>14} -> {vocab[j]:<14} {off[i, j]}x")
    print(f"results in {out_dir}/")


if __name__ == "__main__":
    main()
