"""Step 1: sanity-check preprocessing before training.

    python scripts/training/check_preprocess.py

Checks every clip in every split:
  - output shape is (48, feature_dim) and the same for every clip
  - no NaN / inf values, labels in range
  - val/test clips come out identical every time (no augmentation)
  - train clips come out different on repeated calls (augmentation is on)
  - no participant appears in more than one split
and prints feature statistics (to see whether the dataset already normalizes).
Exits with code 1 if any check fails.
"""
from __future__ import annotations

import argparse
import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_utils import (as_np, build_vocab, expected_feature_dim, feature_stats,  # noqa: E402
                        looks_normalized, make_dataset, read_labels, split_names, unpack)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default="scripts/training/artifacts/labels.csv")
    p.add_argument("--root", default=".")
    p.add_argument("--repeat-checks", type=int, default=20)
    args = p.parse_args()

    rows = read_labels(args.labels)
    splits = split_names(rows)
    vocab = build_vocab(rows)
    fails = []

    def check(ok, msg):
        print(f"  [{'PASS' if ok else 'FAIL'}] {msg}")
        if not ok:
            fails.append(msg)

    print(f"labels.csv: {len(rows)} rows, {len(vocab)} glosses, splits {splits}")
    missing = [r["npz_path"] for r in rows if not os.path.exists(os.path.join(args.root, r["npz_path"]))]
    check(not missing, f"every npz_path exists ({len(missing)} missing)")
    for m in missing[:5]:
        print(f"      missing: {m}")

    parts = {s: {r["participant"] for r in rows if r["split"] == s} for s in splits}
    overlap = (parts[splits[0]] & parts[splits[1]]) | (parts[splits[0]] & parts[splits[2]]) \
        | (parts[splits[1]] & parts[splits[2]])
    check(not overlap, f"no participant in more than one split {sorted(overlap)[:5] if overlap else ''}")

    exp_dim = expected_feature_dim()
    shapes = set()
    for split in splits:
        print(f"\n== {split} ==")
        ds = make_dataset(args.labels, split, args.root, augment=False)
        n_rows = sum(r["split"] == split for r in rows)
        check(len(ds) == n_rows, f"dataset length {len(ds)} matches labels.csv ({n_rows})")

        bad_vals, bad_labels, counts = [], [], np.zeros(len(vocab), int)
        for i in range(len(ds)):
            x, y = unpack(ds[i])
            x, y = as_np(x), int(as_np(y))
            shapes.add(tuple(x.shape))
            if not np.isfinite(x).all():
                bad_vals.append(i)
            if not 0 <= y < len(vocab):
                bad_labels.append(i)
            else:
                counts[y] += 1
        check(not bad_vals, f"no NaN/inf values ({len(bad_vals)} bad clips)")
        check(not bad_labels, f"labels within 0..{len(vocab) - 1} ({len(bad_labels)} bad)")
        print(f"      clips per gloss: min {counts.min()}, max {counts.max()}, "
              f"empty glosses: {[vocab[i] for i in np.where(counts == 0)[0]]}")

        idx = random.sample(range(len(ds)), min(args.repeat_checks, len(ds)))
        same = all(np.array_equal(as_np(unpack(ds[i])[0]), as_np(unpack(ds[i])[0])) for i in idx)
        check(same, "un-augmented output is identical on repeated calls")

        if split == splits[0]:
            ds_aug = make_dataset(args.labels, split, args.root, augment=True)
            diff = sum(not np.allclose(as_np(unpack(ds_aug[i])[0]), as_np(unpack(ds_aug[i])[0]))
                       for i in idx)
            check(diff >= len(idx) * 0.8, f"augmentation changes train clips ({diff}/{len(idx)} differ)")
            fin = all(np.isfinite(as_np(unpack(ds_aug[i])[0])).all() for i in idx)
            check(fin, "augmented clips are finite")

            mean, std = feature_stats(ds)
            x0 = as_np(unpack(ds[0])[0])
            zero_frac = float((np.abs(x0).sum(-1) == 0).mean())
            print(f"      feature mean |avg| {np.abs(mean).mean():.3f}, "
                  f"std median {np.median(std):.3f} (min {std.min():.4f}, max {std.max():.3f})")
            print(f"      dataset output already normalized: {looks_normalized(mean, std)}")
            print(f"      all-zero frames in first clip: {zero_frac:.0%}")

    print()
    check(len(shapes) == 1, f"every clip has the same shape {sorted(shapes)}")
    if exp_dim is not None and shapes:
        check(list(shapes)[0][-1] == exp_dim, f"feature dim matches PreprocessConfig ({exp_dim})")

    print(f"\n{'ALL CHECKS PASSED' if not fails else f'{len(fails)} CHECK(S) FAILED'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
