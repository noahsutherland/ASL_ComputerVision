"""PyTorch Dataset for ASL Citizen landmark clips. (next step is building the model then dataloader)
 
Reads labels.csv (made by build_labels.py), loads each clip's raw (T, 150)
landmarks once into memory, and runs preprocess() every time a clip is
requested, so training clips get a fresh random augmentation each epoch.
 
Optionally standardizes features with a mean/std computed on the TRAIN split
(saved to artifacts/feature_stats.npz so the live demo can reuse it).
 
Quick self-test (run from the repo root):
    python scripts/training/dataset.py
"""
import argparse
import os
import sys
import time
 
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
 
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_landmarks import PreprocessConfig, load_npz, preprocess  # noqa: E402
 
ARTIFACTS = "scripts/training/artifacts"
 
 
class SignDataset(Dataset):
    """One item = (features (seq_len, feature_dim) float32 tensor, label int)."""
 
    def __init__(self, labels_csv, split, root=".", cfg=None, augment=False,
                 stats=None, seed=0):
        self.cfg = cfg or PreprocessConfig()
        self.augment = augment
        self.stats = stats          # (mean, std) arrays of shape (feature_dim,) or None
        self.seed = seed
        self.rng = None             # created lazily, once per DataLoader worker
 
        df = pd.read_csv(labels_csv)
        df = df[df["split"] == split].reset_index(drop=True)
        if df.empty:
            raise ValueError(f"no rows with split == '{split}' in {labels_csv}")
 
        # Load every clip into memory once. 40 glosses ~ 1,240 clips ~ under 100 MB,
        # so this is cheap and avoids re-reading .npz files every epoch.
        self.raw, self.labels, self.files = [], [], []
        skipped = 0
        for row in df.itertuples():
            path = os.path.join(root, row.npz_path)
            try:
                lm, _ = load_npz(path)
            except Exception as e:
                print(f"  skip {path}: {e}")
                skipped += 1
                continue
            self.raw.append(lm)
            self.labels.append(int(row.label))
            self.files.append(row.npz_path)
        if skipped:
            print(f"[{split}] skipped {skipped} unreadable files")
 
    def __len__(self):
        return len(self.raw)
 
    def _get_rng(self):
        # Each DataLoader worker gets its own copy of the dataset, and PyTorch gives
        # each worker a different seed every epoch. Seeding from it means workers
        # never produce identical augmentations.
        if self.rng is None:
            self.rng = np.random.default_rng((torch.initial_seed() + self.seed) % 2**32)
        return self.rng
 
    def features(self, i, augment=None):
        """Preprocessed (seq_len, feature_dim) numpy array for clip i, before standardizing."""
        aug = self.augment if augment is None else augment
        return preprocess(self.raw[i], self.cfg, augment=aug,
                          rng=self._get_rng() if aug else None)
 
    def __getitem__(self, i):
        x = self.features(i)
        if self.stats is not None:
            mean, std = self.stats
            x = (x - mean) / std
        return torch.from_numpy(x.astype(np.float32)), self.labels[i]
 
    def class_counts(self, num_classes):
        return np.bincount(self.labels, minlength=num_classes)
 
 
# ---- feature standardization ---------------------------------------------------
def compute_stats(train_ds, min_std=1e-3):
    """Per-feature mean/std over every frame of every TRAIN clip, without augmentation.
 
    Features that are (almost) constant, like the wrist's z (MediaPipe measures hand
    depth relative to the wrist, so it is always ~0), keep std = 1 instead of a tiny
    number. Dividing by a tiny std would blow augmentation noise up to huge values.
    """
    frames = np.concatenate([train_ds.features(i, augment=False) for i in range(len(train_ds))])
    mean = frames.mean(axis=0)
    std = frames.std(axis=0)
    std = np.where(std < min_std, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)
 
 
def save_stats(path, mean, std):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez(path, mean=mean, std=std)
 
 
def load_stats(path):
    d = np.load(path)
    return d["mean"], d["std"]
 
 
# ---- self-test -------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--labels", default=os.path.join(ARTIFACTS, "labels.csv"))
    p.add_argument("--vocab", default=os.path.join(ARTIFACTS, "vocab.json"))
    p.add_argument("--root", default=".")
    args = p.parse_args()
 
    import json
    with open(args.vocab) as f:
        vocab = json.load(f)
    num_classes = len(vocab)
    names = {v: k for k, v in vocab.items()}
 
    t = time.time()
    train = SignDataset(args.labels, "train", args.root, augment=True)
    val = SignDataset(args.labels, "val", args.root)
    test = SignDataset(args.labels, "test", args.root)
    print(f"loaded in {time.time() - t:.1f}s  train={len(train)}  val={len(val)}  test={len(test)}")
 
    for name, ds in [("train", train), ("val", val), ("test", test)]:
        c = ds.class_counts(num_classes)
        print(f"  {name:5s} clips per class: min {c.min()} ({names[int(c.argmin())]}), "
              f"max {c.max()}, mean {c.mean():.1f}")
 
    mean, std = compute_stats(train)
    train.stats = val.stats = test.stats = (mean, std)
 
    x, y = train[0]
    print(f"sample: shape {tuple(x.shape)}, dtype {x.dtype}, label {y} ({names[y]})")
    print(f"  finite: {bool(torch.isfinite(x).all())}")
 
    # After standardizing, un-augmented clips should average about mean 0 / std 1.
    # Augmented train clips will be a bit wider; if their std is several times
    # larger, the augmentation is stronger than the real variation in the data.
    v = np.stack([np.asarray(val[i][0]) for i in range(len(val))])
    a = np.stack([np.asarray(train[i][0]) for i in range(len(train))])
    print(f"  val   (no augmentation): mean {v.mean():.3f}, std {v.std():.3f}")
    print(f"  train (augmented):       mean {a.mean():.3f}, std {a.std():.3f}")
 
    t = time.time()
    for i in range(min(200, len(train))):
        train[i]
    print(f"augmented preprocessing: {(time.time() - t) / min(200, len(train)) * 1000:.2f} ms per clip")
 
    # Same clip twice should differ (augmentation on) for train, match for val.
    a, b = train[0][0], train[0][0]
    print(f"train augmentation varies: {not torch.equal(a, b)}")
    print(f"val is deterministic:      {torch.equal(val[0][0], val[0][0])}")
 
 
if __name__ == "__main__":
    main()
 