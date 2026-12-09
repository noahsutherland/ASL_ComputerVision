"""Shared helpers for check_preprocess.py, train.py and evaluate.py.

Wraps the team's dataset.py / preprocess_landmarks.py without changing them.
"""
from __future__ import annotations

import csv
import inspect
import os
import sys
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from dataset import SignDataset  # noqa: E402

VAL_NAMES = ("val", "valid", "validation", "dev")


# ---------------------------------------------------------------------------
# labels.csv
# ---------------------------------------------------------------------------
def read_labels(path: str) -> List[Dict[str, str]]:
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def split_names(rows) -> Tuple[str, str, str]:
    names = OrderedDict.fromkeys(r["split"] for r in rows)
    val = next((n for n in names if n.lower() in VAL_NAMES), None)
    if "train" not in names or "test" not in names or val is None:
        raise SystemExit(f"expected train / val / test splits in labels.csv, found {list(names)}")
    return "train", val, "test"


def build_vocab(rows) -> List[str]:
    """Index i -> gloss, taken from the label and gloss columns of labels.csv."""
    by_label: Dict[int, str] = {}
    for r in rows:
        lab, g = int(r["label"]), r["gloss"]
        if by_label.setdefault(lab, g) != g:
            raise SystemExit(f"label {lab} maps to both {by_label[lab]!r} and {g!r} in labels.csv")
    n = max(by_label) + 1
    missing = [i for i in range(n) if i not in by_label]
    if missing:
        raise SystemExit(f"labels.csv has no rows for label ids {missing}")
    return [by_label[i] for i in range(n)]


# ---------------------------------------------------------------------------
# Dataset access
# ---------------------------------------------------------------------------
def make_dataset(labels_csv: str, split: str, root: str = ".", augment: bool = False):
    params = inspect.signature(SignDataset.__init__).parameters
    kw = {}
    if "root" in params:
        kw["root"] = root
    if "augment" in params:
        kw["augment"] = augment
    return SignDataset(labels_csv, split, **kw)


def unpack(item):
    """Accept (x, y, ...) tuples or {'x'/'features': ..., 'y'/'label': ...} dicts."""
    if isinstance(item, dict):
        x = next(item[k] for k in ("x", "features", "input", "inputs") if k in item)
        y = next(item[k] for k in ("y", "label", "labels", "target") if k in item)
        return x, y
    return item[0], item[1]


def as_np(x) -> np.ndarray:
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def feature_stats(ds, min_std: float = 1e-3):
    """Per-feature mean/std over every frame of every clip, using exactly what
    the dataset returns (so it matches the training input)."""
    s = ss = None
    n = 0
    for i in range(len(ds)):
        x = as_np(unpack(ds[i])[0]).astype(np.float64)
        x = x.reshape(-1, x.shape[-1])
        s = x.sum(0) if s is None else s + x.sum(0)
        ss = (x ** 2).sum(0) if ss is None else ss + (x ** 2).sum(0)
        n += x.shape[0]
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 0.0))
    return mean.astype(np.float32), np.where(std < min_std, 1.0, std).astype(np.float32)

def looks_normalized(mean: np.ndarray, std: np.ndarray) -> bool:
    """True if the dataset output already looks z-scored (mean ~0, std ~1)."""
    return float(np.abs(mean).mean()) < 0.1 and 0.8 < float(np.median(std)) < 1.2


class Normalizer:
    def __init__(self, mean=None, std=None):
        self.enabled = mean is not None
        if self.enabled:
            self.mean = torch.as_tensor(np.asarray(mean), dtype=torch.float32)
            self.std = torch.as_tensor(np.asarray(std), dtype=torch.float32)

    def to(self, device):
        if self.enabled:
            self.mean, self.std = self.mean.to(device), self.std.to(device)
        return self

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std if self.enabled else x

    def to_extra(self) -> Optional[Dict[str, List[float]]]:
        if not self.enabled:
            return None
        return {"mean": self.mean.cpu().tolist(), "std": self.std.cpu().tolist()}

    @classmethod
    def from_extra(cls, d) -> "Normalizer":
        return cls(d["mean"], d["std"]) if d else cls()


def batch_xy(batch, device):
    x, y = unpack(batch)
    x = torch.as_tensor(x, dtype=torch.float32).to(device, non_blocking=True)
    y = torch.as_tensor(y, dtype=torch.long).to(device, non_blocking=True)
    return x, y


def preprocess_config_dict() -> Optional[dict]:
    """Defaults of PreprocessConfig, stored in the checkpoint for the live demo."""
    try:
        from dataclasses import asdict, is_dataclass
        from preprocess_landmarks import PreprocessConfig
        cfg = PreprocessConfig()
        return asdict(cfg) if is_dataclass(cfg) else dict(vars(cfg))
    except Exception:
        return None


def expected_feature_dim() -> Optional[int]:
    try:
        from preprocess_landmarks import PreprocessConfig
        fd = PreprocessConfig().feature_dim
        return int(fd() if callable(fd) else fd)
    except Exception:
        return None
