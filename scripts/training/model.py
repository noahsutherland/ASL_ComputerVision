"""GRU classifier for preprocessed landmark clips.

    input  (batch, seq_len=48, feature_dim=282)
      -> input projection: Linear -> LayerNorm -> GELU -> Dropout    (282 -> 128 per frame)
      -> GRU, 2 layers, bidirectional, hidden 128                    (-> 256 per frame)
      -> pool over time: mean and max, concatenated                  (-> 512 per clip)
      -> Dropout -> Linear                                           (-> num_classes logits)

Checkpoints store the config as a plain dict plus the vocab, so the live
webcam demo can rebuild the exact same model:
    model, ckpt = load_checkpoint("best.pt")
    vocab = ckpt["vocab"]

Quick self-test (run from the repo root):
    python scripts/training/model.py
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import asdict, dataclass, fields
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class ModelConfig:
    feature_dim: int = 282
    num_classes: int = 40
    proj_dim: int = 128        # size of each frame after the input projection
    hidden: int = 128          # GRU hidden size per direction
    layers: int = 2
    bidirectional: bool = True
    dropout: float = 0.3

    @classmethod
    def from_dict(cls, d: Optional[Dict[str, Any]]) -> "ModelConfig":
        """Build from a dict, ignoring keys this version doesn't know about
        (so older/newer checkpoints still load)."""
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in known})


class SignGRU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.proj = nn.Sequential(
            nn.Linear(cfg.feature_dim, cfg.proj_dim),
            nn.LayerNorm(cfg.proj_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.gru = nn.GRU(
            input_size=cfg.proj_dim,
            hidden_size=cfg.hidden,
            num_layers=cfg.layers,
            batch_first=True,                      # tensors are (batch, time, features)
            bidirectional=cfg.bidirectional,
            dropout=cfg.dropout if cfg.layers > 1 else 0.0,   # between GRU layers
        )
        out_dim = cfg.hidden * (2 if cfg.bidirectional else 1)
        self.head = nn.Sequential(
            nn.Dropout(cfg.dropout),
            nn.Linear(2 * out_dim, cfg.num_classes),   # 2x: mean-pool and max-pool
        )

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, T, feature_dim) -> logits (B, num_classes).

        mask: optional (B, T) bool, True for real frames. It only keeps padded
        frames out of the pooling. Clips are resampled to a fixed 48 frames,
        so normally leave it None.
        """
        if x.dim() != 3 or x.size(-1) != self.cfg.feature_dim:
            raise ValueError(
                f"expected (batch, frames, {self.cfg.feature_dim}), got {tuple(x.shape)}")

        h = self.proj(x)                 # (B, T, proj_dim)
        h, _ = self.gru(h)               # (B, T, out_dim): one output per frame

        if mask is None:
            mean, mx = h.mean(dim=1), h.amax(dim=1)
        else:
            m = mask.to(h.dtype).unsqueeze(-1)                          # (B, T, 1)
            mean = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            mx = h.masked_fill(m == 0, float("-inf")).amax(dim=1)
            mx = torch.nan_to_num(mx, neginf=0.0)                       # all-padding clip

        pooled = torch.cat([mean, mx], dim=1)   # (B, 2*out_dim)
        return self.head(pooled)


def build_model(cfg_dict: Optional[Dict[str, Any]] = None, **overrides) -> SignGRU:
    """Build from a plain dict (as stored in a checkpoint) or from defaults.

        build_model()                                  # defaults
        build_model(ckpt["model_config"])              # from a checkpoint
        build_model(num_classes=len(vocab))            # override fields
    """
    return SignGRU(ModelConfig.from_dict({**(cfg_dict or {}), **overrides}))


def model_config_dict(model: SignGRU) -> Dict[str, Any]:
    return asdict(model.cfg)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def save_checkpoint(
    path: str,
    model: SignGRU,
    vocab: List[str],
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: Optional[int] = None,
    metrics: Optional[Dict[str, float]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """Save weights + config + vocab.

    Only plain types (dicts, lists, numbers, tensors) are stored, so the file
    loads with torch.load(weights_only=True), the default in recent PyTorch.
    Put preprocessing settings in `extra` so the live demo can match them.
    """
    if len(vocab) != model.cfg.num_classes:
        raise ValueError(
            f"vocab has {len(vocab)} entries but model has {model.cfg.num_classes} classes")
    ckpt = {
        "model_config": model_config_dict(model),
        "state_dict": model.state_dict(),
        "vocab": list(vocab),
        "epoch": epoch,
        "metrics": metrics or {},
        "extra": extra or {},
    }
    if optimizer is not None:
        ckpt["optimizer"] = optimizer.state_dict()
    tmp = path + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, path)   # a killed job never leaves a half-written checkpoint


def load_checkpoint(path: str, map_location: str = "cpu") -> Tuple[SignGRU, Dict[str, Any]]:
    """Rebuild the model from a checkpoint. Returns (model in eval mode, checkpoint dict)."""
    try:
        ckpt = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:  # old PyTorch without weights_only
        ckpt = torch.load(path, map_location=map_location)
    model = build_model(ckpt["model_config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict(model: SignGRU, x: torch.Tensor, top_k: int = 5) -> Tuple[torch.Tensor, torch.Tensor]:
    """Softmax top-k for inference. x: (T, F) or (B, T, F). Returns (probs, indices)."""
    model.eval()
    if x.dim() == 2:
        x = x.unsqueeze(0)
    probs = torch.softmax(model(x), dim=-1)
    return probs.topk(min(top_k, probs.size(-1)), dim=-1)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
def main():
    torch.manual_seed(0)
    model = build_model()
    print(model)
    print(f"trainable parameters: {count_params(model):,}")

    x = torch.randn(8, 48, 282)
    model.train()
    out = model(x)
    print(f"forward: input {tuple(x.shape)} -> logits {tuple(out.shape)}")

    # one backward pass, to check gradients reach every layer
    out.sum().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None]
    print(f"every parameter got a gradient: {not missing}")

    model.eval()
    with torch.no_grad():
        a, b = model(x), model(x)
    print(f"eval mode is deterministic: {torch.allclose(a, b)}")

    # Untrained model on 40 balanced classes: loss should start near ln(40) = 3.69
    y = torch.randint(0, 40, (8,))
    with torch.no_grad():
        loss = nn.functional.cross_entropy(model(x), y)
    print(f"initial loss: {loss.item():.2f} (expected about 3.69)")

    # mask path runs and stays finite
    mask = torch.ones(8, 48, dtype=torch.bool)
    mask[:, 40:] = False
    with torch.no_grad():
        print(f"masked forward finite: {torch.isfinite(model(x, mask)).all().item()}")

    # wrong input size gives a clear error
    try:
        model(torch.randn(2, 48, 150))
        print("shape check: FAILED (no error raised)")
    except ValueError as e:
        print(f"shape check: ok ({e})")

    # save / load round trip, as the live demo will do it
    vocab = [f"GLOSS_{i}" for i in range(model.cfg.num_classes)]
    path = os.path.join(tempfile.mkdtemp(), "test.pt")
    save_checkpoint(path, model, vocab, epoch=0, metrics={"val_acc": 0.0},
                    extra={"seq_len": 48})
    loaded, ckpt = load_checkpoint(path)
    with torch.no_grad():
        same = torch.allclose(model(x), loaded(x), atol=1e-6)
    print(f"checkpoint round trip identical: {same and ckpt['vocab'] == vocab}")

    probs, idx = predict(loaded, x[0])
    print(f"top-5 for one clip: {[vocab[i] for i in idx[0].tolist()]}")


if __name__ == "__main__":
    main()
