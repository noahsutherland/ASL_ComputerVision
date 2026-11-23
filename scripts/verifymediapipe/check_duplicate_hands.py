"""Scan extracted landmark .npz files for frames where one physical hand was
recorded in BOTH hand slots (the "one hand detected as two" problem).
 
A frame counts as a duplicate when both hand flags are set and the two hands'
landmarks sit almost on top of each other (mean xy distance smaller than
--thresh times the hand's own size, wrist to middle-finger base).
 
    python scripts/check_duplicate_hands.py --npz-dir data/landmarks/asl_citizen
    python scripts/check_duplicate_hands.py --npz-dir data/landmarks/asl_citizen --limit 2000
 
Writes dup_report.csv (one row per clip that has any duplicate frames) and
prints a summary. Run on the cluster, where the real .npz files are.
"""
import argparse
import csv
import glob
import os
import sys
 
import numpy as np
 
# landmarks.py lives in scripts/; this file may sit in scripts/ or a subfolder of it
_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
sys.path.insert(0, os.path.dirname(_here))
from landmarks import FLAG_LEFT, FLAG_RIGHT, LEFT, N_HAND, RIGHT  # noqa: E402
 
 
def dup_mask(lm, thresh):
    """Boolean (T,) mask of frames where both slots hold the same hand."""
    both = (lm[:, FLAG_LEFT] > 0.5) & (lm[:, FLAG_RIGHT] > 0.5)
    if not both.any():
        return np.zeros(len(lm), bool)
    a = lm[:, LEFT].reshape(-1, N_HAND, 3)[..., :2]
    b = lm[:, RIGHT].reshape(-1, N_HAND, 3)[..., :2]
    dist = np.linalg.norm(a - b, axis=2).mean(axis=1)
    size = np.linalg.norm(a[:, 9] - a[:, 0], axis=1)  # wrist -> middle MCP
    return both & (dist < thresh * np.maximum(size, 1e-4))
 
 
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz-dir", required=True)
    p.add_argument("--thresh", type=float, default=0.3)
    p.add_argument("--limit", type=int, default=0, help="only check the first N files")
    p.add_argument("--out", default="dup_report.csv")
    args = p.parse_args()
 
    files = sorted(f for f in glob.glob(os.path.join(args.npz_dir, "**", "*.npz"), recursive=True)
                   if not os.path.basename(f).startswith("images_shard"))
    if args.limit:
        files = files[: args.limit]
 
    n_frames = n_both = n_dup = 0
    rows = []
    for i, f in enumerate(files, 1):
        try:
            lm = np.load(f)["landmarks"]
        except Exception as e:  # unreadable / empty file
            print(f"skip {f}: {e}")
            continue
        m = dup_mask(lm, args.thresh)
        both = int(((lm[:, FLAG_LEFT] > 0.5) & (lm[:, FLAG_RIGHT] > 0.5)).sum())
        n_frames += len(lm)
        n_both += both
        n_dup += int(m.sum())
        if m.any():
            rows.append(dict(file=os.path.relpath(f, args.npz_dir), frames=len(lm),
                             both_hand_frames=both, dup_frames=int(m.sum()),
                             dup_frac=round(m.mean(), 4)))
        if i % 5000 == 0:
            print(f"  {i}/{len(files)}", flush=True)
 
    rows.sort(key=lambda r: r["dup_frac"], reverse=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "frames", "both_hand_frames",
                                           "dup_frames", "dup_frac"])
        w.writeheader()
        w.writerows(rows)
 
    print(f"\nclips checked: {len(files)}")
    print(f"frames: {n_frames}   both-hand frames: {n_both}   duplicate frames: {n_dup} "
          f"({n_dup / max(n_frames, 1):.3%} of all frames)")
    print(f"clips with any duplicate frame: {len(rows)} ({len(rows) / max(len(files), 1):.2%})")
    for r in rows[:10]:
        print(f"  {r['dup_frac']:.1%}  {r['file']}")
    print(f"wrote {args.out}")
 
 
if __name__ == "__main__":
    main()
 