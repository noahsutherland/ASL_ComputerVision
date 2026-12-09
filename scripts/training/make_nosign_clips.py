"""Cut long "no sign" recordings into sign-length clips and add them to labels.csv.

The model is trained on short clips (one sign each), so a 2.5-minute landmark
file has to be split into many short windows before it can be a class.

    python scripts/training/make_nosign_clips.py \
        --npz data/landmarks/no_sign/noah_nosign_01.npz \
        --participant NS --split train

What it does:
  1. Reads the long .npz from the extraction step (keys: landmarks, fps).
  2. Cuts it into windows of --seconds (default: the median length of the
     clips already in labels.csv, so no-sign clips look like sign clips).
  3. Saves each window as its own .npz (same keys as the extractor) under
     --out-dir.
  4. Appends one row per window to labels.csv with gloss NOSIGN and the next
     free label id (40 if you have 40 glosses). A backup of labels.csv is
     written first.

Keep each person in ONE split, so the signer-independent split still holds.
Running it again on the same file replaces that file's rows instead of
duplicating them.
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil

import numpy as np

GLOSS = "NOSIGN"


def median_clip_seconds(rows, root, max_files=200):
    secs = []
    for r in rows[:max_files]:
        try:
            d = np.load(os.path.join(root, r["npz_path"]))
            fps = float(d["fps"]) if "fps" in d else 30.0
            secs.append(len(d["landmarks"]) / fps)
        except Exception:
            continue
    return float(np.median(secs)) if secs else 2.5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz", required=True, nargs="+", help="long no-sign landmark file(s)")
    p.add_argument("--participant", required=True, help="e.g. NS or MW; one person = one split")
    p.add_argument("--split", required=True, choices=["train", "val", "test"])
    p.add_argument("--labels", default="scripts/training/artifacts/labels.csv")
    p.add_argument("--root", default=".")
    p.add_argument("--out-dir", default="data/landmarks/no_sign_clips")
    p.add_argument("--seconds", type=float, default=None,
                   help="window length (default: median length of existing clips)")
    p.add_argument("--stride", type=float, default=None,
                   help="seconds between window starts (default: same as --seconds, no overlap)")
    args = p.parse_args()

    with open(args.labels, newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames
        rows = list(reader)

    # label id for NOSIGN: reuse if it already exists, otherwise next free id
    existing = {int(r["label"]) for r in rows if r["gloss"] == GLOSS}
    label = existing.pop() if existing else max(int(r["label"]) for r in rows) + 1

    sign_rows = [r for r in rows if r["gloss"] != GLOSS]
    seconds = args.seconds or median_clip_seconds(sign_rows, args.root)
    stride = args.stride or seconds
    print(f"window {seconds:.2f}s, stride {stride:.2f}s, label {label} ({GLOSS})")

    # drop old rows from these source files so re-running doesn't duplicate
    sources = {os.path.splitext(os.path.basename(f))[0] for f in args.npz}
    rows = [r for r in rows if not (r["gloss"] == GLOSS and
                                    r["video_file"].rsplit("_w", 1)[0] in sources)]

    # a participant must stay in one split
    other = {r["split"] for r in rows if r["participant"] == args.participant}
    if other - {args.split}:
        raise SystemExit(f"participant {args.participant} is already in split(s) {other}; "
                         f"use the same split or a different participant id")

    os.makedirs(os.path.join(args.root, args.out_dir), exist_ok=True)
    new_rows = []
    for path in args.npz:
        d = np.load(path)
        lm = d["landmarks"]
        fps = float(d["fps"]) if "fps" in d else 30.0
        win, step = int(round(seconds * fps)), max(1, int(round(stride * fps)))
        base = os.path.splitext(os.path.basename(path))[0]
        n = 0
        for start in range(0, len(lm) - win + 1, step):
            name = f"{base}_w{n:03d}"
            rel = os.path.join(args.out_dir, name + ".npz")
            np.savez_compressed(os.path.join(args.root, rel), landmarks=lm[start:start + win],
                                fps=np.float32(fps), src=os.path.basename(path))
            row = {k: "" for k in fieldnames}
            row.update(split=args.split, participant=args.participant, video_file=name,
                       gloss=GLOSS, label=str(label), npz_path=rel)
            new_rows.append(row)
            n += 1
        print(f"{path}: {len(lm)} frames at {fps:.0f} fps -> {n} clips")

    backup = args.labels + ".bak"
    shutil.copy2(args.labels, backup)
    with open(args.labels, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows + new_rows)

    total = {s: sum(r["split"] == s and r["gloss"] == GLOSS for r in rows + new_rows)
             for s in ("train", "val", "test")}
    per_gloss = len(sign_rows) / max(1, len({r["gloss"] for r in sign_rows}))
    print(f"added {len(new_rows)} rows (backup: {backup})")
    print(f"{GLOSS} clips per split: {total}  |  average clips per sign gloss: {per_gloss:.0f}")
    print("NOTE: if the label index script regenerates labels.csv, these rows are lost; "
          "rerun this script afterwards (or add it to that script).")


if __name__ == "__main__":
    main()
