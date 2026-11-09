"""Batch landmark extraction for videos (ASL Citizen, AlphaSet dynamic) and
images (AlphaSet static).

Videos -> one .npz per video, mirroring the input folder structure:
    landmarks : float32 (T, 150)  see landmarks.py for the layout
    fps       : float             source frame rate
    src       : str               path relative to --input-dir

Images -> one .npz per shard (avoids tens of thousands of tiny files):
    landmarks : float32 (N, 150)
    paths     : str (N,)          paths relative to --input-dir

Each shard also writes manifest_shard{K}.csv with per-file detection rates, so
we can spot clips where MediaPipe never found a hand.

Re-running will skip videos that already have an output, so if we have kill a job 
we can just resubmit.

Bash commands:
    python src/extract/extract_dataset.py --input-dir data/asl_citizen/videos \
        --output-dir data/landmarks/asl_citizen --mode video --workers 8

    python src/extract/extract_dataset.py --input-dir data/alphaset/static \
        --output-dir data/landmarks/alphaset_static --mode image --workers 8
"""
import argparse
import csv
import os
import sys
import time
import traceback
from multiprocessing import Pool

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from landmarks import (FEATURE_DIM, FLAG_LEFT, FLAG_POSE, FLAG_RIGHT,  # noqa: E402
                       ExtractorConfig, LandmarkExtractor)

VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".webm")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

cv2.setNumThreads(1)

# Set per worker by _init_worker
_ARGS = None
_IMAGE_EXTRACTOR = None


def list_files(root: str, exts) -> list[str]:
    out = []
    for d, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(exts) and not f.startswith("._"):
                out.append(os.path.relpath(os.path.join(d, f), root))
    return sorted(out)


def _cfg(args) -> ExtractorConfig:
    cfg = ExtractorConfig(use_pose=not args.no_pose)
    if args.model_dir:
        cfg.model_dir = args.model_dir
    return cfg


def _init_worker(args):
    global _ARGS, _IMAGE_EXTRACTOR
    _ARGS = args
    if args.mode == "image":
        _IMAGE_EXTRACTOR = LandmarkExtractor("image", _cfg(args))


def _stats(lm: np.ndarray) -> dict:
    if len(lm) == 0:
        return dict(frac_left=0.0, frac_right=0.0, frac_pose=0.0, frac_any_hand=0.0)
    return dict(
        frac_left=float(lm[:, FLAG_LEFT].mean()),
        frac_right=float(lm[:, FLAG_RIGHT].mean()),
        frac_pose=float(lm[:, FLAG_POSE].mean()),
        frac_any_hand=float(np.maximum(lm[:, FLAG_LEFT], lm[:, FLAG_RIGHT]).mean()),
    )


def process_video(rel: str) -> dict:
    args = _ARGS
    src = os.path.join(args.input_dir, rel)
    dst = os.path.join(args.output_dir, os.path.splitext(rel)[0] + ".npz")
    row = {"path": rel, "status": "ok", "n_frames": 0, "fps": 0.0}

    if os.path.exists(dst) and not args.overwrite:
        row["status"] = "skipped"
        return row

    try:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise IOError("cannot open video")
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        if fps <= 1 or fps > 240:  # some containers report garbage
            fps = 30.0
        step = 1 if not args.target_fps else max(1, round(fps / args.target_fps))

        feats = []
        with LandmarkExtractor("video", _cfg(args)) as ex:  # fresh tracker per video
            i = 0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if i % step == 0:
                    if args.max_side and max(frame.shape[:2]) > args.max_side:
                        s = args.max_side / max(frame.shape[:2])
                        frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                    f, _, _ = ex.process(frame, int(i * 1000.0 / fps))
                    feats.append(f)
                i += 1
        cap.release()

        lm = np.stack(feats) if feats else np.zeros((0, FEATURE_DIM), np.float32)
        out_fps = fps / step
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.npz"
        np.savez_compressed(tmp, landmarks=lm, fps=np.float32(out_fps), src=rel)
        os.replace(tmp, dst)  # atomic: a killed job never leaves a half-written file

        row.update(n_frames=len(lm), fps=round(out_fps, 2), **_stats(lm))
        if len(lm) == 0:
            row["status"] = "empty"
    except Exception as e:  # keep going; failures are listed in the manifest
        row["status"] = f"error: {type(e).__name__}: {e}"
        if args.verbose:
            traceback.print_exc()
    return row


def process_image(rel: str):
    try:
        img = cv2.imread(os.path.join(_ARGS.input_dir, rel))
        if img is None:
            raise IOError("cannot read image")
        f, _, _ = _IMAGE_EXTRACTOR.process(img)
        return rel, f, "ok"
    except Exception as e:
        return rel, np.zeros(FEATURE_DIM, np.float32), f"error: {type(e).__name__}: {e}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--mode", choices=["video", "image"], required=True)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
    p.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
    p.add_argument("--target-fps", type=float, default=None,
                   help="subsample videos to about this fps (default: keep every frame)")
    p.add_argument("--max-side", type=int, default=0,
                   help="downscale frames so the longest side is at most this (0 = off)")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--no-pose", action="store_true", help="hands only (faster)")
    p.add_argument("--limit", type=int, default=0, help="only process the first N files (testing)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    exts = VIDEO_EXTS if args.mode == "video" else IMAGE_EXTS
    files = list_files(args.input_dir, exts)
    if args.limit:
        files = files[: args.limit]
    files = files[args.shard :: args.num_shards]
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"shard {args.shard}/{args.num_shards}: {len(files)} {args.mode} files, "
          f"{args.workers} workers", flush=True)
    if not files:
        return

    t0 = time.time()
    manifest = os.path.join(args.output_dir, f"manifest_shard{args.shard}.csv")

    with Pool(args.workers, initializer=_init_worker, initargs=(args,)) as pool:
        if args.mode == "video":
            fields = ["path", "status", "n_frames", "fps",
                      "frac_left", "frac_right", "frac_pose", "frac_any_hand"]
            counts = {}
            with open(manifest, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=fields, restval="")
                w.writeheader()
                for n, row in enumerate(pool.imap_unordered(process_video, files, chunksize=4), 1):
                    w.writerow(row)
                    key = row["status"].split(":")[0]
                    counts[key] = counts.get(key, 0) + 1
                    if n % 200 == 0 or n == len(files):
                        rate = n / (time.time() - t0)
                        print(f"  {n}/{len(files)}  {rate:.1f} videos/s  {counts}", flush=True)
                        fh.flush()
        else:
            results = list(pool.imap(process_image, files, chunksize=32))
            paths = np.array([r[0] for r in results])
            lm = np.stack([r[1] for r in results]).astype(np.float32)
            out = os.path.join(args.output_dir, f"images_shard{args.shard}.npz")
            np.savez_compressed(out, landmarks=lm, paths=paths)
            with open(manifest, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["path", "status", "left", "right", "pose"])
                for (rel, f, st) in results:
                    w.writerow([rel, st, int(f[FLAG_LEFT]), int(f[FLAG_RIGHT]), int(f[FLAG_POSE])])
            hand = np.maximum(lm[:, FLAG_LEFT], lm[:, FLAG_RIGHT]).mean()
            print(f"  wrote {out}  ({len(lm)} images, hand found in {hand:.1%})")

    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
