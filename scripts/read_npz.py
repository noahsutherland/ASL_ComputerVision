"""Sanity check: draw extracted landmarks back onto the source video.

    python src/extract/view_npz.py --npz data/landmarks/asl_citizen/xyz.npz \
        --video data/asl_citizen/videos/xyz.mp4 --out check_xyz.mp4

    # pick 20 random extracted videos and render them all
    python src/extract/view_npz.py --random 20 --npz-dir data/landmarks/asl_citizen \
        --video-dir data/asl_citizen/videos --out-dir checks/

Without --video, landmarks are drawn on a black canvas.
Copy the output mp4s to your Mac (rsync) and watch them: the skeleton should
sit on the hands. Off-by-a-few-frames lag or swapped colors are red flags.
"""

import argparse
import glob
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from landmarks import draw_features  # noqa: E402


def render(npz_path, video_path, out_path, size=(640, 480)):
    d = np.load(npz_path)
    lm, fps = d["landmarks"], float(d["fps"])
    cap = cv2.VideoCapture(video_path) if video_path and os.path.exists(video_path) else None
    src_fps = cap.get(cv2.CAP_PROP_FPS) if cap else fps
    step = max(1, round(src_fps / fps)) if cap else 1

    writer = None
    for i, feat in enumerate(lm):
        if cap:
            frame = None
            for _ in range(step):  # skip frames that were subsampled away
                ok, frame = cap.read()
                if not ok:
                    break
            if frame is None:
                break
        else:
            frame = np.zeros((size[1], size[0], 3), np.uint8)
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        draw_features(frame, feat)
        cv2.putText(frame, f"{i}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        writer.write(frame)
    if writer:
        writer.release()
    if cap:
        cap.release()
    print(f"{out_path}: {len(lm)} frames")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--npz")
    p.add_argument("--video")
    p.add_argument("--out", default="check.mp4")
    p.add_argument("--random", type=int, default=0)
    p.add_argument("--npz-dir")
    p.add_argument("--video-dir")
    p.add_argument("--video-ext", default=".mp4")
    p.add_argument("--out-dir", default="checks")
    args = p.parse_args()

    if args.random:
        files = glob.glob(os.path.join(args.npz_dir, "**", "*.npz"), recursive=True)
        files = [f for f in files if not os.path.basename(f).startswith("images_shard")]
        os.makedirs(args.out_dir, exist_ok=True)
        for f in random.sample(files, min(args.random, len(files))):
            rel = os.path.splitext(os.path.relpath(f, args.npz_dir))[0]
            vid = os.path.join(args.video_dir, rel + args.video_ext) if args.video_dir else None
            render(f, vid, os.path.join(args.out_dir, rel.replace(os.sep, "__") + ".mp4"))
    else:
        render(args.npz, args.video, args.out)


if __name__ == "__main__":
    main()
