"""Live webcam check of the landmark extractor (run locally(not sure if it will work for you I built for mac), do not the cluster).

    python scripts/live_demo.py            # hands + pose
    python scripts/live_demo.py --no-pose  # hands only, faster
    python scripts/live_demo.py --record out.npz   # also save landmarks

Keys: q = quit, r = start/stop recording (with --record)

The frame is processed un-mirrored (same as the dataset videos) and only the
displayed image is flipped, so handedness labels match the training data.
"""

import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from landmarks import (FLAG_LEFT, FLAG_POSE, FLAG_RIGHT, ExtractorConfig,  # noqa: E402
                       LandmarkExtractor, draw_features)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--no-pose", action="store_true")
    p.add_argument("--model-dir", default=None)
    p.add_argument("--record", default=None, help="save recorded landmarks to this .npz")
    args = p.parse_args()

    cfg = ExtractorConfig(use_pose=not args.no_pose)
    if args.model_dir:
        cfg.model_dir = args.model_dir

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit("Could not open camera. On macOS, allow camera access for your terminal / VS Code "
                 "in System Settings > Privacy & Security > Camera.")

    recording, rec = False, []
    t_start = time.monotonic()
    fps_ema, last = 0.0, time.monotonic()

    with LandmarkExtractor("video", cfg) as ex:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = int((time.monotonic() - t_start) * 1000)
            feat, _, _ = ex.process(frame, ts)
            if recording:
                rec.append(feat)

            now = time.monotonic()
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now

            view = draw_features(frame.copy(), feat)
            view = cv2.flip(view, 1)  # mirror for display only
            status = (f"{fps_ema:5.1f} FPS | L:{int(feat[FLAG_LEFT])} R:{int(feat[FLAG_RIGHT])} "
                      f"pose:{int(feat[FLAG_POSE])}")
            if args.record:
                status += f" | {'REC ' + str(len(rec)) if recording else 'r=record'}"
            cv2.putText(view, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("ASL landmarks", view)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("r") and args.record:
                recording = not recording

    cap.release()
    cv2.destroyAllWindows()
    if args.record and rec:
        np.savez_compressed(args.record, landmarks=np.stack(rec), fps=np.float32(fps_ema))
        print(f"saved {len(rec)} frames to {args.record}")


if __name__ == "__main__":
    main()
