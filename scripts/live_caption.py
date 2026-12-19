"""Live ASL recognition from the webcam: landmarks -> GRU -> glosses -> captions.

    python scripts/live_caption.py --ckpt models/best.pt
    python scripts/live_caption.py --ckpt models/best.pt --translator scripts/captions/translate.py:gloss_to_english
    python scripts/live_caption.py --ckpt models/best.pt --video some_clip.mp4      # test on a file

Pipeline (same steps as training, in the same order):
    webcam frame (NOT mirrored) -> LandmarkExtractor (scripts/landmarks.py) -> (150,) per frame
    rolling buffer of the last --window seconds of frames
    every --every seconds: preprocess() (no augmentation) -> z-score with the
        training stats stored in the checkpoint -> model -> probabilities
    GlossDecoder: confidence threshold + "same answer N times in a row" + no
        repeats until a pause -> gloss stream
    no hands for --idle seconds = resting (the model is skipped)
    after --pause seconds without a confident sign, the glosses so far are a
        sentence: shown raw at once, then sent to the translator in a background
        thread so the video never waits on the LLM

Translator hook (for the Qwen3 side): any function f(glosses: list[str]) -> str,
given as  path/to/file.py:function  or  package.module:function.
Every finished sentence (glosses + caption) is also appended to --log as JSON lines.

Window: video with the caption bar on the left, control panel on the right
(styled after the team's UI drafts, see caption_ui.py). Buttons are clickable.
Keys: space pause/resume | c clear | +/- caption size | o caption opacity
      h hide/show captions | d predictions panel | k skeleton | q or Esc quit
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import fields
from typing import Callable, List, Optional

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "training"))

from landmarks import (FLAG_LEFT, FLAG_RIGHT, ExtractorConfig,  # noqa: E402
                       LandmarkExtractor, draw_features)
from training.model import load_checkpoint  # noqa: E402
from training.preprocess_landmarks import PreprocessConfig, preprocess  # noqa: E402

NOSIGN = "NOSIGN"


# ---------------------------------------------------------------------------
# Model wrapper: raw landmark window -> probabilities
# ---------------------------------------------------------------------------
class SignRecognizer:
    def __init__(self, ckpt_path: str, device: str = "cpu"):
        self.model, ckpt = load_checkpoint(ckpt_path, map_location=device)
        self.device = device
        self.vocab: List[str] = list(ckpt["vocab"])
        extra = ckpt.get("extra", {}) or {}

        # Same preprocessing settings as training (augmentation is never used here)
        pc = extra.get("preprocess_config") or {}
        known = {f.name for f in fields(PreprocessConfig)}
        kw = {k: (tuple(v) if isinstance(v, list) else v) for k, v in pc.items() if k in known}
        self.pcfg = PreprocessConfig(**kw)

        # Same feature standardization as training (from train.py's Normalizer)
        norm = extra.get("normalizer")
        self.mean = np.asarray(norm["mean"], np.float32) if norm else None
        self.std = np.asarray(norm["std"], np.float32) if norm else None

        if self.model.cfg.feature_dim != self.pcfg.feature_dim:
            raise SystemExit(f"checkpoint expects {self.model.cfg.feature_dim} features but "
                             f"preprocessing gives {self.pcfg.feature_dim}")
        self.nosign_idx = self.vocab.index(NOSIGN) if NOSIGN in self.vocab else None
        if self.nosign_idx is None:
            print(f"WARNING: no {NOSIGN} class in this checkpoint; it will always output a sign "
                  f"while hands are visible.")

    @torch.no_grad()
    def predict(self, frames: np.ndarray) -> np.ndarray:
        """frames: (T, 150) raw landmarks -> (num_classes,) probabilities."""
        x = preprocess(frames, self.pcfg, augment=False)
        if self.mean is not None:
            x = (x - self.mean) / self.std
        x = torch.from_numpy(x.astype(np.float32))[None].to(self.device)
        return torch.softmax(self.model(x), dim=-1)[0].cpu().numpy()


# ---------------------------------------------------------------------------
# Probabilities over time -> discrete glosses and sentences
# ---------------------------------------------------------------------------
class GlossDecoder:
    """
    A gloss is emitted when the same sign is the confident top prediction for
    `stable` inferences in a row. The same gloss is not emitted again until a
    NOSIGN / no-hands period (so one sign held in the window doesn't repeat).
    A sentence ends after `pause` seconds with no confident sign.
    """

    def __init__(self, vocab, threshold=0.6, stable=3, pause=1.0):
        self.vocab, self.threshold, self.stable, self.pause = vocab, threshold, stable, pause
        self.reset()

    def reset(self):
        self.run_label, self.run_count = None, 0
        self.last_emitted: Optional[str] = None
        self.sentence: List[str] = []
        self.alternatives: List[List[str]] = []   # top-3 at each emitted gloss
        self.last_sign_t = 0.0

    def update(self, probs: Optional[np.ndarray], t: float):
        """probs None = no hands in the window. Returns (new_gloss or None, finished_sentence or None)."""
        if probs is None:
            label, top3 = NOSIGN, [NOSIGN]
        else:
            order = np.argsort(probs)[::-1]
            top3 = [self.vocab[i] for i in order[:3]]
            top, conf = self.vocab[order[0]], float(probs[order[0]])
            label = top if (conf >= self.threshold or top == NOSIGN) else None   # None = unsure

        if label == self.run_label:
            self.run_count += 1
        else:
            self.run_label, self.run_count = label, 1

        new = None
        is_sign = label not in (None, NOSIGN)
        if is_sign:
            self.last_sign_t = t
            if self.run_count >= self.stable and label != self.last_emitted:
                new = label
                self.last_emitted = label
                self.sentence.append(label)
                self.alternatives.append(top3)
        elif label == NOSIGN and self.run_count >= self.stable:
            self.last_emitted = None          # after a rest, the same sign may repeat

        done = None
        if self.sentence and not is_sign and t - self.last_sign_t >= self.pause:
            done = (self.sentence, self.alternatives)
            self.sentence, self.alternatives = [], []
            self.last_emitted = None
        return new, done


# ---------------------------------------------------------------------------
# Translator (runs in a background thread)
# ---------------------------------------------------------------------------
def load_translator(spec: Optional[str]) -> Optional[Callable[[List[str]], str]]:
    if not spec:
        return None
    target, _, fn = spec.rpartition(":")
    if not target or not fn:
        raise SystemExit("--translator must look like path/to/file.py:function or module:function")
    if target.endswith(".py"):
        s = importlib.util.spec_from_file_location("asl_translator", target)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
    else:
        mod = importlib.import_module(target)
    return getattr(mod, fn)


class CaptionWorker(threading.Thread):
    def __init__(self, translate, log_path=None):
        super().__init__(daemon=True)
        self.translate, self.log_path = translate, log_path
        self.jobs: "queue.Queue" = queue.Queue()
        self.captions: deque = deque(maxlen=3)   # (gloss_text, english or None)
        self.lock = threading.Lock()
        self.start()

    def submit(self, glosses, alternatives):
        entry = [" ".join(glosses), None]
        with self.lock:
            self.captions.append(entry)
        self.jobs.put((glosses, alternatives, entry))

    def run(self):
        while True:
            glosses, alts, entry = self.jobs.get()
            english, err = None, None
            if self.translate:
                try:
                    english = str(self.translate(list(glosses))).strip()
                except Exception as e:               # never kill the video loop
                    err = f"{type(e).__name__}: {e}"
            with self.lock:
                entry[1] = english if english else (f"[translate error] {err}" if err else None)
            if self.log_path:
                with open(self.log_path, "a") as fh:
                    fh.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                         "glosses": glosses, "top3": alts,
                                         "caption": english, "error": err}) + "\n")
            print(f"SENTENCE: {' '.join(glosses)}" + (f"  ->  {english}" if english else ""),
                  flush=True)
            self.jobs.task_done()

    def wait(self, timeout=30.0):
        end = time.monotonic() + timeout
        while self.jobs.unfinished_tasks and time.monotonic() < end:
            time.sleep(0.05)

    def snapshot(self):
        with self.lock:
            return [tuple(c) for c in self.captions]


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
KEYS = {ord(" "): "toggle_pause", ord("c"): "clear", ord("d"): "debug", ord("h"): "toggle_captions",
        ord("o"): "opacity", ord("+"): "size_up", ord("="): "size_up", ord("-"): "size_down",
        ord("k"): "skeleton"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default="models/best.pt")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--video", default=None, help="run on a video file instead of the webcam")
    p.add_argument("--window", type=float, default=2.0, help="seconds of history the model sees")
    p.add_argument("--every", type=float, default=0.2, help="seconds between predictions")
    p.add_argument("--threshold", type=float, default=0.6, help="min probability to accept a sign")
    p.add_argument("--stable", type=int, default=3, help="same sign this many predictions in a row")
    p.add_argument("--pause", type=float, default=1.0, help="seconds without a sign that end a sentence")
    p.add_argument("--idle", type=float, default=0.4,
                   help="no hands for this many seconds counts as resting")
    p.add_argument("--no-hands-timeout", type=float, default=6.0,
                   help="show the 'No hands detected' card after this many seconds (0 = never)")
    p.add_argument("--translator", default=None, help="file.py:function or module:function")
    p.add_argument("--log", default="captions_log.jsonl")
    p.add_argument("--model-dir", default=None, help="MediaPipe .task files (default: models/mediapipe)")
    p.add_argument("--no-pose", action="store_true",
                   help="hands only; NOT recommended, the model was trained with pose")
    p.add_argument("--display-height", type=int, default=560, help="window height in pixels")
    p.add_argument("--caption-size", default="Medium", choices=["Small", "Medium", "Large"])
    p.add_argument("--no-display", action="store_true", help="print glosses only (no window)")
    args = p.parse_args()

    torch.set_num_threads(2)
    rec = SignRecognizer(args.ckpt)
    dec = GlossDecoder(rec.vocab, args.threshold, args.stable, args.pause)
    worker = CaptionWorker(load_translator(args.translator), args.log)
    print(f"{len(rec.vocab)} classes | window {args.window}s | every {args.every}s | "
          f"threshold {args.threshold} | stable {args.stable} | pause {args.pause}s | idle {args.idle}s")

    cfg = ExtractorConfig(use_pose=not args.no_pose)
    if args.model_dir:
        cfg.model_dir = args.model_dir

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        sys.exit("Could not open the camera/video. On macOS allow camera access for your terminal "
                 "or VS Code in System Settings > Privacy & Security > Camera.")
    file_fps = (cap.get(cv2.CAP_PROP_FPS) or 30.0) if args.video else None

    ui = None
    if not args.no_display:
        from caption_ui import CaptionUI
        tr_name = args.translator.rpartition(":")[2] if args.translator else "Off (glosses only)"
        ui = CaptionUI(display_h=args.display_height, translator_name=tr_name,
                       source=os.path.basename(args.video) if args.video else "Webcam",
                       caption_size=args.caption_size)
        ui.open()

    buf: deque = deque()            # (t, feat)
    probs, last_pred_t = None, -1e9
    fps, last_frame_t = 0.0, None
    debug, skeleton, paused = True, True, False
    last_hand_t = 0.0
    t0 = time.monotonic()
    frame_i = 0

    with LandmarkExtractor("video", cfg) as ex:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # clock: real time for the webcam, frame time for a video file
            t = frame_i / file_fps if args.video else time.monotonic() - t0
            frame_i += 1

            feat, _, _ = ex.process(frame, int(t * 1000))     # frame is NOT mirrored
            hand_l, hand_r = feat[FLAG_LEFT] > 0.5, feat[FLAG_RIGHT] > 0.5
            if hand_l or hand_r:
                last_hand_t = t

            if not paused:
                buf.append((t, feat))
                while buf and t - buf[0][0] > args.window:
                    buf.popleft()

                if t - last_pred_t >= args.every and len(buf) >= 4:
                    last_pred_t = t
                    frames = np.stack([f for _, f in buf])
                    times = np.array([ft for ft, _ in buf])
                    hands = (frames[:, FLAG_LEFT] > 0.5) | (frames[:, FLAG_RIGHT] > 0.5)
                    # No hands in the last --idle seconds = resting. Skip the model, so a
                    # sign that just ended (still in the window) can't keep being predicted.
                    recent = hands[times >= t - args.idle]
                    probs = rec.predict(frames) if recent.any() else None
                    new, done = dec.update(probs, t)
                    if new and args.no_display:
                        print(f"  gloss: {new}", flush=True)
                    if done:
                        worker.submit(*done)

            now = time.monotonic()
            if last_frame_t is not None:
                fps = 0.9 * fps + 0.1 / max(now - last_frame_t, 1e-6)
            last_frame_t = now

            if ui is None:
                continue

            view = draw_features(frame.copy(), feat) if skeleton else frame.copy()
            view = cv2.flip(view, 1)                           # mirror for display only
            caps = worker.snapshot()
            no_hands = (args.no_hands_timeout > 0 and not paused
                        and t - last_hand_t > args.no_hands_timeout)
            canvas = ui.render(view, {
                "fps": fps, "hand_l": bool(hand_l), "hand_r": bool(hand_r),
                "probs": None if paused else probs, "vocab": rec.vocab, "debug": debug,
                "captions": caps, "current": list(dec.sentence),
                "translating": bool(caps) and caps[-1][1] is None and worker.translate is not None,
                "paused": paused, "no_hands": no_hands})
            key = ui.show(canvas)
            if key in (ord("q"), 27):                           # q or Esc
                break

            for action in ui.actions() + ([KEYS[key]] if key in KEYS else []):
                if ui.apply(action):
                    continue
                if action == "toggle_pause":
                    paused = not paused
                    buf.clear()                                 # don't mix old frames in
                    dec.run_label, dec.run_count = None, 0
                    last_hand_t = t
                elif action == "clear":
                    dec.reset()
                    worker.captions.clear()
                elif action == "debug":
                    debug = not debug
                elif action == "skeleton":
                    skeleton = not skeleton

    # flush an unfinished sentence (e.g. end of a video file)
    if dec.sentence:
        worker.submit(dec.sentence, dec.alternatives)
    cap.release()
    if ui is not None:
        ui.close()
    worker.wait()


if __name__ == "__main__":
    main()
