"""Shared MediaPipe landmark extraction.

Every part of the project (batch extraction, live demo, real-time app) should
build frame features through `LandmarkExtractor.process()` so the feature
layout is identical everywhere.

Per-frame feature vector (FEATURE_DIM = 150 floats):
    [  0: 63]  left hand,  21 landmarks x (x, y, z)
    [ 63:126]  right hand, 21 landmarks x (x, y, z)
    [126:147]  upper-body pose, 7 landmarks x (x, y, z)  (see POSE_IDS)
    [147]      left hand present  (1.0 / 0.0)
    [148]      right hand present (1.0 / 0.0)
    [149]      pose present       (1.0 / 0.0)

Coordinates are MediaPipe's raw normalized image coordinates (x, y in [0, 1],
z relative). Body/handshape normalization happens later in preprocessing, so
the raw values are kept here and nothing has to be re-extracted if we change
the normalization.

Missing parts are zero-filled; always use the presence flags, never "is it
zero", to tell whether a hand was detected.

Handedness convention: frames are NEVER mirrored before extraction (not for
dataset videos and not for the webcam). MediaPipe assumes selfie/mirrored
input, so on un-mirrored frames its "Left" label is the signer's RIGHT hand.
That is fine as long as every source is treated the same way, which is why
nothing gets flipped. Flip only the image you *display*, after extraction.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

# ---- feature layout -------------------------------------------------------
N_HAND = 21
POSE_IDS = [0, 11, 12, 13, 14, 15, 16]  # nose, shoulders, elbows, wrists
POSE_NAMES = ["nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist"]

LEFT = slice(0, 63)
RIGHT = slice(63, 126)
POSE = slice(126, 147)
FLAG_LEFT, FLAG_RIGHT, FLAG_POSE = 147, 148, 149
FEATURE_DIM = 150

MODEL_DIR_DEFAULT = os.environ.get(
    "ASL_MODEL_DIR",
    os.path.join(os.path.dirname(__file__), "..", "..", "models", "mediapipe"),
)


@dataclass
class ExtractorConfig:
    model_dir: str = MODEL_DIR_DEFAULT
    hand_model: str = "hand_landmarker.task"
    pose_model: str = "pose_landmarker_lite.task"
    num_hands: int = 2
    min_detection: float = 0.5
    min_presence: float = 0.5
    min_tracking: float = 0.5
    use_pose: bool = True


def frame_features(hand_result, pose_result) -> np.ndarray:
    """Convert MediaPipe results for one frame into a FEATURE_DIM vector."""
    feat = np.zeros(FEATURE_DIM, dtype=np.float32)

    if hand_result is not None and hand_result.hand_landmarks:
        # Sort by confidence so the most confident detection claims its slot first.
        hands = []
        for lms, cats in zip(hand_result.hand_landmarks, hand_result.handedness):
            label = cats[0].category_name if cats else "Left"
            score = cats[0].score if cats else 0.0
            hands.append((score, label, lms))
        hands.sort(key=lambda h: h[0], reverse=True)

        taken = {"Left": False, "Right": False}
        for _, label, lms in hands:
            if label not in taken:
                label = "Left"
            if taken[label]:  # both detections got the same label: use the free slot
                label = "Right" if label == "Left" else "Left"
                if taken[label]:
                    continue
            arr = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32).reshape(-1)
            if label == "Left":
                feat[LEFT] = arr
                feat[FLAG_LEFT] = 1.0
            else:
                feat[RIGHT] = arr
                feat[FLAG_RIGHT] = 1.0
            taken[label] = True

    if pose_result is not None and pose_result.pose_landmarks:
        lms = pose_result.pose_landmarks[0]
        feat[POSE] = np.array([[lms[i].x, lms[i].y, lms[i].z] for i in POSE_IDS],
                              dtype=np.float32).reshape(-1)
        feat[FLAG_POSE] = 1.0

    return feat


class LandmarkExtractor:
    """Wraps the MediaPipe Hand (+ optional Pose) Landmarker.

    mode="video": use for videos and the webcam. Tracks hands across frames,
                  timestamps must strictly increase. Make a NEW extractor per
                  video so tracking doesn't leak between clips.
    mode="image": use for independent still images (e.g. AlphaSet).
    """

    def __init__(self, mode: str = "video", cfg: ExtractorConfig | None = None):
        self.cfg = cfg or ExtractorConfig()
        self.mode = mode
        rm = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE

        hand_path = os.path.join(self.cfg.model_dir, self.cfg.hand_model)
        if not os.path.exists(hand_path):
            raise FileNotFoundError(
                f"{hand_path} not found. Run scripts/download_models.sh or set ASL_MODEL_DIR.")
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=hand_path),
            running_mode=rm,
            num_hands=self.cfg.num_hands,
            min_hand_detection_confidence=self.cfg.min_detection,
            min_hand_presence_confidence=self.cfg.min_presence,
            min_tracking_confidence=self.cfg.min_tracking,
        ))

        self.pose = None
        if self.cfg.use_pose:
            pose_path = os.path.join(self.cfg.model_dir, self.cfg.pose_model)
            if not os.path.exists(pose_path):
                raise FileNotFoundError(f"{pose_path} not found. Run scripts/download_models.sh.")
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=pose_path),
                running_mode=rm,
                num_poses=1,
                min_pose_detection_confidence=self.cfg.min_detection,
                min_pose_presence_confidence=self.cfg.min_presence,
                min_tracking_confidence=self.cfg.min_tracking,
            ))

        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None):
        """Run on one BGR frame (as read by OpenCV).

        Returns (features, hand_result, pose_result). The raw results are
        returned too so callers can draw them.
        """
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self.mode == "video":
            if timestamp_ms is None:
                raise ValueError("video mode needs timestamp_ms")
            ts = max(int(timestamp_ms), self._last_ts + 1)  # must strictly increase
            self._last_ts = ts
            hand_res = self.hands.detect_for_video(image, ts)
            pose_res = self.pose.detect_for_video(image, ts) if self.pose else None
        else:
            hand_res = self.hands.detect(image)
            pose_res = self.pose.detect(image) if self.pose else None

        return frame_features(hand_res, pose_res), hand_res, pose_res

    def close(self):
        self.hands.close()
        if self.pose:
            self.pose.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# ---- drawing helpers (used by the live demo and the viewer) ---------------
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
              (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
POSE_EDGES = [(1, 2), (1, 3), (3, 5), (2, 4), (4, 6)]  # indices into POSE_IDS order


def draw_features(img: np.ndarray, feat: np.ndarray) -> np.ndarray:
    """Draw a FEATURE_DIM vector onto a BGR image (in place) and return it."""
    import cv2

    h, w = img.shape[:2]

    def pts(block, n):
        a = block.reshape(n, 3)
        return [(int(x * w), int(y * h)) for x, y, _ in a]

    if feat[FLAG_POSE]:
        p = pts(feat[POSE], len(POSE_IDS))
        for a, b in POSE_EDGES:
            cv2.line(img, p[a], p[b], (200, 200, 200), 2)
    for flag, sl, color in [(FLAG_LEFT, LEFT, (0, 200, 255)), (FLAG_RIGHT, RIGHT, (255, 120, 0))]:
        if feat[flag]:
            p = pts(feat[sl], N_HAND)
            for a, b in HAND_EDGES:
                cv2.line(img, p[a], p[b], color, 2)
            for q in p:
                cv2.circle(img, q, 3, color, -1)
    return img
