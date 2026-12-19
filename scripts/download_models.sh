#!/usr/bin/env bash
# Download the MediaPipe Tasks model files into models/mediapipe/.
# Run once on each machine (local and the cluster). The files are small
# (~10 MB total). models/ should stay in .gitignore.
set -euo pipefail

DIR="${ASL_MODEL_DIR:-$(cd "$(dirname "$0")/.." && pwd)/models/mediapipe}"
mkdir -p "$DIR"
BASE=https://storage.googleapis.com/mediapipe-models

fetch() {
  local url="$1" out="$DIR/$2"
  if [ -s "$out" ]; then echo "have $2"; return; fi
  echo "downloading $2"
  curl -fL --retry 3 -o "$out" "$url"
}

fetch "$BASE/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task" hand_landmarker.task
fetch "$BASE/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task" pose_landmarker_lite.task

ls -lh "$DIR"