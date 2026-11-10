#!/bin/bash
# Landmark extraction as a Slurm array job. Each array task takes 1/N of the files.
#
#   sbatch scripts/extract_landmarks.sbatch video data/ASL_Citizen/videos data/landmarks/asl_citizen
#   sbatch scripts/extract_landmarks.sbatch image data/SignAlphaset  data/landmarks/alphaset_static
#   sbatch scripts/extract_landmarks.sbatch image data/ASL_dynamic  data/landmarks/alphaset_dynamic
#
# Test first with a tiny run (see README), then submit the full job.
# Resubmitting the same command skips videos that are already done.
#
# Run `sinfo` to see partitions; add  #SBATCH --partition=<name>  if required.

#SBATCH --job-name=asl-extract
#SBATCH --array=0-7
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/extract_%A_%a.out

set -euo pipefail
MODE="$1"; IN="$2"; OUT="$3"; shift 3

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

# Activate the project environment (edit to match setup)
source .venv/bin/activate

# Keep MediaPipe/OpenCV from oversubscribing the cores Slurm gave us
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

python scripts/extract_dataset.py \
  --mode "$MODE" --input-dir "$IN" --output-dir "$OUT" \
  --workers "${SLURM_CPUS_PER_TASK}" \
  --shard "${SLURM_ARRAY_TASK_ID}" --num-shards "${SLURM_ARRAY_TASK_COUNT}" \
  "$@"
