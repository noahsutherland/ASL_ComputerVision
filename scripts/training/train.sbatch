#!/bin/bash
# Step 3: train (and then evaluate) as a Slurm job. Submit from the repo root:
#
#   sbatch scripts/training/train.sbatch                       # default run name
#   sbatch scripts/training/train.sbatch gru_small --hidden 64 --proj-dim 64
#
# Anything after the run name is passed straight to train.py.
#
# GPU: if `sinfo` shows a GPU partition, uncomment the two lines below and
# set the partition name. Without them the job trains on CPU, which is fine
# for this model size.
##SBATCH --partition=<gpu_partition>
##SBATCH --gres=gpu:1

#SBATCH --job-name=asl-train
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/train_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs runs

RUN="${1:-gru_baseline}"
shift || true

source .venv/bin/activate
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

python scripts/training/train.py --out-dir "runs/${RUN}" "$@"
python scripts/training/evaluate.py --ckpt "runs/${RUN}/best.pt"
