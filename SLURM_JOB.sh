#!/bin/bash
#SBATCH --job-name=DL-E26-G6
#SBATCH --partition=GPU24
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mail-user=au729146@uni.au.dk
#SBATCH --mail-type=BEGIN,END,FAIL

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

uv run --locked python BartFineTuning.py \
    --epochs 1 \

echo DONE