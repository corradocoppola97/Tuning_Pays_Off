#!/bin/bash
# Example: run one section as a SLURM job array, 20 interleaved shards (one GPU each).
#   sbatch --array=0-19 scripts/slurm_array.sbatch grid
#SBATCH --job-name=tuning-pays-off
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x_%A_%a.out

SECTION=${1:?usage: sbatch --array=0-N-1 slurm_array.sbatch <section> [N]}
N=${2:-20}
mkdir -p logs
python -m tuning_pays_off run "$SECTION" --shard "${SLURM_ARRAY_TASK_ID}/${N}" --verbose 2
