#!/bin/bash
# One wandb agent per array task, each on its own GPU. Agents pull grid points from
# the sweep until it is exhausted, so the array size only sets the parallelism.
#
#   python sumstats_sweep.py --create-sweep        # prints entity/project/sweep_id
#   mkdir -p slurm_logs
#   sbatch --array=0-7 sumstats_sweep.sbatch entity/project/sweep_id [extra args]
#
#SBATCH --job-name=sumstats_sweep
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=standard
#SBATCH --gres=gpu:a40:1
#SBATCH --time=12:00:00

set -euo pipefail

SWEEP_ID=$1
shift

# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate deeprvat2_sumstats

cd "$SLURM_SUBMIT_DIR"
python sumstats_sweep.py --sweep-id "$SWEEP_ID" "$@"
