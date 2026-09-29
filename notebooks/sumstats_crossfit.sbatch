#!/bin/bash
# Cross-fitted variant scores (see sumstats_crossfit.py). One array task per model:
# task k < N_FOLDS trains fold k, task N_FOLDS the full model; then one scoring job.
#
#   mkdir -p slurm_logs
#   jid=$(sbatch --parsable --array=0-5 sumstats_crossfit.sbatch [extra args])
#   sbatch --dependency=afterok:$jid sumstats_crossfit.sbatch --score [extra args]
#
# Can be submitted from any directory, e.g. an experiment dir holding its own config:
#   cd my_experiment && mkdir -p slurm_logs
#   jid=$(sbatch --parsable --array=0-5 ~/deeprvat2_sumstats/notebooks/sumstats_crossfit.sbatch \
#         --config config.yaml --exp-dir "$PWD")
#   sbatch --dependency=afterok:$jid ~/deeprvat2_sumstats/notebooks/sumstats_crossfit.sbatch \
#         --score --config config.yaml --exp-dir "$PWD"
# Relative paths (--config, and the file paths inside the config) resolve against
# the submit directory.
#
#SBATCH --job-name=sumstats_crossfit
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --exclude=<cluster>
#SBATCH --time=12:00:00

set -euo pipefail

# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate deeprvat2_sumstats

cd "$SLURM_SUBMIT_DIR"
# slurm runs a copy of this file from its spool dir, so $0 does not point into the
# repo: take the path the job was submitted with instead. For an array job scontrol
# lists every task (same command), hence the first match only.
BATCH_SCRIPT=$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/ Command=/{print $2; exit}' | awk '{print $1}')
SCRIPT="$(cd "$(dirname "$BATCH_SCRIPT")" && pwd)/sumstats_crossfit.py"

if [[ " $* " == *" --score "* ]]; then
    python "$SCRIPT" "$@"
else
    python "$SCRIPT" --train "$SLURM_ARRAY_TASK_ID" "$@"
fi
