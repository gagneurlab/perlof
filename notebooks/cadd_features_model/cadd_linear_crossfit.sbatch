#!/bin/bash
# Linear summary-statistic model on CADD's features: refit, cross-fit, benchmark scores
# (see cadd_linear_crossfit.py). CPU only.
#
#   mkdir -p slurm_logs
#   jid=$(sbatch --parsable cadd_linear_crossfit.sbatch --fit [extra args])
#   sbatch --dependency=afterok:$jid cadd_linear_crossfit.sbatch --score-benchmark [extra args]
#
#SBATCH --job-name=cadd_linear_crossfit
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --partition=urgent
#SBATCH --exclude=<cluster>
#SBATCH --time=24:00:00

set -euo pipefail

# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate deeprvat2_sumstats

cd "$SLURM_SUBMIT_DIR"
# slurm runs a copy of this file from its spool dir: find the script next to the
# submitted one (as sumstats_crossfit.sbatch does)
BATCH_SCRIPT=$(scontrol show job "$SLURM_JOB_ID" | awk -F= '/ Command=/{print $2; exit}' | awk '{print $1}')
SCRIPT="$(cd "$(dirname "$BATCH_SCRIPT")" && pwd)/cadd_linear_crossfit.py"

python "$SCRIPT" "$@"
