#!/bin/bash
#SBATCH --job-name=esmc_scores
#SBATCH --output=logs/esmc_scores_%A_%a.out
#SBATCH --error=logs/esmc_scores_%A_%a.err
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --array=0-9
#SBATCH --exclude=ouga03,ouga04
# One shard per array task; keep --array in sync with N_SHARDS. Finished shards
# are skipped, so resubmitting the same array resumes a partial run.
# ~15-20k residues/s on an A40 (esmc_600m, wt_marginal): all ~20k canonical
# proteins take ~15 min on one GPU, all ~108k isoforms roughly an hour.
#
# Usage (from this directory):
#   mkdir -p logs && sbatch precompute_esmc_scores.sbatch --out-dir <dir> [--canonical-only] [...]

set -euo pipefail

# needs the EvolutionaryScale `esm` package (>= 3.1) for ESM-C; set PYTHON to
# an env that has it, e.g. PYTHON=/path/to/envs/vesm/bin/python
PYTHON=${PYTHON:-python}
N_SHARDS=${N_SHARDS:-10}

srun -u "$PYTHON" -u precompute_esmc_scores.py \
    --n-shards "$N_SHARDS" --shard-index "$SLURM_ARRAY_TASK_ID" "$@"
