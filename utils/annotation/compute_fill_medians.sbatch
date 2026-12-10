#!/bin/bash
#SBATCH --job-name=fill_medians
#SBATCH --output=compute_fill_medians.out
#SBATCH --error=compute_fill_medians.err
#SBATCH --partition=standard
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=16
# Values are counted per rounded value, chunk by chunk, so memory stays small;
# the largest single GPN-Star parquet file is what has to fit.
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --exclude=<cluster>,<cluster>

set -euo pipefail

# any env with polars >= 1.30, e.g. the deeprvat2 one
PYTHON=${PYTHON:-/opt/conda/envs/deeprvat2/bin/python}

# submitted from the repo root
SCRIPT_DIR=${SLURM_SUBMIT_DIR:?}/utils/annotation

srun -u "$PYTHON" -u "$SCRIPT_DIR/compute_fill_medians.py" --threads 16 "$@"
