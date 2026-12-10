#!/bin/bash
# Submits the AVI and CADD objective arms with PERLoF's features and architecture
# (avi/avi_*.yaml, cadd/cadd_*.yaml), coding variants only, as three GPU jobs on the highperformance queue, several
# models per GPU:
# - AVI arm A (all genes): 10 resamples x 5 seeds, 16 models at a time on one GPU;
# - AVI arm B (PERLoF's training genes): 10 resamples x 5 seeds, 16 at a time on one GPU;
# - CADD arms B (all genes) and C (PERLoF's training genes): 4 seeds each, all 8 at once.
# The training tables with the released model's gene arm (released_d{k}, train_released_genes) must
# exist (build_tables.sbatch, see the README).
# Finished runs are skipped, so running this again resumes. Job logs: <EXP>/<job>_<jobid>.out.
# DRY_RUN=1 prints the sbatch calls instead of submitting.
#   bash scripts/alternate_training_objective/submit_arms.sh   (from anywhere; the jobs are submitted from the repo root)
set -euo pipefail
: "${PERLOF_DATA:?set PERLOF_DATA to the data root (README.md)}"
DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$DIR/../.."  # the repo root: train_*.sbatch read it from SLURM_SUBMIT_DIR
OBJ=$PERLOF_DATA/alternate_training_objective
AVI=$OBJ/avi/experiments
CADD=$OBJ/cadd/experiments
for t in "$OBJ/avi/avi_training.parquet" "$OBJ/cadd/cadd_training.parquet"; do
    [[ -f $t ]] || { echo "$t is missing: sbatch scripts/alternate_training_objective/build_tables.sbatch first" >&2; exit 1; }
done
SBATCH=sbatch
[[ -n "${DRY_RUN:-}" ]] && SBATCH="echo sbatch"

PARALLEL=16 $SBATCH --chdir "$AVI" --output "$AVI/avi_sweep_%j.out" "$DIR/avi/train_avi.sbatch" \
    "$DIR/avi/avi_coding.yaml" "$AVI/avi_coding"

PARALLEL=16 $SBATCH --chdir "$AVI" --output "$AVI/avi_sweep_%j.out" "$DIR/avi/train_avi.sbatch" \
    "$DIR/avi/avi_perlof_genes.yaml" "$AVI/avi_perlof_genes"

PARALLEL=8 $SBATCH --chdir "$CADD" --output "$CADD/cadd_sweep_%j.out" "$DIR/cadd/train_cadd.sbatch" \
    "$DIR/cadd/cadd_coding.yaml" "$CADD/cadd_coding" \
    "$DIR/cadd/cadd_perlof_genes.yaml" "$CADD/cadd_perlof_genes"
