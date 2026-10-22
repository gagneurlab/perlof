#!/bin/bash
# Submits the CADD-objective sweep (4 seeds per arm) as two GPU jobs on the highperformance queue:
# - arms B (coding) and C (PERLoF's 246 genes): 8 models on one GPU, all at once;
# - arm A (all CADD variants): 4 models on one GPU, started 10 min apart (data loading, see
#   train_cadd.sbatch).
# Finished runs are skipped, so running this again resumes. Job logs: EXP/cadd_sweep_<jobid>.out.
#   bash analysis/model_objectives/cadd/submit_cadd.sh
set -euo pipefail
DIR=~/projects/perlof/analysis/model_objectives/cadd
EXP=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd/experiments
mkdir -p "$EXP"

PARALLEL=8 sbatch --chdir "$EXP" --output "$EXP/cadd_sweep_%j.out" "$DIR/train_cadd.sbatch" \
    "$DIR/cadd_coding.yaml" "$EXP/cadd_coding" \
    "$DIR/cadd_genes246.yaml" "$EXP/cadd_genes246"

PARALLEL=4 STAGGER=600 sbatch --chdir "$EXP" --output "$EXP/cadd_sweep_%j.out" "$DIR/train_cadd.sbatch" \
    "$DIR/cadd_all.yaml" "$EXP/cadd_all"
