#!/bin/bash
# Train allele-count window scan: one array task per window, each training the
# `production` set (all REPEATS) on the train genes' variants with rounded AC_proxy in
# [LO, HI]. Val genes, val rows (AC <= 1) and the pLoF anchors are those of the
# reference config, so every task is scored on the same val batch.
#
#   mkdir -p slurm_logs
#   sbatch --array=0-9 ac_bin_sweep.sbatch [extra args, e.g. --max-epochs 300]
#
#SBATCH --job-name=ac_bin_sweep
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --exclude=<cluster>
#SBATCH --time=12:00:00

set -euo pipefail

# "LO HI". 0-1 is the reference (the current training rows); then cumulative windows
# growing up to AC 50, and disjoint bins that leave the singletons out entirely.
WINDOWS=(
    "0 1" "0 2" "0 5" "0 10" "0 20" "0 50"
    "2 4" "5 9" "10 20" "21 50"
)
read -r LO HI <<< "${WINDOWS[$SLURM_ARRAY_TASK_ID]}"

EXP_DIR=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/sumstats_run_2_ac_bin_sweep_single_trait
# the p-value sweep's pinned val genes, drawn with the reference config
VAL_GENES=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/sumstats_run_2_pval_sweep_single_trait/val_reference/val_genes.txt

# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate deeprvat2_sumstats

cd "$SLURM_SUBMIT_DIR"
python sumstats_sweep.py \
    --exp-dir "$EXP_DIR" \
    --sweep-name ac_bin_sweep \
    --train-ac-range "$LO" "$HI" \
    --val-genes-file "$VAL_GENES" \
    --sets production \
    "$@"
