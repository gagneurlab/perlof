#!/bin/bash
# Gene p-value threshold scan: one array task per threshold, each training the
# baseline annotation set (all REPEATS) against the same pinned val genes.
#
#   python sumstats_sweep.py --prepare-only --sweep-name val_reference
#   mkdir -p slurm_logs
#   sbatch --array=0-5 pval_threshold_sweep.sbatch [extra args, e.g. --max-epochs 300]
#
#SBATCH --job-name=pval_threshold_sweep
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --exclude=<cluster>
#SBATCH --time=12:00:00

set -euo pipefail

# the first one is the current config value: it reproduces the reference split
THRESHOLDS=(6.7e-7 1e-6 1e-5 1e-4 1e-3 1e-2)
THRESHOLD=${THRESHOLDS[$SLURM_ARRAY_TASK_ID]}

EXP_DIR=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/sumstats_run_2_pval_sweep_single_trait

# source "$(conda info --base)/etc/profile.d/conda.sh"
# conda activate deeprvat2_sumstats

cd "$SLURM_SUBMIT_DIR"
python sumstats_sweep.py \
    --exp-dir "$EXP_DIR" \
    --sweep-name pval_threshold_sweep \
    --gene-pval-threshold "$THRESHOLD" \
    --val-genes-file "$EXP_DIR/val_reference/val_genes.txt" \
    --sets baseline \
    "$@"
