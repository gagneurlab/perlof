#!/bin/bash
# The AVI sweep on one GPU: for each (arm config, experiment dir) pair, one model per resample
# (dataset 0 .. DATASETS-1, default 10) and initialisation seed (0 .. SEEDS-1, default 5), PARALLEL
# (default 16) trainings at a time, as analysis/model_search/crossfit_multi.sbatch does for PERLoF.
#   sbatch analysis/model_objectives/avi/train_avi.sbatch CONFIG EXP_DIR [CONFIG EXP_DIR ...]
# A finished run (EXP_DIR/d{dataset}_s{seed}/best_model.ckpt) is skipped, so resubmitting resumes.
# Per-model logs: EXP_DIR/slurm_logs/. PYTHON: the interpreter (default: the portable venv).
#SBATCH --job-name=avi_sweep
#SBATCH --output=avi_sweep_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --partition=highperformance
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:?}  # submitted from the repo root (submit_leakyt.sh does)
[[ -f $REPO/src/perlof/__init__.py ]] || { echo "submit from the repo root ($REPO is not)" >&2; exit 1; }
SCRIPT=$REPO/analysis/model_objectives/train_binary.py
PORTABLE=~/projects/deeprvat2_sumstats/.venv-portable/bin/python
export PYTHONPATH=$REPO/src
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$PORTABLE" ]]; then PYTHON=$PORTABLE; else PYTHON=python; fi
fi
if ! "$PYTHON" -c "import polars, torch, pytorch_lightning, perlof" 2>/dev/null; then
    echo "$PYTHON cannot import the packages on $(hostname); set PYTHON" >&2
    exit 1
fi
if [[ $# -eq 0 || $(($# % 2)) -ne 0 ]]; then
    echo "give CONFIG EXP_DIR pairs" >&2
    exit 1
fi
PARALLEL=${PARALLEL:-16}
DATASETS=${DATASETS:-10}
SEEDS=${SEEDS:-5}
echo "$(hostname): $PYTHON ($("$PYTHON" --version)); $(($# / 2)) arm(s) x $DATASETS resamples x $SEEDS seeds, $PARALLEL at a time"
export PYTHON SCRIPT JOB="${SLURM_JOB_NAME}_${SLURM_JOB_ID}"

# one line per model: <config> <exp dir> <dataset> <seed>
tasks=$(mktemp)
while [[ $# -gt 0 ]]; do
    mkdir -p "$2/slurm_logs"
    for d in $(seq 0 $((DATASETS - 1))); do
        for s in $(seq 0 $((SEEDS - 1))); do echo "$1 $2 $d $s"; done
    done
    shift 2
done > "$tasks"

train() {  # <config> <exp dir> <dataset> <seed>
    sleep $((RANDOM % 20))  # stagger the starts: data loading
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 POLARS_MAX_THREADS=2 \
        "$PYTHON" "$SCRIPT" train --config "$1" --exp-dir "$2" --dataset "$3" --seed "$4" \
        > "$2/slurm_logs/${JOB}_d$3_s$4.out" 2>&1 \
        || { touch "$2/slurm_logs/${JOB}_d$3_s$4.FAILED"; echo "FAILED: $2 d$3_s$4" >&2; return 1; }
}
export -f train

status=0
xargs -P "$PARALLEL" -L 1 bash -c 'train "$0" "$1" "$2" "$3"' < "$tasks" || status=1
rm -f "$tasks"
exit $status
