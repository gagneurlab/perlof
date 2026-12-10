#!/bin/bash
# The CADD sweep on one GPU: for each (arm config, experiment dir) pair, one model per initialisation
# seed (0 .. SEEDS-1, default 4; CADD has one training set, dataset 0), PARALLEL (default 8)
# trainings at a time, as avi/train_avi.sbatch.
#   sbatch scripts/alternate_training_objective/cadd/train_cadd.sbatch CONFIG EXP_DIR [CONFIG EXP_DIR ...]
# STAGGER (seconds, default 0): start the k-th model k * STAGGER s after the first, so that the
# data loading of large arms (A: 28M training rows, 65 GB peak per model while loading, under a
# minute; ~12 GB after) does not overlap; 0 keeps avi's random 0-20 s.
# A finished run (EXP_DIR/d0_s{seed}/best_model.ckpt) is skipped, so resubmitting resumes.
# Per-model logs: EXP_DIR/slurm_logs/. PYTHON: the interpreter (default: the portable venv).
# submit_arms.sh submits arm B (cadd_coding.yaml).
#SBATCH --job-name=cadd_sweep
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --partition=highperformance
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:?}  # submitted from the repo root (submit_arms.sh does)
[[ -f $REPO/src/perlof/__init__.py ]] || { echo "submit from the repo root ($REPO is not)" >&2; exit 1; }
SCRIPT=$REPO/scripts/alternate_training_objective/train_binary.py
PORTABLE=$REPO/.venv-portable/bin/python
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
PARALLEL=${PARALLEL:-8}
SEEDS=${SEEDS:-4}
STAGGER=${STAGGER:-0}
echo "$(hostname): $PYTHON ($("$PYTHON" --version)); $(($# / 2)) arm(s) x $SEEDS seeds, $PARALLEL at a time, stagger ${STAGGER}s"
export PYTHON SCRIPT STAGGER JOB="${SLURM_JOB_NAME}_${SLURM_JOB_ID}"

# one line per model: <config> <exp dir> <seed> <start index>
tasks=$(mktemp)
i=0
while [[ $# -gt 0 ]]; do
    mkdir -p "$2/slurm_logs"
    for s in $(seq 0 $((SEEDS - 1))); do echo "$1 $2 $s $i"; i=$((i + 1)); done
    shift 2
done > "$tasks"

train() {  # <config> <exp dir> <seed> <start index>
    if [[ "$STAGGER" -gt 0 ]]; then sleep $(($4 * STAGGER)); else sleep $((RANDOM % 20)); fi
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 POLARS_MAX_THREADS=2 \
        "$PYTHON" "$SCRIPT" train --config "$1" --exp-dir "$2" --dataset 0 --seed "$3" \
        > "$2/slurm_logs/${JOB}_d0_s$3.out" 2>&1 \
        || { touch "$2/slurm_logs/${JOB}_d0_s$3.FAILED"; echo "FAILED: $2 d0_s$3" >&2; return 1; }
}
export -f train

status=0
xargs -P "$PARALLEL" -L 1 bash -c 'train "$0" "$1" "$2" "$3"' < "$tasks" || status=1
rm -f "$tasks"
exit $status
