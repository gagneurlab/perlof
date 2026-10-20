#!/bin/bash
# One crossfit experiment on one GPU: its 6 models (fold0-4, full) train in parallel, then
# --score runs in the same job. The experiment dir holds config.yaml; submit with it as the
# working directory and the repo as the argument (sumstats_ensemble.sh does):
#   sbatch --chdir=EXP_DIR <repo>/notebooks/sumstats_crossfit_packed.sbatch <repo>
# PYTHON: the interpreter (default: the repo's .venv-portable or .venv, a sibling deeprvat2_sumstats/.venv-portable, else `python`).
#SBATCH --job-name=crossfit_packed
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --partition=standard
#SBATCH --gres=gpu:1
#SBATCH --exclude=<cluster>
#SBATCH --time=12:00:00
set -euo pipefail
REPO=${1:?give the repo dir}
SCRIPT=$REPO/notebooks/sumstats_crossfit.py
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON=python
    for p in "$REPO/.venv-portable/bin/python" "$REPO/.venv/bin/python" "$REPO/../deeprvat2_sumstats/.venv-portable/bin/python"; do
        if [[ -x "$p" ]]; then PYTHON=$p; break; fi
    done
fi
if ! "$PYTHON" -c "import polars, torch, pytorch_lightning, deeprvat2_sumstats" 2>/dev/null; then
    echo "$PYTHON cannot import the packages on $(hostname); set PYTHON" >&2
    exit 1
fi
echo "$(hostname): $PYTHON ($("$PYTHON" --version)), $PWD"
# the 6 trainings share the task's CPUs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 POLARS_MAX_THREADS=2
pids=()
for i in 0 1 2 3 4 5; do
    "$PYTHON" "$SCRIPT" --config config.yaml --exp-dir "$PWD" --train $i \
        > "slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_train$i.out" 2>&1 &
    pids+=($!)
    sleep 5  # stagger the starts: data loading
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
if [[ $status -ne 0 ]]; then
    echo "a training failed; see slurm_logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}_train*.out" >&2
    exit 1
fi
unset OMP_NUM_THREADS MKL_NUM_THREADS POLARS_MAX_THREADS
"$PYTHON" "$SCRIPT" --config config.yaml --exp-dir "$PWD" --score
