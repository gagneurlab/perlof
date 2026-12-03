#!/bin/bash
# A worker of the hyperparameter search (scripts/hyperopt.py): on one GPU, trials one after another,
# each its n_seeds trainings in parallel, until the study has n_trials trials. One array task per
# worker; the task id seeds its sampler (one task: the search is exactly reproducible).
#   scripts/hyperopt_submit.sh (prepare, these workers, summary); by hand:
#   sbatch --array=0-3 scripts/hyperopt_worker.sbatch <repo> STUDY [worker options, e.g. --fail-running]
# PYTHON: the interpreter (default: the repo's .venv-portable or .venv, else `python`).
#SBATCH --job-name=perlof_hyperopt
#SBATCH --output=%x_%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --partition=highperformance
#SBATCH --gres=gpu:1
#SBATCH --exclude=<cluster>,<cluster>
#SBATCH --time=12:00:00
set -euo pipefail
REPO=${1:?give the repo dir}
STUDY=${2:?give the study dir}
shift 2
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON=python
    for p in "$REPO/.venv-portable/bin/python" "$REPO/.venv/bin/python"; do
        if [[ -x "$p" ]]; then PYTHON=$p; break; fi
    done
fi
# polars needs AVX2 (<cluster> lacks it: "Illegal instruction")
if ! grep -qw avx2 /proc/cpuinfo; then
    echo "$(hostname) has no AVX2, which polars needs; exclude it (sbatch --exclude)" >&2
    exit 1
fi
if ! "$PYTHON" -c "import polars, torch, pytorch_lightning, optuna, perlof" 2>/dev/null; then
    echo "$PYTHON cannot import the packages on $(hostname); set PYTHON" >&2
    exit 1
fi
echo "$(hostname): $PYTHON ($("$PYTHON" --version)), study $STUDY"
"$PYTHON" "$REPO/scripts/hyperopt.py" worker --study-dir "$STUDY" --python "$PYTHON" "$@"
