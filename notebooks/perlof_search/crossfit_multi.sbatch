#!/bin/bash
# Several experiments on one GPU: all their crossfit models (folds + full of each) train in
# parallel, PARALLEL (default 16) at a time, then --score and score_ckpts.py of each experiment,
# SCORE_PARALLEL (default 3) at a time. crossfit_packed.sbatch does one experiment, 6 at a time.
#   sbatch --chdir=<search> --comment="perlof_search/NAME ..." crossfit_multi.sbatch EXP_DIR...
# (submit_round23.sh). The --comment lets squeue -o "%Z %k" (watch_select.sh) see every
# experiment of the job, not only the --chdir. Per-model logs: EXP_DIR/slurm_logs/.
#SBATCH --job-name=crossfit_multi
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --partition=highperformance
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
set -euo pipefail
REPO=~/projects/perlof_main
SCRIPT=$REPO/notebooks/sumstats_crossfit.py
PORTABLE=~/projects/deeprvat2_sumstats/.venv-portable/bin/python
export PYTHONPATH=$REPO/src
if [[ -z "${PYTHON:-}" ]]; then
    if [[ -x "$PORTABLE" ]]; then PYTHON=$PORTABLE; else PYTHON=python; fi
fi
if ! "$PYTHON" -c "import polars, torch, pytorch_lightning, deeprvat2_sumstats" 2>/dev/null; then
    echo "$PYTHON cannot import the packages on $(hostname); build .venv-portable or set PYTHON" >&2
    exit 1
fi
PARALLEL=${PARALLEL:-16}
SCORE_PARALLEL=${SCORE_PARALLEL:-3}
echo "$(hostname): $PYTHON ($("$PYTHON" --version)); $# experiments, $PARALLEL trainings at a time"
export PYTHON SCRIPT JOB="${SLURM_JOB_NAME}_${SLURM_JOB_ID}"

# one line per model: <exp dir> <model index>
tasks=$(mktemp)
for d in "$@"; do
    n=$("$PYTHON" -c "import yaml; print(yaml.safe_load(open('$d/config.yaml'))['training'].get('n_folds', 5) + 1)")
    mkdir -p "$d/slurm_logs"
    for i in ${MODELS:-$(seq 0 $((n - 1)))}; do echo "$d $i"; done
done > "$tasks"

train() {  # <exp dir> <model index>
    cd "$1"
    sleep $((RANDOM % 20))  # stagger the starts: data loading
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 POLARS_MAX_THREADS=2 \
        "$PYTHON" "$SCRIPT" --config config.yaml --exp-dir "$PWD" --train "$2" \
        > "slurm_logs/${JOB}_train$2.out" 2>&1 \
        || { touch "slurm_logs/${JOB}_train$2.FAILED"; echo "FAILED: $1 model $2" >&2; return 1; }
}
score() {  # <exp dir>
    cd "$1"
    { "$PYTHON" "$SCRIPT" --config config.yaml --exp-dir "$PWD" --score \
        && "$PYTHON" "$REPO/notebooks/perlof_search/score_ckpts.py" "$PWD"; } \
        > "slurm_logs/${JOB}_score.out" 2>&1 || { echo "FAILED: score $1" >&2; return 1; }
}
export -f train score
export REPO

status=0
xargs -P "$PARALLEL" -L 1 bash -c 'train "$0" "$1"' < "$tasks" || status=1
# score only the experiments whose models all trained
ok=()
for d in "$@"; do
    if compgen -G "$d/slurm_logs/${JOB}_train*.FAILED" > /dev/null; then
        echo "not scoring $d: a training failed" >&2; status=1
    else
        ok+=("$d")
    fi
done
if [[ ${#ok[@]} -gt 0 ]]; then
    printf '%s\n' "${ok[@]}" | xargs -P "$SCORE_PARALLEL" -I{} bash -c 'score "{}"' || status=1
fi
rm -f "$tasks"
exit $status
