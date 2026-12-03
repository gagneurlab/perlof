#!/bin/bash
# Run the hyperparameter search (scripts/hyperopt.py) on slurm, nothing on the login node:
#   1. prepare   a CPU job (hyperopt_step.sbatch): the study, its s_het SNV table, trial 0
#   2. workers   a GPU array (hyperopt_worker.sbatch), once prepare succeeded; each worker runs trials
#                until the study has n_trials (or --n-trials) trials
#   3. summary   a CPU job once every worker ended (also if some failed): STUDY/trials.tsv,
#                the trials kept at each step of the selection in its log, STUDY/selected_config.yaml
#
#   scripts/hyperopt_submit.sh CONFIG STUDY [N_WORKERS [worker options, e.g. --n-trials 3]]
#   scripts/hyperopt_submit.sh configs/hyperopt_perlof_leakyt.yaml STUDY 1 --n-trials 3   # the pilot
#
# N_WORKERS (default 1): array tasks, task i seeds its sampler with sampler.seed + i (one worker: the
# search is exactly reproducible). Submitting again continues the study (prepare is idempotent); after
# a crashed or timed-out worker, pass --fail-running to queue its RUNNING trials again. Logs:
# STUDY/logs. IMPORT_FROM=OLD_STUDY: a new STUDY starts from OLD_STUDY's complete trials that lie in
# CONFIG's search space (hyperopt.py prepare --import-from). DRY_RUN=1 prints the sbatch calls. PYTHON: the jobs' interpreter (default: the repo's
# .venv-portable or .venv; in a git worktree also its main checkout's).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CONFIG=${1:?give the hyperopt config}
STUDY=${2:?give the study dir}
N_WORKERS=${3:-1}
shift $(( $# < 3 ? $# : 3 ))
CONFIG=$(cd "$(dirname "$CONFIG")" && pwd)/$(basename "$CONFIG")
mkdir -p "$STUDY/logs"
STUDY=$(cd "$STUDY" && pwd)

if [[ -z "${PYTHON:-}" ]]; then
    MAIN=$(dirname "$(cd "$REPO" && git rev-parse --path-format=absolute --git-common-dir 2>/dev/null || echo "$REPO/.git")")
    PYTHON=python
    for p in "$REPO/.venv-portable/bin/python" "$REPO/.venv/bin/python" "$MAIN/.venv-portable/bin/python" "$MAIN/.venv/bin/python"; do
        if [[ -x "$p" ]]; then PYTHON=$p; break; fi
    done
fi
export PYTHON
if ! "$PYTHON" -c "import optuna" 2>/dev/null; then
    echo "$PYTHON cannot import optuna: pip install -e '.[hyperopt]', or set PYTHON" >&2
    exit 1
fi
echo "repo $REPO, python $PYTHON, study $STUDY, $N_WORKERS worker(s)${*:+, worker options: $*}"

submit() {  # sbatch with the common options; prints the job id
    if [[ -n "${DRY_RUN:-}" ]]; then
        echo "sbatch --parsable --chdir=$STUDY/logs --export=ALL $*" >&2
        echo "DRY_RUN_${RANDOM}"
    else
        sbatch --parsable --chdir="$STUDY/logs" --export=ALL "$@"
    fi
}
prepare=$(submit --job-name=perlof_hyperopt_prepare "$REPO/scripts/hyperopt_step.sbatch" "$REPO" \
    prepare --config "$CONFIG" --study-dir "$STUDY" ${IMPORT_FROM:+--import-from "$IMPORT_FROM"})
workers=$(submit --dependency="afterok:$prepare" --array="0-$((N_WORKERS - 1))" \
    "$REPO/scripts/hyperopt_worker.sbatch" "$REPO" "$STUDY" "$@")
summary=$(submit --dependency="afterany:$workers" --job-name=perlof_hyperopt_summary \
    "$REPO/scripts/hyperopt_step.sbatch" "$REPO" summary --study-dir "$STUDY")
echo "prepare $prepare -> workers $workers -> summary $summary; logs in $STUDY/logs"
