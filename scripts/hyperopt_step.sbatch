#!/bin/bash
# A CPU step of the hyperparameter search (scripts/hyperopt.py): `prepare` (the study, its s_het
# SNV table) or `summary` (the trial table, the Pareto front, selected_config.yaml). Submitted by
# scripts/hyperopt_submit.sh; by hand:
#   sbatch scripts/hyperopt_step.sbatch <repo> prepare --config CONFIG --study-dir STUDY
#   sbatch scripts/hyperopt_step.sbatch <repo> summary --study-dir STUDY
# PYTHON: the interpreter (default: the repo's .venv-portable or .venv, else `python`).
#SBATCH --job-name=perlof_hyperopt_step
#SBATCH --output=%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --exclude=<cluster>
set -euo pipefail
REPO=${1:?give the repo dir}
shift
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
echo "$(hostname): $PYTHON ($("$PYTHON" --version)), hyperopt.py $*"
"$PYTHON" "$REPO/scripts/hyperopt.py" "$@"
