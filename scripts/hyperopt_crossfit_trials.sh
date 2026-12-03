#!/bin/bash
# Cross-fit trials of a hyperparameter study as full ensembles, for their held-out scores and metrics:
# for each trial, OUT_ROOT/trial_NNNN/config.yaml is the trial's config (its seed0/config.yaml: the
# base config with its parameters, the study's training table) with n_seeds 4, trained by
# sumstats_ensemble.sh with all 4 seeds (24 models) on one GPU.
#
#   scripts/hyperopt_crossfit_trials.sh STUDY OUT_ROOT TRIAL...
#   DRY_RUN=1 scripts/hyperopt_crossfit_trials.sh $E/hyperopt_perlof_leakyt_v2 $E/hyperopt_v2_crossfit 105 89 144 126 27 16
#
# A trial dir whose config.yaml exists is left as it is (sumstats_ensemble.sh skips trained seeds).
# DRY_RUN=1 prints the sbatch calls (the dirs and configs are still written). N_SEEDS (default 4),
# SEEDS_PER_JOB (default N_SEEDS).
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
STUDY=${1:?give the study dir}
OUT_ROOT=${2:?give the output root}
shift 2
[[ $# -gt 0 ]] || { echo "give the trial numbers" >&2; exit 1; }
N_SEEDS=${N_SEEDS:-4}
export SEEDS_PER_JOB=${SEEDS_PER_JOB:-$N_SEEDS}
PYTHON=${PYTHON:-$REPO/.venv/bin/python}
mkdir -p "$OUT_ROOT"
for n in "$@"; do
    trial=$(printf 'trial_%04d' "$n")
    exp=$OUT_ROOT/$trial
    if [[ ! -f $exp/config.yaml ]]; then
        mkdir -p "$exp"
        "$PYTHON" - "$STUDY/trials/$trial/seed0/config.yaml" "$exp/config.yaml" "$N_SEEDS" "$STUDY" <<'PY'
import sys
import yaml
src, dst, n_seeds, study = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
cfg = yaml.safe_load(open(src))
cfg.pop("ensemble_of", None)
cfg["n_seeds"] = n_seeds  # seeds cfg["seed"] + 0 .. n_seeds - 1, as the trial's
with open(dst, "w") as f:
    f.write(f"# Written by scripts/hyperopt_crossfit_trials.sh from {src} ({study}), n_seeds {n_seeds}.\n")
    yaml.safe_dump(cfg, f, sort_keys=False)
PY
    fi
    echo "== $exp"
    "$REPO/scripts/sumstats_ensemble.sh" "$exp"
done
