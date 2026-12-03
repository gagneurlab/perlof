#!/bin/bash
# perlof_leakyt trained on the variants up to a higher allele count: one ensemble experiment per
# threshold in ACS, perlof_leakyt_ac<T>, whose config is perlof_leakyt's with only
# data.max_allele_count = T. AC 1 is perlof_leakyt itself (not trained again).
#
#   bash analysis/ac_threshold/submit_ac_threshold.sh train    # build the tables, submit the seed jobs
#   bash analysis/ac_threshold/submit_ac_threshold.sh score    # once they are done: benchmark scores
#   bash analysis/ac_threshold/submit_ac_threshold.sh eval     # once those are done: the figure's table
#
# Run from the repo root. `train` skips trained seeds (sumstats_ensemble.sh), so running it again
# resumes. `score` runs scripts/score_ensemble.sbatch without the coding SNVs (SKIP_CODING=1).
# `eval` runs analysis/model_objectives/eval_objectives.py on the cached benchmark scores, perlof_leakyt
# first, into EVAL_DIR, and copies its summary to analysis/paper_figures/data/fig_ac_threshold_bench.parquet
# and its per-unit tables to fig_ac_threshold_units_<benchmark>.parquet (the tests of ac_threshold_figure.ipynb).
# DRY_RUN=1 prints the sbatch calls instead of submitting.
set -euo pipefail
STEP=${1:?train, score or eval}
EXPERIMENTS=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments
REFERENCE=$EXPERIMENTS/perlof_leakyt
ACS=(5 10 20 50)
EVAL_DIR=$EXPERIMENTS/ac_threshold_eval
REPO=$(pwd)
[[ -f $REPO/scripts/sumstats_ensemble.sh ]] || { echo "run from the repo root" >&2; exit 1; }
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON=python
    for p in "$REPO/.venv-portable/bin/python" "$REPO/.venv/bin/python" "$REPO/../deeprvat2_sumstats/.venv-portable/bin/python"; do
        if [[ -x "$p" ]]; then PYTHON=$p; break; fi
    done
fi
export PYTHON

if [[ $STEP == eval ]]; then
    models=("perlof_leakyt=$REFERENCE")
    for ac in "${ACS[@]}"; do models+=("perlof_leakyt_ac$ac=$EXPERIMENTS/perlof_leakyt_ac$ac"); done
    "$PYTHON" analysis/model_objectives/eval_objectives.py --out-dir "$EVAL_DIR" --subsets all --models "${models[@]}"
    cp "$EVAL_DIR/summary.parquet" analysis/paper_figures/data/fig_ac_threshold_bench.parquet
    for b in ukbbgym proteingym clinvar; do
        cp "$EVAL_DIR/all/$b.parquet" "analysis/paper_figures/data/fig_ac_threshold_units_$b.parquet"
    done
    exit 0
fi

for ac in "${ACS[@]}"; do
    exp=$EXPERIMENTS/perlof_leakyt_ac$ac
    case $STEP in
    train)
        mkdir -p "$exp"
        if [[ ! -f $exp/config.yaml ]]; then
            "$PYTHON" - "$REFERENCE/config.yaml" "$exp/config.yaml" "$ac" <<'PY'
import sys

import yaml

reference, out, ac = sys.argv[1], sys.argv[2], int(sys.argv[3])
cfg = yaml.safe_load(open(reference))
cfg.pop("ensemble_of")  # sumstats_ensemble.sh writes this experiment's own
cfg["data"]["max_allele_count"] = ac
with open(out, "w") as f:
    f.write(
        f"# perlof_leakyt ({reference}) with data.max_allele_count = {ac}, all else the same.\n"
        "# Written by analysis/ac_threshold/submit_ac_threshold.sh.\n"
        + yaml.safe_dump(cfg, sort_keys=False)
    )
PY
        fi
        "$PYTHON" - "$exp/config.yaml" "$ac" <<'PY'
import sys

import yaml

path, ac = sys.argv[1], int(sys.argv[2])
cfg = yaml.safe_load(open(path))
if cfg["data"]["max_allele_count"] != ac or any("/perlof_leakyt/" in m for m in cfg.get("ensemble_of", [])):
    sys.exit(f"{path} is not perlof_leakyt with max_allele_count {ac}: remove it and run again")
PY
        scripts/sumstats_ensemble.sh "$exp"
        ;;
    score)
        ${DRY_RUN:+echo} sbatch --export=ALL,SKIP_CODING=1 scripts/score_ensemble.sbatch \
            "$exp" "perlof_leakyt_ac$ac" "analysis/benchmarks/figures/perlof_leakyt_ac$ac"
        ;;
    *)
        echo "train, score or eval, not $STEP" >&2
        exit 1
        ;;
    esac
done
