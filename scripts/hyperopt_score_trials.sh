#!/bin/bash
# Scores the cross-fitted ensembles of hyperopt trials (scripts/hyperopt_crossfit_trials.sh, its
# training jobs done) the way the shipped model is scored: one scripts/score_ensemble.sbatch GPU
# job per trial, all running in parallel. Each job writes, in OUT_ROOT/trial_NNNN/:
#   crossfit/variant_scores.parquet         held-out scores of the Genebass variants
#   coding_snvs_gencode47_scores.parquet    held-out scores of every coding SNV
#   benchmark_scores/                       benchmarks next to perlof_leakyt (plots in analysis/hyperopt/benchmarks/)
#
#   scripts/hyperopt_score_trials.sh OUT_ROOT TRIAL...
#   e.g. E=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments
#        scripts/hyperopt_score_trials.sh $E/hyperopt_v2_crossfit 105 89 144 126 27 16
#
# DRY_RUN=1 prints the sbatch commands only. SKIP_CODING=1 and RELEASED are passed on to
# score_ensemble.sbatch. Run from anywhere; the jobs run from the repo root.
set -euo pipefail
OUT_ROOT=${1:?give the cross-fit root (hyperopt_crossfit_trials.sh OUT_ROOT)}
shift
if [[ $# -eq 0 ]]; then echo "give at least one trial number" >&2; exit 1; fi
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

for n in "$@"; do
    t=$(printf "trial_%04d" "$((10#$n))")
    d="$OUT_ROOT/$t"
    if [[ ! -f "$d/config.yaml" ]]; then echo "skip $t: no $d/config.yaml" >&2; continue; fi
    if [[ ! -d "$d/perlof_model" ]]; then echo "skip $t: not trained/exported yet ($d/perlof_model missing)" >&2; continue; fi
    if [[ -f "$d/coding_snvs_gencode47_scores.parquet" && -f "$d/crossfit/variant_scores.parquet" ]]; then
        echo "skip $t: already scored" >&2; continue
    fi
    cmd=(sbatch --chdir="$REPO" --job-name="score_$t" --output="$d/score_ensemble_%j.out"
         --export=ALL "$REPO/scripts/score_ensemble.sbatch"
         "$d" "hyperopt_$t" "$REPO/analysis/hyperopt/benchmarks/$t")
    if [[ -n "${DRY_RUN:-}" ]]; then echo "${cmd[*]}"; else "${cmd[@]}"; fi
done
