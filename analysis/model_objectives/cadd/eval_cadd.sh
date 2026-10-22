#!/bin/bash
# Benchmarks the CADD-objective arms against PERLoF (p29_permask_balanced_hcz3_ens4), CADD v1.7 and the
# other baselines (eval_objectives.py), on all benchmark variants and without CADD's training variants
# (subset `unseen`). Each arm's ensemble is the mean logit of all its seeds (select_ensemble.py --all-runs).
#   bash analysis/model_objectives/cadd/eval_cadd.sh OUT_DIR [ARM ...]   (default arms: cadd_coding cadd_genes246 cadd_all)
# Writes OUT_DIR/<arm>/{ensemble.yaml,benchmark_scores/} and OUT_DIR/benchmarks/{all,unseen}/, summary.{parquet,tsv}.
# Runs on CPU in about ten minutes. PYTHON: an interpreter with torch, polars and perlof's dependencies.
set -euo pipefail
OUT=$1; shift
ARMS=("$@"); [[ ${#ARMS[@]} -gt 0 ]] || ARMS=(cadd_coding cadd_genes246 cadd_all)
REPO=~/projects/perlof
DIR=$REPO/analysis/model_objectives
EXP=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd/experiments
LABELS=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd/annotation/cadd_labels.parquet
PERLOF_DIR=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/perlof_search/p29_permask_balanced_hcz3_ens4
PYTHON=${PYTHON:-~/projects/perlof_main/.venv/bin/python}
export PYTHONPATH=$REPO/src
mkdir -p "$OUT"

models=("p29_permask_balanced_hcz3_ens4=$PERLOF_DIR")
for arm in "${ARMS[@]}"; do
    mkdir -p "$OUT/$arm"
    "$PYTHON" "$DIR/select_ensemble.py" select --exp-dir "$EXP/$arm" --all-runs --ensemble-file "$OUT/$arm/ensemble.yaml"
    "$PYTHON" "$DIR/score_benchmarks.py" --exp-dir "$EXP/$arm" --ensemble-file "$OUT/$arm/ensemble.yaml" --out-dir "$OUT/$arm" \
        > "$OUT/$arm/score_benchmarks.log" 2>&1
    models+=("$arm=$OUT/$arm")
done
"$PYTHON" "$DIR/eval_objectives.py" --out-dir "$OUT/benchmarks" --models "${models[@]}" \
    --subsets all unseen --exclude-ids "$LABELS"
