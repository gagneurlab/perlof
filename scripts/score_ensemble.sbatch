#!/bin/bash
# Scores a trained ensemble experiment (sumstats_ensemble.sh EXP_DIR, its seed jobs done) the way
# the released model is scored, and benchmarks it against the released PERLoF:
#   1. EXP_DIR/crossfit/: training_variant_scores.parquet (seed0's, the folds are the data's) and
#      variant_scores.parquet (--apply on the config's annotation file, the Genebass variants),
#      which analysis/variant_effects reads;
#   2. EXP_DIR/coding_snvs_gencode47_scores.parquet: every coding SNV (score_perlof.py);
#   3. EXP_DIR/benchmark_scores/ and the benchmark plots in OUT_DIR (analysis/_shared/benchmarks.py),
#      next to the released PERLoF (its cached benchmark scores).
#
#   sbatch scripts/score_ensemble.sbatch EXP_DIR NAME OUT_DIR
#   e.g. sbatch scripts/score_ensemble.sbatch .../experiments/perlof_af_free perlof_af_free \
#            analysis/benchmarks/figures/perlof_af_free
#
# NAME labels the model (configs/benchmarks.yaml, `perlof`). Run from the repo root.
# SKIP_CODING=1 leaves out step 2 (~100M rows). PYTHON as in sumstats_crossfit_packed.sbatch.
#SBATCH --job-name=score_ensemble
#SBATCH --output=score_ensemble_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --partition=highperformance
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
set -euo pipefail
: "${PERLOF_DATA:?set PERLOF_DATA to the data root (README.md)}"
EXP_DIR=${1:?give the experiment dir}
NAME=${2:?give the model name}
OUT_DIR=${3:?give the benchmark plot dir}
REPO=$(pwd)
CODING=$PERLOF_DATA/annotation/exonic_snvs_gencode47/coding_vep_annotations_processed_cadd_fill_na.parquet
RELEASED=p29_permask_balanced_hcz3_ens4
export PYTHONPATH=$REPO/src${PYTHONPATH:+:$PYTHONPATH}
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
if [[ -z "${PYTHON:-}" ]]; then
    PYTHON=python
    for p in "$REPO/.venv-portable/bin/python" "$REPO/.venv/bin/python" "$REPO/../deeprvat2_sumstats/.venv-portable/bin/python"; do
        if [[ -x "$p" ]]; then PYTHON=$p; break; fi
    done
fi
echo "$(hostname): $PYTHON, $EXP_DIR as $NAME"

# 1. the ensemble's crossfit/
mkdir -p "$EXP_DIR/crossfit"
cp "$EXP_DIR/seed0/crossfit/training_variant_scores.parquet" "$EXP_DIR/crossfit/"
ANNOTATION=$("$PYTHON" -c "import sys; from perlof.paths import load_yaml; print(load_yaml(sys.argv[1])['data']['annotation_file'])" "$EXP_DIR/config.yaml")
"$PYTHON" scripts/sumstats_crossfit.py --apply "$ANNOTATION" --exp-dir "$EXP_DIR" \
    --config "$EXP_DIR/config.yaml" --output "$EXP_DIR/crossfit/variant_scores.parquet"

# 2. every coding SNV
if [[ -z "${SKIP_CODING:-}" ]]; then
    "$PYTHON" utils/precompute_coding_SNVs/score_perlof.py --exp-dir "$EXP_DIR" --input "$CODING" \
        --output "$EXP_DIR/coding_snvs_gencode47_scores.parquet" --workers 4
fi

# 3. benchmarks, next to the released PERLoF (not re-scored)
RELEASED_DIR=$("$PYTHON" -c "import sys; from perlof.paths import load_yaml; print(load_yaml(sys.argv[1])['perlof_models'][sys.argv[2]])" \
    configs/perlof_benchmarks.yaml "$RELEASED")
"$PYTHON" analysis/_shared/benchmarks.py --out-dir "$OUT_DIR" \
    --models "$RELEASED=$RELEASED_DIR" "$NAME=$EXP_DIR" --rerun "$NAME"
echo "done: $EXP_DIR, plots in $OUT_DIR"
