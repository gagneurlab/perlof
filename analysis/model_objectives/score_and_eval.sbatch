#!/bin/bash
# Step 3 of the model-objectives pipeline (README.md), after the training jobs of submit_arms.sh:
# per arm its ensemble (select_ensemble.py), its scores of the benchmark variant sets
# (score_benchmarks.py, on the GPU), then the benchmarks against PERLoF (eval_objectives.py).
# Submit from the repo root, in the env with polars / torch / perlof (the job inherits it):
#   sbatch analysis/model_objectives/score_and_eval.sbatch
# The arms' run and output directories keep their training-time names (<arm>_leakyt); the
# benchmarks name them avi_coding, avi_perlof_genes, cadd_coding and cadd_perlof_genes.
# Writes $OUT/<arm>/{ensemble.yaml,benchmark_scores/} and $OUT/bench_{avi,cadd}/ ({all,unseen}/ per
# unit, summary.parquet). Then: model_objectives_data.ipynb.
#SBATCH --job-name=objectives_eval
#SBATCH --output=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --partition=highperformance
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:?}
[[ -f $REPO/src/perlof/__init__.py ]] || { echo "submit from the repo root ($REPO is not)" >&2; exit 1; }
D=$REPO/analysis/model_objectives
O=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective
E=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments
OUT=$O/eval_leakyt_coding
export PYTHONPATH=$REPO/src
cd "$REPO"

# every run finished? AVI: 10 resamples x 5 seeds; CADD: 4 seeds
check() {  # <exp dir> <expected runs>
    n=$(ls "$1"/d*_s*/best_model.ckpt 2>/dev/null | wc -l)
    [[ $n -eq $2 ]] || { echo "$1: $n of $2 runs finished" >&2; exit 1; }
}
check $O/avi/experiments/avi_coding_leakyt 50
check $O/avi/experiments/avi_leakyt_genes 50
check $O/cadd/experiments/cadd_coding_leakyt 4
check $O/cadd/experiments/cadd_leakyt_genes 4

for arm in avi_coding_leakyt avi_leakyt_genes; do       # AVI: the 6 best runs, one per resample
    mkdir -p $OUT/$arm
    python $D/select_ensemble.py select --exp-dir $O/avi/experiments/$arm --ensemble-file $OUT/$arm/ensemble.yaml
    python $D/score_benchmarks.py --exp-dir $O/avi/experiments/$arm --ensemble-file $OUT/$arm/ensemble.yaml --out-dir $OUT/$arm
done
for arm in cadd_coding_leakyt cadd_leakyt_genes; do     # CADD: all 4 seeds
    mkdir -p $OUT/$arm
    python $D/select_ensemble.py select --exp-dir $O/cadd/experiments/$arm --all-runs --ensemble-file $OUT/$arm/ensemble.yaml
    python $D/score_benchmarks.py --exp-dir $O/cadd/experiments/$arm --ensemble-file $OUT/$arm/ensemble.yaml --out-dir $OUT/$arm
done

# subset `unseen`: without the benchmark variants at positions of any training or validation variant
python $D/eval_objectives.py --out-dir $OUT/bench_avi \
    --models perlof=$E/perlof_leakyt avi_coding=$OUT/avi_coding_leakyt avi_perlof_genes=$OUT/avi_leakyt_genes \
    --exclude-ids $O/avi/avi_training_leakyt.parquet --seen-columns '^(a_d\d+|leakyt_d\d+|val_balanced)$'
python $D/eval_objectives.py --out-dir $OUT/bench_cadd \
    --models perlof=$E/perlof_leakyt cadd_coding=$OUT/cadd_coding_leakyt cadd_perlof_genes=$OUT/cadd_leakyt_genes \
    --exclude-ids $O/cadd/annotation/cadd_labels.parquet
echo "done; next: analysis/model_objectives/model_objectives_data.ipynb"
