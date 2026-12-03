#!/bin/bash
# Step 1 of the model-objectives pipeline (README.md): the AVI and CADD training tables, with the
# perlof_leakyt gene arms. CPU, ~30 min, peak memory from the CADD table (31M annotation rows).
# Submit from the repo root, in the env with polars / torch / perlof (the job inherits it):
#   sbatch analysis/model_objectives/build_tables.sbatch
# Writes, in $O (below): avi/avi_training.parquet, avi/avi_training_leakyt.parquet,
# cadd/cadd_training.parquet, cadd/cadd_training_leakyt.parquet. Then: submit_leakyt.sh.
# Inputs (built once, see the README): avi/gnomad_faf/ (avi/fetch_gnomad_faf.py), the gnomAD
# annotations (make_avi_labels.py --annotations default) and cadd/annotation/ (cadd/cadd_variants.py +
# utils/annotation).
#SBATCH --job-name=objectives_tables
#SBATCH --output=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --partition=standard
#SBATCH --time=08:00:00
set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:?}
[[ -f $REPO/src/perlof/__init__.py ]] || { echo "submit from the repo root ($REPO is not)" >&2; exit 1; }
D=$REPO/analysis/model_objectives
O=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective
E=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments
export PYTHONPATH=$REPO/src
cd "$REPO"

# Runs trained on the current tables would be skipped by the sweeps (a finished run is not retrained)
# and would no longer match the rebuilt tables: move them away first.
for x in avi/experiments/avi_coding_leakyt avi/experiments/avi_leakyt_genes \
         cadd/experiments/cadd_coding_leakyt cadd/experiments/cadd_leakyt_genes; do
    [[ ! -e $O/$x ]] || { echo "$O/$x exists: these runs were trained on the current tables; move it away to rebuild" >&2; exit 1; }
done

# the tables: labels, one coding row per variant, splits, resamples, the features of PERLoF p29's
# training table (a superset of perlof_leakyt's)
python $D/avi/make_avi_labels.py --faf-dir $O/avi/gnomad_faf --out $O/avi/avi_training.parquet
python $D/cadd/make_cadd_labels.py --out $O/cadd/cadd_training.parquet

# the control arms on perlof_leakyt's own training genes
G=$E/perlof_leakyt/training_table.parquet
python $D/add_gene_arm.py avi  --table $O/avi/avi_training.parquet   --out $O/avi/avi_training_leakyt.parquet   --genes-from $G --name leakyt
python $D/add_gene_arm.py cadd --table $O/cadd/cadd_training.parquet --out $O/cadd/cadd_training_leakyt.parquet --genes-from $G --name leakyt
echo "tables done; next: bash analysis/model_objectives/submit_leakyt.sh"
