#!/bin/bash
# Submits the CADD controls without the genomic language models (GPN-MSA, GPN-Star; 4 seeds per arm):
# arms B (coding) and C (PERLoF's 246 genes), 8 models on one GPU of the highperformance queue, all at
# once. Finished runs are skipped, so running this again resumes. Job log: EXP/cadd_sweep_<jobid>.out.
#   bash analysis/model_objectives/cadd/submit_cadd_nogpn.sh
set -euo pipefail
DIR=~/projects/perlof/analysis/model_objectives/cadd
EXP=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd/experiments
mkdir -p "$EXP"

PARALLEL=8 sbatch --chdir "$EXP" --output "$EXP/cadd_sweep_%j.out" "$DIR/train_cadd.sbatch" \
    "$DIR/cadd_coding_nogpn.yaml" "$EXP/cadd_coding_nogpn" \
    "$DIR/cadd_genes246_nogpn.yaml" "$EXP/cadd_genes246_nogpn"
