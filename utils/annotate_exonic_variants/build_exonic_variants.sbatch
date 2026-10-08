#!/bin/bash
# All possible SNVs in the GENCODE 47 protein-coding gene exons (all transcripts, incl. UTRs) +-100 bp (build_exonic_variants.py).
# Download the GTF first (README.md), then:
#   sbatch ~/projects/perlof_main/utils/annotate_exonic_variants/build_exonic_variants.sbatch
#
#SBATCH --job-name=exonic_snvs
#SBATCH --chdir=~/projects/perlof_main/utils/annotate_exonic_variants
#SBATCH --output=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/annotation/slurm_exonic_snvs_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --partition=standard
#SBATCH --time=04:00:00

set -euo pipefail

PY=~/projects/deeprvat2_sumstats/.venv-portable/bin/python
GTF=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/annotation/reference/gencode.v47.annotation.gtf.gz
FASTA=${PERLOF_DATA}/genomes/Gencode/Gencode_human/release_40/GRCh38.primary_assembly.genome.fa
OUT=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/annotation/exonic_snvs_gencode47
EXTRA_VARIANTS=${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/annotation/genebass_more_vars/variant_metadata.parquet

"$PY" build_exonic_variants.py --gtf "$GTF" --fasta "$FASTA" --out-dir "$OUT" --flank 100 --regions exon --transcripts all --extra-variants "$EXTRA_VARIANTS"
