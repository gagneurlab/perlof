#!/bin/bash
#SBATCH --job-name=genebass_quant
#SBATCH --output=genebass_quant_%A_%a.out
#SBATCH --error=genebass_quant_%A_%a.err
#SBATCH --partition=standard
#SBATCH --gres=gpu:0
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --ntasks=1
#SBATCH --array=0-23
#SBATCH --exclude=<cluster>,<cluster>,<cluster>,<cluster>,<cluster>

# One chromosome per array task (04_read_hail_sumstats_quant_all_genes.py --contigs); a finished chromosome is
# skipped, so resubmitting the array resumes. Then, once, the gene symbol mapping:
#
#     sbatch utils/genebass/04_read_hail_sumstats_quant_all_genes.sbatch       # from the repo root
#     python utils/genebass/04_read_hail_sumstats_quant_all_genes.py --map    # after all tasks are done
#
# The array tasks all read the same 877 GB MT: lower the concurrency (--array=0-23%8) if the file system is the
# bottleneck. chr1 is the largest; spark.driver.memory is 64g.
#
# <cluster>, <cluster> and <cluster> have no Java 11 in /usr/lib/jvm (Spark fails at start): excluded above. To run on any
# node, put a Java 11 on the shared file system and export JAVA_HOME before sbatch (the script falls back to it):
#     mamba create -p <shared dir>/jdk11 -c conda-forge openjdk=11 && export JAVA_HOME=<shared dir>/jdk11

set -euo pipefail

# the env that runs utils/genebass (hail, polars)
PYTHON=${PYTHON:-python}
CONTIGS=(chr1 chr2 chr3 chr4 chr5 chr6 chr7 chr8 chr9 chr10 chr11 chr12 chr13 chr14 chr15 chr16 chr17 chr18 chr19 chr20 chr21 chr22 chrX chrY)

srun -u "$PYTHON" -u utils/genebass/04_read_hail_sumstats_quant_all_genes.py --contigs "${CONTIGS[$SLURM_ARRAY_TASK_ID]}"
