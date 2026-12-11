# Genebass single-variant results

Extracts the single-variant SAIGE results of Genebass (UK Biobank exomes) from its Hail tables, the
variant MatrixTable `variant_results.mt` (~1 TB) and the gene-level `results.mt`, which go to
`$PERLOF_DATA/external/genebass/`. The outputs go to `$PERLOF_DATA/genebass/`. Needs Hail and a
Java 11; each notebook describes its inputs and outputs in detail.

| step | what | used by |
|---|---|---|
| `01_read_hail_sumstats.ipynb` | quantitative traits: the single-variant effects of every variant in the gene–trait pairs with a pLoF burden association | the training table, Fig. 1c (`analysis/variant_effects/`) |
| `02_extract_variant_metadata.ipynb` | the variants of step 1 as `variant_metadata.parquet`, the input of the annotation pipeline (`$PERLOF_DATA/annotation/genebass_more_vars/`) | `utils/annotation` |
| `03_read_hail_sumstats_binary.ipynb` | as step 1 for the binary (disease) traits, with the allele frequencies in cases and controls | Fig. 2a (`analysis/variant_effects/`), Fig. 2b (`analysis/benchmarks/`) |
| `04_read_hail_sumstats_quant_all_genes.py` (+ `.sbatch`) | every variant of every gene for every quantitative trait, one job per chromosome | not used by the paper figures |

Run them in this order.
