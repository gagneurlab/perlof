# PERLoF calibration on disease: BRCA1 / BRCA2 and breast cancer

Breast cancer case-control evidence for 11,207 BRCA1 / BRCA2 variants from Zanti et al.,
*Nat. Commun.* 2025 (doi:10.1038/s41467-025-59979-6; 96,691 cases and 302,116 controls
from BRIDGES, CARRIERS and UK Biobank), to test whether the PERLoF score is calibrated on a
disease. Paths are set in `configs/zanti_brca.yaml`.

## Run order

```bash
cd analysis/calibration/zanti_brca
python zanti_variants.py      # Supplementary Data 4 -> data_dir, variant_metadata -> annotation_dir
cd <annotation_dir>           # annotation pipeline, as for any other variant set
snakemake --snakefile ~/deeprvat2_sumstats/utils/annotation/Snakefile \
    --workflow-profile ~/snakemake_profile/profiles/prod/ \
    --configfile annotation_config.yaml
```

`zanti_variants.py` writes the run config without the `gene_filters` of
`utils/annotation/annotation_config.yaml` and never overwrites one that is already there
(`write_run_config` of `analysis/benchmarks/gpn_msa/prepare_variants.py`).

Then run `brca_calibration.ipynb`. PERLoF is scored inside the notebook with
`score_variants` from `analysis/_shared/deeprvat_scoring.py`, cached in the experiment dir as
`benchmark_scores/zanti_brca.parquet`.

## What the sheet has

Supplementary Data 4, one row per variant (hg38 and hg19 ids):

- **Likelihood ratio** towards pathogenicity (ccLR), per study and combined, for every
  variant (159 are "N/A"). The combined LR is the product of the per-study ones.
- **Odds ratio** with 95% CI from logistic regression, per study and combined, only for
  variants seen in cases and in controls (2,782 variants).
- **Carrier count** over all studies, reported as "<5" for 8,833 variants. There are no
  separate counts for cases and controls.

One variant is a copy number variant without sequence alleles and is dropped.

## Analyses

- **Fraction of pathogenic variants** (main): per group of variants, the π that maximises
  Π (π · LR + 1 − π), against the group's mean PERLoF score. Uses every variant.
- **Odds ratios** (secondary): inverse-variance pooled log odds ratio per group, on variants
  with at least 10 carriers. Carrier-weighted, so common variants dominate: BRCA2
  p.Lys3326Ter has about 80% of the weight of the BRCA2 protein-truncating variants.

Both are shown for all three studies and for BRIDGES + CARRIERS only (without UK Biobank,
the cohort of the PERLoF training summary statistics).
