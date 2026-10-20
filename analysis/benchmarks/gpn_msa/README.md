# GPN-MSA and GPN-Star benchmarks

The human variant effect benchmarks of GPN-MSA (Benegas et al., *Nat. Biotechnol.* 2025,
Fig. 2) and GPN-Star (Ye, Benegas et al., *Nature* 2026, Figs. 2 and 4) for DeepRVAT and
the scores in `configs/benchmarks.yaml`. Paths are set in
`configs/gpn_msa_benchmarks.yaml`, and the metrics live in
`src/deeprvat2_sumstats/vep_benchmarks.py` (tests: `tests/test_vep_benchmarks.py`).

| paper panel | positives vs. negatives | metric |
|---|---|---|
| GPN-MSA 2c | ClinVar pathogenic vs. gnomAD common (missense) | AUROC |
| GPN-MSA 2d, GPN-Star 2a | ClinVar pathogenic vs. benign (missense) | AUROC, AUPRC |
| GPN-MSA 2e, GPN-Star 2b | COSMIC frequent vs. gnomAD common (missense) | AUPRC |
| GPN-Star 2c | UKB GWAS fine-mapped PIP > 0.9 vs. < 0.01 (missense) | AUPRC |
| GPN-MSA 2f | OMIM pathogenic vs. gnomAD common (regulatory), + per category | AUPRC |
| GPN-Star 2e, 2h | OMIM pathogenic vs. matched gnomAD common (non-coding), + promoter | AUPRC |
| GPN-Star 2g, 2h | UKB GWAS fine-mapped vs. matched non-causal (non-coding), + promoter | AUPRC |
| GPN-MSA 2g, GPN-Star 4b,c | gnomAD singletons vs. common, balanced per consequence, + per consequence | odds ratio at 30 false discoveries |
| GPN-MSA 2b, GPN-Star 4a | mean MAF per score-quantile bin (gnomAD variants) | |
| GPN-MSA 2h | DepMap essential vs. non-essential genes | gene-level AUPRC |

AUROC and AUPRC get 95% CIs from class-stratified bootstrap resamples (`N_BOOT`), as in
GPN-Star; not for the two sets with millions of variants (GPN-MSA OMIM, gnomAD). The
promoter subsets of GPN-Star 2h are the variants within 500 bp of a TSS.

Not implemented: GPN-MSA 2a (an illustration), GPN-Star 2d (ProteinGym, see
`analysis/benchmarks/proteingym_correlations.ipynb`), 2f (HGMD, not public), 2j (DeepRVAT with
GPN-Star annotations), Fig. 3 (S-LDSC) and 4d (correlation with mutation rate and
Gnocchi constraint).

## Run order

```bash
cd analysis/benchmarks/gpn_msa
python download.py            # Hugging Face sets, DepMap, gnomAD constraint -> data_dir
python prepare_variants.py    # union of all benchmark variants (12.0M) -> annotation_dir
cd <annotation_dir>           # annotation pipeline, as for any other variant set
snakemake --snakefile ~/deeprvat2_sumstats/utils/annotation/Snakefile \
    --workflow-profile ~/snakemake_profile/profiles/prod/ \
    --configfile annotation_config.yaml
```

`prepare_variants.py` writes the run config without the `gene_filters` of
`utils/annotation/annotation_config.yaml`, so every variant gets annotated. It never
overwrites a run config that is already there.

Then run `fig2.ipynb`. DeepRVAT is scored inside the notebook with `score_variants` from
`analysis/_shared/deeprvat_scoring.py`, and its scores are cached in each experiment dir.
`INCLUDE_DEEPRVAT = False` runs the notebook without it.

**DepMap (GPN-MSA 2h)** is implemented but off by default (`RUN_DEPMAP = False`),
because it needs every possible SNV of the 4,734 labelled genes annotated:

```bash
python depmap_variants.py --dry-run   # SNV counts per `depmap.region` mode
python depmap_variants.py             # -> depmap.annotation_dir, then the annotation pipeline there
```

| `depmap.region` | SNVs | |
|---|---|---|
| `all` | 970M | the paper: whole transcript span, groups exon ± 2 bp and the rest |
| `exon_splice` | 52M | the paper's exon group only |
| `cds_splice` (default) | 25M | coding exons ± 2 bp |

## Checks

The precomputed baseline scores (CADD, phyloP, ESM-1b, …) that come with the benchmark
files on Hugging Face reproduce the papers; the plots label them "(precomputed)":

- **GPN-MSA 2c, 2e, 2f, and the OMIM categories in its Ext. Data Fig. 2:** exact to three decimals, with the same n.
- **GPN-MSA 2d:** matches, except GPN-MSA (0.882 vs. 0.907). The newer `clinvar_vs_benign` predictions for GPN-MSA are not the paper's run.
- **gnomAD balanced:** GPN-MSA gets 44.3, vs. GPN-MSA Ext. Data Table 1's 41.4 mean / 43.1 max over three seeds.
- **GPN-Star 2e (OMIM non-coding):** exactly 286 vs. 2,529 variants as in its Ext. Data Fig. 1, GPN-Star (M) first with 0.76.
- **GPN-Star 2g (GWAS non-coding):** 1,113 vs. 10,030 (paper 10,036), GPN-Star (M) first with 0.26.
- **GPN-Star 2c (GWAS coding):** GPN-Star (M) first with 0.31. There are 222 vs. 1,889 variants instead of 215 vs. 1,793, because the paper also required PrimateAI-3D and ESM-2 scores, which are not in these files.
- **GPN-Star 2h:** the TSS ± 500 bp rule gives the paper's positive counts (OMIM 225, GWAS 121 vs. 119) and slightly more negatives.
- **DepMap:** the precomputed GPN-MSA gene score gets AUPRC 0.506 and pLI 0.296, vs. the paper's 0.518 / 0.316. The gene set is slightly larger (524 vs. 3,146 genes instead of 508 vs. 2,815) because the paper also dropped genes that any of its methods lacked scores for.

The notebook's first section re-runs these checks.

## Notes

- **Score direction.** Every score is oriented so that higher = more deleterious. The precomputed scores in these files are lower = more deleterious, except `gnomad_balanced`, whose predictions are already flipped (`sign` in `BENCHMARKS`).
- **Missing scores.** DeepRVAT and the annotation baselines rate the variants that have a row in the annotation; the notebook shows the fraction per benchmark. Results are reported two ways:
  - `restricted`: only the variants DeepRVAT rates. All scores that rate ≥ 50% of these are compared on the same variants.
  - `penalized`: all variants. A missing value is set to the score's least deleterious value.
- **Overlap with DeepRVAT training.** The UKB fine-mapped sets come from UK Biobank traits. The notebook counts the benchmark variants that are in DeepRVAT's training table, and `EXCLUDE_DEEPRVAT_TRAINING = True` drops them.
- **Baseline source.** Annotation baselines are read from the file *before* imputation (`…_nonan_cadd.parquet`). DeepRVAT scores the imputed file.
- **Multiple genes.** A variant in several genes takes its most deleterious value over them.
