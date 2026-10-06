# Supplementary figure legends (draft)

Numbering is provisional. Counts marked **[n]** are printed by the source cell and are filled in
once the "Supplementary panels" cells have run. Cell numbers refer to the notebooks as they are
now; "SP" is the "Supplementary panels" section at the end of each notebook.

Common to all figures: PerLoF is `p16_rawema_ens8`, PerLoF+ is `p19_feat_ens8` (open symbol).
Scores are oriented so that higher means more deleterious. Colors are those of
`configs/benchmarks.yaml` (one per score category).

## Figure S1. Calibration of both models on quantitative traits (S1a) and disease (S1b)

- **What is plotted.** Per row (a: PerLoF, b: PerLoF+) and variant class (All, Missense / inframe,
  LOFTEE HC, Synonymous): the observed effect as a fraction of the gene's pLoF effect, β̂ / β₁,
  against the mean held-out score in four score bins (< 0.25, 0.25–0.5, 0.5–0.75, ≥ 0.75), over a
  histogram of the scores (log₁₀(n + 1), bin width 0.05) with the number of variants per bin. The
  strip gives the calibration slope μ with its CI. Dashed line: identity. Open, faded points: bins
  with fewer than 50 variants. Bins with fewer than 25 genes (S1a) or 10 genes (S1b) are left out.
- **S1a.** Quantitative traits, variants with AC > 1 up to 100, anchor variants excluded;
  **[n]** variants in 346 genes (one trait per gene).
- **S1b.** Genebass binary traits, AC 1–100, log odds ratios; LOFTEE HC variants are evaluated
  against an anchor from a random half of the gene's HC variants; **[n]** variants in 105
  gene–trait pairs.
- **CI.** 95 % interval from a Poisson bootstrap over genes (1,000 replicates).
- **Source.** `plof_scaling_slimv2.ipynb` cells 19–21 and SP (`figS1_quantitative`);
  `disease_calibration_genebass.ipynb` cells 18–20, 30 and SP (`figS1_disease`).

## Figure S2. Calibration across genes

- **a.** Per gene, the effect implied for a PerLoF score of 1, γ (weighted regression of the
  variant effects on the score through the origin; vertical bars ± 1 s.e.), against the gene's
  pLoF effect β₁, both in trait SD. **[n]** genes; variants as in Fig 1b (AC > 1, anchors
  excluded). Dashed: identity. Solid: mean slope μ. Dotted: μ ± τ, with τ the between-gene SD of
  the slope from a method-of-moments estimate. CI of μ and τ: 95 % Poisson bootstrap over genes.
  Source: `plof_scaling_slimv2.ipynb` SP (new analysis).
- **b.** β̂ / β₁ by bin of the gene burden p-value (five bins of 224 genes each, bin 1 weakest),
  for Missense / inframe, Synonymous, LOFTEE LC and LOFTEE HC variants at AC > 1; one trait per
  gene at burden p ≤ 1e-4. CI: 95 % Poisson bootstrap over genes. Source: cell 63.
- **c.** As b for bins 3–5, with the anchor β₁ uncorrected and after two winner's-curse
  corrections (conditional maximum likelihood; MSE combination). Source: cell 64.

## Figure S3. Where PerLoF and LOFTEE disagree

Cells: LoF variants (LOFTEE HC or LC) split by LOFTEE's call and by PerLoF, with as many variants
called low by PerLoF as LOFTEE calls LC (541,460 variants, 44,004 LOFTEE LC, PerLoF cut-off 0.670).

- **a.** Share of the variants of each cell with each consequence or annotation flag (%).
  Numbers of variants per cell in the row labels. Source: cells 50–51 and SP.
- **b.** Observed effect β̂ / β₁ (AC > 1, non-anchor variants; 95 % Poisson bootstrap over genes)
  and ClinVar fraction P/LP (95 % Wilson interval) per cell, within splice-site, frameshift and
  stop-gained variants; cells with fewer than 10 genes are left out. Numbers of variants next to
  each row. Source: cell 56.
- **c.** Difference between each discordant cell and its concordant neighbour of the same LOFTEE
  class: variant type (difference in % of variants); binary annotations within variant type
  (difference in %); continuous annotations within variant type (standardised mean difference,
  signed so that higher is more damaging). CI: 95 % Poisson bootstrap over genes. Source: cells
  51–52.
- **d.** β̂ / β₁ of LOFTEE HC splice-site variants (AC > 1) by quintile of the PerLoF score.
  CI: 95 % Poisson bootstrap over genes. Source: cell 60.
- **e.** β̂ / β₁ of the LoF variants PerLoF calls LC (the lowest-scoring share) and HC, over the
  share called LC. Diamonds: LOFTEE's own split at its share of LC variants (dotted line).
  CI: 95 % Poisson bootstrap over genes. Source: cell 67.
- **f.** ROC of ClinVar P/LP vs. B/LB among LoF variants with a ClinVar label (**[n]** P/LP,
  **[n]** B/LB). Curve: PerLoF. Diamond: the LOFTEE HC call (its AUC is (1 + TPR − FPR) / 2).
  Source: cells 44–46 and SP.

## Figure S4. UKBBGym in full

- **a, b.** Mean Spearman ρ between each score and the carrier mean phenotype over gene–trait
  pairs, for coding (a) and missense (b) variants with MAC ≤ 20; pairs with more than 100 variants
  that every score rates (**[n]** pairs). CI: mean ± 1.96 s.e.m. over pairs. Source:
  `perlof_benchmarks.ipynb` cell 6 and SP.
- **c, d.** Share of the detectable variance of singleton (AC = 1) SNV effects each score captures
  within gene–trait pairs, coding (c; 655 pairs) and missense (d; 652 pairs), every score. A score
  that does not apply to a variant gets its least deleterious value. CI: 95 % bootstrap over
  gene–trait pairs (2,000 resamples, the same for all scores). Source: cell 20 (`fig1c_snv`).
- **e.** For every pair of scores on UKBBGym coding: mean difference in ρ (Y − X) on shared
  gene–trait pairs; stars: two-sided Wilcoxon signed-rank test (* p < 0.05, ** p < 0.01,
  *** p < 0.001). Scores ordered so that none significantly beats one ranked above it. Source: SP.

## Figure S5. ProteinGym and ClinVar in full

- **a.** ProteinGym: mean Spearman ρ with the DMS score over assays (76 assays, 62 genes; assays
  with more than 100 variants). CI: mean ± 1.96 s.e.m. over assays. Source: cell 12 and SP.
- **b–d.** ClinVar P/LP vs. B/LB: mean per-gene AUROC on coding (b; 3,136 genes), missense (c;
  **[n]** genes) and pLoF variants (d; **[n]** genes; LOFTEE HC or LC, or another stop-gained,
  frameshift or essential splice-site variant). Genes with at least 5 P/LP and 5 B/LB variants;
  a score without a value for a variant gets its least deleterious value. CI: mean ± 1.96 s.e.m.
  over genes. Source: SP (new runs for c and d).
- **e.** ProteinGym mean ρ against ClinVar missense mean per-gene AUROC, one point per score, with
  both CIs. Source: SP.

## Figure S6. Structured vs. unstructured protein regions

- **What is plotted.** Per score, its value on missense variants inside (circle; AlphaFold
  pLDDT above 70) and outside (triangle) structured regions, joined by a line, for the scores all
  three benchmarks have. a: ClinVar mean per-gene AUROC. b: UKBBGym mean Spearman ρ. c: ProteinGym
  mean Spearman ρ. Scores are sorted by their ClinVar value inside structured regions.
- **Units.** Genes, gene–trait pairs and assays with enough variants on both sides for every
  score; numbers in the facet titles (**[n]**).
- **Source.** `perlof_benchmarks.ipynb` cells 8, 14, 16 and SP.

## Figure S7. BRCA1/2 in full (S7a: calibration; S7b: ranking)

- **a.** Maximum-likelihood fraction of pathogenic variants π in four PerLoF score bins, for
  LOFTEE HC and other variants, per gene (columns) and study set (rows: BRIDGES + CARRIERS + UKB;
  BRIDGES + CARRIERS), over a histogram of the scores of the variants with a likelihood ratio.
  Bins with fewer than 20 variants are left out. CI: 95 % Poisson bootstrap over variants.
  Source: `brca_calibration.ipynb` cells 14–16 and SP.
- **b.** Inverse-variance pooled breast cancer odds ratio by PerLoF score bin (width 0.1) among
  variants with at least 10 carriers, and of all LOFTEE HC variants (single point); groups with
  fewer than 5 variants are left out; log scale. CI: 95 % Poisson bootstrap over variants.
  Source: cells 19–21 and SP.
- **c.** AUROC of pathogenic (evidence "Strong" or above) vs. benign case-control evidence, both
  genes, SNVs only, in four strata (numbers of variants in the titles; **[n]**), every score and
  the AlphaMissense + LOFTEE baseline. A missing value is the score's least deleterious one.
  "best (p = …)": PerLoF against the best score that is not a PerLoF version, paired
  class-stratified bootstrap. CI: 95 % class-stratified bootstrap (1,000 resamples). Source:
  cells 25–35 and SP.
- **d.** ROC curves of PerLoF and reference scores over all variants and over missense / inframe
  variants (both genes, SNVs only). Source: cell 36 and SP.

## Figure S8. Non-coding variants

Only scores defined for non-coding variants are compared (splicing, conservation, AVI, CADD,
AbExp and the two PerLoF versions).

- **a.** ProteinGym (missense) mean ρ against ClinVar non-coding mean per-gene AUROC, one point per
  score, with both CIs (mean ± 1.96 s.e.m.). Source: `perlof_benchmarks.ipynb` cell 12 and SP.
- **b.** ClinVar non-coding P/LP vs. B/LB: mean per-gene AUROC (1,378 genes). CI: mean ± 1.96
  s.e.m. over genes.
- **c, d.** OMIM regulatory pathogenic variants vs. ClinVar B/LB (c) and vs. gnomAD common
  variants (d): mean per-gene AUROC (**[n]** genes). CI: mean ± 1.96 s.e.m. over genes.
- **e, f.** TraitGym OMIM (e) and TraitGym GWAS (f): AUPRC over all variants (**[n]** positives
  vs. **[n]** negatives); dashed line: a random score. CI: 95 % class-stratified bootstrap
  (1,000 resamples).
- **Source.** `perlof_benchmarks.ipynb` SP (new section; functions of `deeprvat_benchmarks.py`).
