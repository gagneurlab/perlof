# Allele-count threshold: does training on more variants change PERLoF?

PERLoF (perlof_leakyt) trains on the Genebass effects of variants with AC ≤ 1 (`data.max_allele_count`).
Here the same model, features, objective and training are trained with AC ≤ 5, 10, 20 and 50
(`perlof_leakyt_ac<T>` in `${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/`); AC 1 is
perlof_leakyt itself.

```bash
bash analysis/ac_threshold/submit_ac_threshold.sh train   # 4 experiments x 4 seeds, one GPU job each
bash analysis/ac_threshold/submit_ac_threshold.sh score   # once those are done
bash analysis/ac_threshold/submit_ac_threshold.sh eval    # once those are done: paper_figures/data/fig_ac_threshold_{bench,units_*}
```

`ac_threshold_figure.ipynb` plots it as `model_objectives_figure.ipynb` does the objectives: the mean over units per
benchmark (UKBBGym, ProteinGym, ClinVar) and threshold, as bars and as a forest plot, with the p-value of the paired
difference to AC 1 (two-sided Wilcoxon signed-rank test over the units, `benchmarks.pairwise_order`, as Fig. 1e).

`max_allele_count` is the only change in the config, so everything that `build_training_table.py`
derives from the training rows follows it as it would for a real choice of threshold:

* the anchor β1 of a unit is the IVW mean of its LOFTEE HC variants up to AC T: more and more
  precise anchors;
* more units pass `min_plof_variants` and `min_variants_per_gene`, so the units, folds and the
  train / val split differ between thresholds;
* the trait scale is the median over the rows up to AC T;
* the unit filter `min_abs_z_plof` still uses the anchors of AC 2–20 (`z_plof_allele_counts`), which
  at T ≥ 2 are also training rows: no longer independent of them.

Within a unit, a variant counts by `w = 1 / SE²`, which grows with the AC, so the variants of higher AC
dominate their unit's loss.

## Comparing the thresholds

The val sets differ, so `val_avg_correlation` cannot be compared between thresholds. Compare
on data that is the same for every threshold:

* the benchmarks (`benchmark_scores/`, ClinVar, ProteinGym, UKBBGym, ...);
* the held-out fit on a fixed set: perlof_leakyt's training table (AC 1), every variant scored by
  the fold model that held out its gene (`sumstats_crossfit.py --apply` routes every variant of a training gene that way),
  per-unit corr(β̂, β1 · score) against perlof_leakyt's β1.
