# Allele-count threshold: does training on more variants change PERLoF?

PERLoF trains on the Genebass effects of variants with AC ≤ 1 (`data.max_allele_count`). Here the
same model, features, objective and training are run with AC ≤ 5, 10, 20 and 50 (`perlof_ac<T>` in
`$PERLOF_DATA/experiments/`); AC 1 is PERLoF itself.

```bash
bash analysis/ac_threshold/submit_ac_threshold.sh train   # 4 experiments x 4 seeds, one GPU job each
bash analysis/ac_threshold/submit_ac_threshold.sh score   # once those are done
bash analysis/ac_threshold/submit_ac_threshold.sh eval    # then: analysis/data/fig_ac_threshold_{bench,units_*}
```

`ac_threshold_figure.ipynb` draws `fig_ac_threshold`: per benchmark (UKBBGym, ProteinGym, ClinVar)
the mean over units for each threshold, with the paired two-sided Wilcoxon test against AC 1 (as
Fig. 1e).

Only `max_allele_count` changes, so everything `build_training_table.py` derives from the training
rows follows it: the anchors (IVW mean of the LOFTEE HC variants up to AC T), the units that pass the
filters, the folds and the train / val split, and the trait scale. The validation sets therefore
differ between thresholds and `val_avg_correlation` cannot be compared; the benchmarks can.
