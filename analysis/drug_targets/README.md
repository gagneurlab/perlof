# Drug targets

PERLoF on drug-target genes: does a variant's effect follow PERLoF × the gene's pLoF effect,
for an inhibitor target (PCSK9) and a disease gene (GCK, type 2 diabetes)?

1. `export_bundle_p29.py` (cluster): the data bundle of the final model
   (`p29_permask_balanced_hcz3_ens4`), from the precomputed scores of
   `utils/precompute_exonic_scores` and the tables of
   `calibration/plof_scaling_effect_calibration.ipynb`; writes `export/drugtarget_bundle_p29/`
   at the repo root (`python export_bundle_p29.py --help`).
2. `drugtarget_figure.ipynb` (anywhere): `fig_drugtarget` from that bundle, read from
   `analysis/export/drugtarget_bundle_p29/` (copy it there with the `rsync` line the script
   prints), saved to `results/figure/`.
