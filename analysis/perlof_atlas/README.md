# PERLoF atlas

PERLoF on every possible coding SNV: the score per consequence and LOFTEE call, along the
transcript, by trinucleotide context.

1. `perlof_atlas_data.ipynb` (cluster): joins the coding SNVs of
   `utils/precompute_coding_SNVs` (a coding consequence or a LOFTEE call) with their scores, places them on the MANE Select
   transcript, and reduces them to small tables in `export/perlof_atlas_p29/`
   (per chromosome in `parts/`, so a rerun skips the chromosomes already done).
2. `perlof_atlas_figure.ipynb` (anywhere): `fig_perlof_atlas` and its supplement from those
   tables (copy `export/perlof_atlas_p29/` without `parts/`, see the `rsync` line in the
   notebook), saved to `results/figure/`.
