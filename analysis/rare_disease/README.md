# Rare disease

PERLoF for finding the causal gene of rare-disease probands (Solve-RD).

1. `solverd_gene_ranking_data.ipynb` (cluster): per proband, candidate genes ranked by
   PERLoF × s_het and by the other scores; recall@k of the causal gene (k = 1–20) with
   bootstrap CIs, and by inheritance mode. Writes `fig_solverd_*` to
   `analysis/paper_figures/data/`.
2. `solverd_gene_ranking_figure.ipynb` (anywhere): `fig_solverd` and its supplement, plus the
   source data (xlsx, csv), to `analysis/paper_figures/output/`. Panel a comes from
   `gene_constraint/`, so run that first.

The exploratory analyses (calibration across genes, within-gene rank) are in
`analysis/final_figures/00_genetic_feature_gene_rank_to_avi.ipynb` of the deeprvat-rd repo.
