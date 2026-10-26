# Benchmarks

PERLoF (and its search versions) against the variant scores of `configs/benchmarks.yaml`.
Missing scores are imputed as in the `*_fill_na` annotation, so a score that cannot rate a
variant is penalised, not dropped.

| notebook | what |
|---|---|
| `perlof_benchmarks.ipynb` | all benchmark panels of the paper for PERLoF, in one notebook (cluster) |
| `perlof_benchmarks_data.ipynb` → `perlof_benchmarks_figure.ipynb` | the same split in two: data on the cluster to `export/perlof_benchmarks_<model>/`, figures anywhere |
| `ukbbgym/ukbbgym_correlations.ipynb` | Spearman ρ with the Genebass carrier mean phenotype per gene-trait pair |
| `ukbbgym/ukbbgym_variance_explained.ipynb` | variance explained: detectable ceiling and captured variance |
| `extract_benchmark_variants.ipynb` | the benchmark variant sets, as input for the annotation pipeline |
| `add_revel_popeve.py` | adds REVEL and popEVE to the benchmark annotation files (the Genebass master table has them) |
| `add_misfit.py` | adds MisFit_D and MisFit_S to all benchmark annotation files, the Genebass master table included |

Run from this folder (`ukbbgym/` from its own). The
ukbbgym notebooks also need the `ukbbgym` repo next to this one (`../../../ukbbgym` from
`analysis/benchmarks/`). `perlof_benchmarks*` write the paper panel tables (fig 1c, 2a, and
supp. S4, S5, S6, which fig 2e also uses, and S8) to `analysis/paper_figures/data/` and svgs to
`analysis/paper_figures/benchmarks/`.
