# Benchmarks

PERLoF (and its search versions) against the variant scores of `configs/benchmarks.yaml`.
Missing scores are imputed as in the `*_fill_na` annotation, so a score that cannot rate a
variant is penalised, not dropped.

| notebook | what |
|---|---|
| `perlof_benchmarks_data.ipynb` → `perlof_benchmarks_figure.ipynb` | the same split in two: data to `analysis/data/perlof_benchmarks_<model>/`, figures from it |
| `ukbbgym/ukbbgym_binary_traits.ipynb` | **Fig 2b**: UKBBGym on Genebass binary traits (Spearman ρ with the SAIGE per-variant effect), the forest panel as Fig 1e (reads the Genebass tables under `$PERLOF_DATA`; caches to `analysis/data/ukbbgym_binary_<model>/`). Needs `coding_snvs_competitor_scores.parquet` from `utils/precompute_coding_SNVs/add_competitor_scores.py`, which is not in git |
| `extract_benchmark_variants.ipynb` | the benchmark variant sets, as input for the annotation pipeline |

REVEL, popEVE, MisFit and RovHer, the comparators that are not PERLoF inputs, come from the annotation
pipeline (`utils/annotation`, tools `revel`, `popeve`, `misfit`, `rovher`), like every other score.

Run from this folder (`ukbbgym/` from its own). The
ukbbgym notebooks also need the `ukbbgym` repo next to this one (`../../../ukbbgym` from
`analysis/benchmarks/`). `perlof_benchmarks*` write the paper panel tables (fig 1c, 2a, and
supp. S4, S5, S6, which fig 2e also uses, and S8) to `analysis/data/` and svgs to
`analysis/paper_figures/benchmarks/`.
