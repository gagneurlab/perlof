# Analyses

The analyses and paper figures of PERLoF. The model itself is in `src/`, the train / apply
commands in `scripts/`, and the data-preparation pipelines in `utils/`.

| folder | what |
|---|---|
| `_shared/` | modules the notebooks import: paper style and saving, calibration estimator, benchmark suite |
| `benchmarks/` | PERLoF against other scores: UKBBGym, ProteinGym, ClinVar, COSMIC, the coding GPN-MSA sets |
| `calibration/` | is PERLoF the fraction of the gene's pLoF effect? Quantitative traits, Genebass disease, BRCA1/2 |
| `gene_constraint/` | do the scores depend on the gene's constraint (s_het)? |
| `rare_disease/` | Solve-RD: ranking the causal gene of rare-disease probands |
| `drug_targets/` | PERLoF on drug-target genes (GCK, PCSK9) |
| `perlof_atlas/` | PERLoF on every possible coding SNV |
| `score_monotonicity/` | how PERLoF responds when one input score is varied |
| `feature_correlations/` | how PERLoF depends on its inputs: monotonicity of the current model (p29) in every input |
| `alternate_training_objective/` | the same model trained on other objectives (AVI's rare vs common, CADD's): is PERLoF's objective the better one? Training and benchmarks in `scripts/alternate_training_objective/` |

Local only (in `.gitignore`, not tracked): `data/` and `paper_figures/output/` (saved figures).

`data/` (`paper_style.DATA_DIR`) holds every table the notebooks share: the panel tables directly in it, each
data-notebook export with several files in a folder of its own (`perlof_benchmarks_<PERLOF>/`, `perlof_atlas_<PERLOF>/`,
`alternate_training_objective/`), and downloaded data in `external/`.

## Conventions

* **Coding variants only.** PERLoF is trained on coding variants and reads every variant as one, so its
  scores of other variants mean nothing. Every analysis works on the coding (variant, gene) rows: a coding
  consequence or a LOFTEE call (`perlof.release.CODING_COLUMNS`, `perlof.release.is_coding`). There are no
  non-coding benchmarks.
* Run every notebook from its own folder: paths are relative to it, and the notebooks put
  `_shared/` on `sys.path` themselves.
* `*_data.ipynb` reads the inputs under the data root (`PERLOF_DATA`, `paper_style.DATA_ROOT`) and writes small tables to `data/`;
  `*_figure.ipynb` reads only those tables, so it runs anywhere. Run the data notebook first,
  or copy its export into `data/` (each figure notebook names the folder it reads).
* Tables are parquet and never committed (`.gitignore`: they derive from UK Biobank data).
* Figures: `paper_style.save_figure` writes pdf, png (300 dpi) and svg.
