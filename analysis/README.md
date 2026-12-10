# Analyes and paper figures of the PERLoF paper

* PERLoF is trained on coding variants and reads every variant as one, so its
  scores of other variants mean nothing. Every analysis works on the coding (variant, gene) rows: a coding
  consequence or a LOFTEE call (`perlof.release.CODING_COLUMNS`, `perlof.release.is_coding`). There are no
non-coding benchmarks.

* `*_data.ipynb` reads the inputs under the data root and writes small tables to `data/`;
  `*_figure.ipynb` reads only those tables. Run the data notebook first, or copy its export into
  `data/` (each figure notebook names the folder it reads).


* Run every notebook from its own folder: paths are relative to it, and the notebooks put
  `_shared/` on `sys.path` themselves.


| folder | question | notebooks, in run order | paper panels |
|---|---|---|---|
| `benchmarks/` | PERLoF against other scores: UKBBGym, ProteinGym, ClinVar | `perlof_benchmarks_data` → `perlof_benchmarks_figure`; `ukbbgym/ukbbgym_binary_traits`; `extract_benchmark_variants` (the variant sets for the annotation pipeline) | 1e, 1f, 2b, 2c; supplement. See its README |
| `variant_effects/` | is a variant's effect the PERLoF fraction of its gene's pLoF effect? | `variant_effects_data` → `variant_effects_figure` | 1c, 2a |
| `perlof_atlas/` | PERLoF on every possible coding SNV: per consequence and LOFTEE call, along the transcript, by trinucleotide context | `perlof_atlas_data` → `perlof_atlas_figure` | 1d; supplement |
| `alternate_training_objective/` | the same model trained on AVI's and CADD's objectives: is PERLoF's objective the better one? | the jobs in `scripts/alternate_training_objective/` → `alternate_training_objective_data` → `alternate_training_objective_figure` | 2d |
| `gene_constraint/` | does a variant's frequency follow s_het × PERLoF (mutation–selection balance)? | `af_dependency` | 2e, 2f |
| `rare_disease/gene_prioritization/` | rank of the causal SNV of rare-disease cases (Genomics England, Solve-RD) | `solverd_variant_ranking` → `solverd_gene_ranking_figure_GEL` | 2g; supplement |
| `ac_threshold/` | does training on variants up to a higher allele count change PERLoF? | the jobs of its README → `ac_threshold_figure` | supplement |
| `_shared/` | modules the notebooks import (below) | | |

`paper_style.FIGURE_LAYOUTS` maps every panel to the notebook that draws it.



