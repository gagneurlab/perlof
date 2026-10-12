# Step A (remote): export the data bundle for the PerLoF drug-target analysis

Run on the remote, in the repo `HolEv/deeprvat2_sumstats`. **Only export data. No analysis, no plots.**
I have to approve every step here, so:

- write **one** script, `benchmarks/drugtarget/export_bundle.py`;
- run it **once**;
- print a summary;
- stop.

Don't explore beyond what the script needs. Read `perlof_benchmarks.ipynb`, `configs/deeprvat_benchmarks.yaml` and the `db.score_all` / `db.routing_table` code in `deeprvat_benchmarks.py`, then write the script.

The analysis happens later, on my local machine, from this bundle alone. The bundle must therefore be **self-contained**: no paths back to the remote are needed.

## What to export

Write everything to `export/drugtarget_bundle/`, as parquet unless stated otherwise.

1. **`proteingym_scored.parquet`**: all of `scores['proteingym']` from
   `db.score_all(cfg, dict(cfg['deeprvat_models']), rerun=False, sets=('genebass', 'proteingym', 'clinvar'))`.
   - Keep all assays, all variant classes, all score columns, plus the DMS_score and its orientation.
   - Use `rerun=False`: if the cache is missing, stop and tell me; don't re-score.
2. **`proteingym_reference.csv`**: the ProteinGym reference file (`DMS_substitutions.csv`), copied as is.
3. **`genebass_scored.parquet`**: `scores['genebass']`, all genes and all traits in it (single-variant β̂, SE, AC, consequence/LOFTEE columns, all score columns).
4. **`genebass_binary_scored.parquet`**: the binary-trait single-variant table used by the existing disease calibration in `benchmarks/calibration_plots.py`, with the scores joined and in the same format. If the table is too large, restrict it to genes that appear in the ProteinGym reference file and say so.
5. **`genebass_gene_results.parquet`**: Genebass gene-level burden results (all masks, quantitative and binary traits), if they exist on the remote. This is used for the candidate screen.
6. **`phenotype_manifest.parquet`**: the Genebass phenotype manifest (phenocode, description, trait_type, n_cases, n_controls).
7. **`clinvar_scored.parquet`**: `scores['clinvar']` (or the rows from `db.load_clinvar`).
8. **`routing.parquet`**: the output of `db.routing_table`. Also, per gene: training gene (yes/no), its training trait, and its cross-fitting fold.
9. **`calibration_anchor.parquet`**: the per gene–trait pLoF anchors β₁ (and their SE) as computed in `calibration_plots.py`, for quantitative and binary traits.
10. **`config_snapshot/`**: copies of `configs/deeprvat_benchmarks.yaml`, `configs/benchmarks.yaml` and the `deeprvat_models` mapping (model name → experiment).
11. **`code_snapshot/`**: copies of these files, so the local agent can reuse the conventions:
    - `deeprvat_benchmarks.py`
    - `calibration_plots.py`
    - `paper_style.py`
    - `paper_panels.py`
    - `src/deeprvat2_sumstats/sumstats_data.py`
12. **`MANIFEST.md`**: for each file, give
    - source path on the remote, row count, columns, size;
    - the git commit hash of the repo;
    - the date;
    - which PerLoF models are included (expected: `p16_rawema_ens8` = PerLoF, `p19_feat_ens8` = PerLoF+).

## Rules

- **Summary-level data only.** Before writing, assert that no table has a sample/individual ID column (e.g., `eid`, `sample`, `s`, `IID`). If one does, stop and tell me.
- Don't download anything from the internet in this step. The local step does that.
- Don't modify existing files or caches. Don't commit `export/`; add it to `.gitignore`.
- At the end, print the total bundle size and a ready-to-run line to copy it to my machine, e.g. `rsync -avP <remote>:<abs_path>/export/drugtarget_bundle/ ~/Documents/perlof_drugtarget/bundle/`.
