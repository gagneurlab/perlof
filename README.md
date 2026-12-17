# PERLoF 

<img src="assets/PERLoF_sticker.png" align="right" width="150" alt="PERLoF sticker">

PERLoF (Phenotypic Effect Relative to Loss-of-Function) scores a coding variant by the fraction of
its gene's loss-of-function effect that it carries.

The model (`PerlofModel`) is trained on single-variant summary statistics from Genebass rather than
on individual-level genotypes. For each gene-trait pair, a variant's effect is modelled as its
PERLoF score times the pLoF effect of its gene, and the model is fitted with an inverse-variance
weighted loss. Its inputs are 35 variant annotations (VEP consequences, LOFTEE, splicing, DNA and
protein language model scores, protein structure), and the score is monotone in the variant effect
scores among them.

PERLoF is trained for coding variants only. A (variant, gene) row is coding if it has a coding
consequence or a LOFTEE call on the gene's annotated transcript (MANE Select, else the canonical
one); `perlof.release.CODING_COLUMNS` lists the columns that define this.

## Install

With [uv](https://docs.astral.sh/uv/), from a clone of the repository:

```bash
uv sync --extra dev
```

This creates `.venv/` with the `perlof` package and two command-line tools: `perlof-predict` scores
variants with the released model, `perlof-score` with a single checkpoint. Run them with `uv run`
(for example `uv run perlof-predict --help`) or after `source .venv/bin/activate`. The notebooks in
`analysis/` need `--extra notebooks`, the annotation pipeline `--extra annotation`, and the Genebass
extraction `--extra genebass`. `uv.lock` pins every version; `uv sync --locked` installs exactly
those.

The notebooks assemble the paper figures with `cairosvg`, which needs the system cairo library
(`apt install libcairo2`, `brew install cairo`). They use Arial or Helvetica if installed, else
DejaVu Sans, so the figures can differ slightly in their fonts.

## Score variants

The released model and the precomputed scores will be available on Zenodo and Hugging Face.
<!-- TODO: add the Zenodo DOI and the Hugging Face repository once uploaded -->

### Look up precomputed scores

`coding_snvs_gencode47_scores.parquet` holds the score of every coding SNV of the GENCODE 47
protein-coding genes, one row per (variant, gene), 103.75 million rows. `id` is
`chrom:pos:ref:alt` on GRCh38 (for example `chr1:6871698:C:A`) and `region` is the Ensembl gene id.

```python
import polars as pl

scores = pl.scan_parquet("coding_snvs_gencode47_scores.parquet")
mine = pl.scan_parquet("my_variants.parquet")  # columns id, region
mine.join(scores, on=["id", "region"], how="left").collect()
```

A variant that overlaps two genes has a score for each. A (variant, gene) pair that is missing from
the table is not a coding SNV of that gene. `utils/precompute_coding_SNVs/` builds the table.

### Score with the model

Indels and variants the table does not cover need the model itself. The released model is a
directory, the bundle, that needs no training data or config:

```
perlof_model/
  manifest.yaml                      annotation columns in order, fill values, seeds, models, checksums
  routing.parquet                    id, region and gene fold of every training variant
  seed0/{fold0..fold4,full}.ckpt     ... seed3/
```

```bash
perlof-predict --model perlof_model --annotations my_variants.parquet --output scores.parquet --coding-only
```

or from Python:

```python
from perlof.release import load_bundle, score

bundle = load_bundle("perlof_model")   # on the GPU if there is one
scores = score(bundle, "my_variants.parquet", coding_only=True)
```

The input is a parquet, csv or tsv file with one row per (variant, gene): `id`, `region` and the
model's raw (unscaled) annotation columns, listed in `manifest.yaml`. A missing annotation score can
be null: it is filled with the value the annotation pipeline uses and its `<score>_is_na` flag is
set, so the flag columns can be left out. Absent `consequence_*` columns are taken as 0; any other
absent column is an error. Rows that are not coding are scored with a warning, or dropped with
`--coding-only`.

`utils/annotation/` is the Snakemake pipeline that computes these annotations for a list of
variants. Its output, `vep_annotations_processed_cadd_fill_na.parquet`, can be passed to
`perlof-predict` as it is.

### Held-out scores of training variants

The score is the mean over 4 seeds. Each seed has 6 models: `fold0` to `fold4`, each trained without
one fifth of the 259 training genes, and `full`, trained on all of them. Every variant is scored by a
model that did not train on it:

- a variant of a training gene by the fold model that held out that gene;
- a variant of another gene whose id is a training variant (of some other gene) by a fold model that
  held out that id;
- every other variant by `full`.

The bundle ships all 24 models and the routing is always on, so the scores of training genes can be
compared with those of every other gene. The precomputed scores are made the same way. Next to
`id`, `region` and `score`, the output says how each row was scored:

| column | meaning |
|---|---|
| `model` | the model that scored the row in each seed: `fold0` to `fold4`, or `full` |
| `is_training_row` | the (id, region) pair is a training variant |
| `in_training_gene` | the gene is a training gene |
| `id_in_training_data` | the id is a training variant, of this gene or another |

## Train

`configs/genebass_sumstats.yaml` describes the released model: how its training table is built
(`data`), the model, the training settings, the seed and the number of seeds. It is also the
template for a new experiment.

```bash
mkdir EXP_DIR && cp configs/genebass_sumstats.yaml EXP_DIR/config.yaml   # then edit it
scripts/sumstats_ensemble.sh EXP_DIR
```

`sumstats_ensemble.sh` builds the training table (`scripts/build_training_table.py`), submits one
SLURM GPU job per seed that trains its 6 models, and then writes the bundle to
`EXP_DIR/perlof_model` (`scripts/export_release.py`). A trained experiment directory can also score
variants directly, with the same routing:

```bash
python scripts/sumstats_crossfit.py --apply VARIANTS.parquet --exp-dir EXP_DIR \
    --config EXP_DIR/config.yaml --output OUT.parquet
```

## Data

The data are not part of the repository. Training tables, annotations, experiments, benchmark tables
and third-party inputs live under one data root: the environment variable `PERLOF_DATA`, or `data/`
in the repository if it is unset (`src/perlof/paths.py`). Configs refer to it as
`${PERLOF_DATA}/...`, scripts as `$PERLOF_DATA` and notebooks as `paper_style.DATA_ROOT`.
Third-party inputs go to `$PERLOF_DATA/external/`.

```bash
export PERLOF_DATA=/path/to/perlof_data
```

Where each input comes from, and what needs access:

| input (under `$PERLOF_DATA`) | source | access | used for |
|---|---|---|---|
| `external/genebass/variant_results.mt`, `results.mt` | Genebass, `gs://ukbb-exome-public/500k/results/` (Hail MatrixTables, ~1 TB) | public | training table, Fig. 1c, 2a, 2b (`utils/genebass/`) |
| `external/gencode/gencode.v29.annotation.gtf.gz` | [GENCODE 29](https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_29/gencode.v29.annotation.gtf.gz) (the genes of Genebass) | public | `utils/genebass/` |
| `annotation/reference/gencode.v47.annotation.gtf.gz` | GENCODE 47 (`utils/precompute_coding_SNVs/README.md`) | public | precomputed scores |
| `annotation/*/vep_annotations_processed_cadd_fill_na.parquet` | `utils/annotation/`: VEP 113, LOFTEE and public sources, plus inputs that are our own builds (AbSplice2/Pangolin, GPN-Star, CPT-1, ESM-C, protein domains; `utils/annotation/README.md`) | partly ours | every model input |
| `benchmark_data/`, `external/ukbbgym/` | UKBBGym, ProteinGym and ClinVar tables of the Hugging Face dataset `gagneurlab/ukbbgym` | public | benchmarks (`analysis/benchmarks/`) |
| `external/genebayes/s_het_estimates.genebayes.tsv` | GeneBayes s_het, [Zenodo 10403680](https://zenodo.org/records/10403680) | public | Fig. 2e–g |
| `experiments/perlof/` | the released model and its precomputed scores (Zenodo, Hugging Face) | released by us | every analysis |
| `alternate_training_objective/` | gnomAD v4.1 genomes, CADD v1.7 training set (`scripts/alternate_training_objective/README.md`) | public | Fig. 2d |
| Genomics England | causal variants of solved cases; analysed inside the Genomics England Research Environment | controlled | Fig. 2g (only an aggregate table leaves it) |
| Solve-RD | causal variants and genotypes of solved probands (`SOLVERD_CONFIG`) | controlled | Fig. 2g (only an aggregate table leaves it) |

No UK Biobank individual-level data is used: PERLoF is trained on Genebass's public summary
statistics. The figure notebooks need none of these inputs, only the tables in `analysis/data/`
(see `analysis/README.md`).

## Repository layout

```
src/perlof/
  models/            PerlofModel and its base class
  sumstats_data.py   training table, gene splits, batches, annotation scaling
  train.py           training of one model
  release.py         the model bundle and perlof-predict
  scoring.py         scoring with one checkpoint (perlof-score)
  vep_benchmarks.py  benchmark metrics used by analysis/
scripts/             training table, cross-fitted training and scoring, seed ensembles, bundle
                     export, and the models trained on other objectives (alternate_training_objective/)
configs/             the released model's config and the benchmark configs
analysis/            analyses and paper figures (see analysis/README.md)
utils/               annotation pipeline, Genebass extraction, precomputed scores
tests/               tests on synthetic data
```

`sumstats_data.py`, `train.py` and `scoring.py` come from
[deeprvat2](https://github.com/ShubhankarLondhe/deeprvat2) and
[deeprvat2_analysis](https://github.com/HolEv/deeprvat2_analysis) with their git history;
`git log --follow <file>` shows it.

## Development

```bash
uv run pre-commit install
uv run pytest        # synthetic data, CPU only
```

## License

The source code is under the MIT license and the pre-trained models under CC BY-NC 4.0; see
[LICENSE](LICENSE).
