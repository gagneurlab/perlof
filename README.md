# PERLoF

PERLoF (Phenotypic Effect Relative to Loss-of-Function) scores a variant by the fraction of its gene's pLoF effect. The model
(`PerlofModel`) is monotone in the input variant scores and is trained from
**single-variant summary statistics** (Genebass) instead of individual-level genotypes
and phenotypes: per gene-trait pair, a variant's effect is modelled as PERLoF × the
gene's pLoF effect, with the inverse-variance-weighted summary-statistic loss. See
[docs/method.md](docs/method.md) and [docs/training.md](docs/training.md).

## Layout

```
src/perlof/
  models/                PerlofModel (perlof.py), the shared base class and annotation classes
  sumstats_data.py       the training table, gene splits, batches, annotation scaling
  train.py               training of one model (train_once) and its callbacks
  release.py             the portable model bundle and scoring with it (CLI: perlof-predict)
  scoring.py             scoring variants with a trained model (CLI: perlof-score)
  vep_benchmarks.py      benchmark metrics used by analysis/
scripts/                 the training table (build_training_table.py), crossfit training and
                         scoring (sumstats_crossfit.py), seed ensembles (sumstats_ensemble.sh),
                         the model trained on other objectives (alternate_training_objective/)
configs/                 genebass_sumstats.yaml (the PERLoF model, its training and, under `data`,
                         how its training data is made), benchmark configs
analysis/                analyses and paper figures, see analysis/README.md
utils/                   data preparation: annotation pipeline, Genebass extraction, precomputed scores
docs/                    mkdocs site
tests/                   synthetic-data tests (no real data)
```

`sumstats_data.py`, `train.py` and `scoring.py` started as files of
[deeprvat2](https://github.com/ShubhankarLondhe/deeprvat2) and
[deeprvat2_analysis](https://github.com/HolEv/deeprvat2_analysis), extracted with their
git history: `git log --follow <file>` shows where each came from.

## Install

```bash
mamba env create -f environment.yaml
mamba activate perlof
pip install -e ".[dev,docs]"
pre-commit install
```

## Data

Everything that is not in the repository (training tables, annotations, experiments, benchmark tables,
third-party inputs) lives below one directory, the data root: the environment variable `PERLOF_DATA`,
else `data/` in the repository (`src/perlof/paths.py`). Configs write such paths as
`${PERLOF_DATA}/...`, scripts use `$PERLOF_DATA`, notebooks `paper_style.DATA_ROOT`. Third-party
inputs go to `$PERLOF_DATA/external/` (e.g. `gencode/`, `genebass/`, `genebayes/`, `cadd/`, `ukbbgym/`).

```bash
export PERLOF_DATA=/path/to/perlof_data
```

## Use

```bash
# the training table (the `data` recipe of configs/genebass_sumstats.yaml), the one data file training reads
python scripts/build_training_table.py --output training_table.parquet
# train the cross-fitted models of one seed and score their held-out variants
python scripts/sumstats_crossfit.py --help
# an ensemble over seeds
scripts/sumstats_ensemble.sh EXP_DIR 4
# score new variants with the released model (a bundle directory)
perlof-predict --model perlof_model --annotations variants.parquet --output scores.parquet
```

What a bundle holds, the input columns and the precomputed exonic scores: [docs/scoring.md](docs/scoring.md).

Full example in [docs/training.md](docs/training.md).

## Development

```bash
pytest               # runs on synthetic data, CPU only
mkdocs serve         # docs at http://127.0.0.1:8000
```

Data never goes into the repository: `.gitignore` excludes parquet / pickle /
checkpoint / wandb files, and the `nbstripout` pre-commit hook strips notebook outputs,
which can contain UK Biobank data.

## License

MIT for the source code; see [LICENSE](LICENSE).
