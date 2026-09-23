# DeepRVAT2 sumstats

Train the DeepRVAT2 gene impairment model from **single-variant summary statistics**
(e.g. Genebass) instead of individual-level genotypes and phenotypes, then compute
burdens with it and benchmark it against the individual-level (WES-trained) model.

The per-variant objective reuses the stock `DeepSet` model and training loop: the data
preparation lays out one pseudo-sample per variant such that the standard masked MSE
*is* the inverse-variance-weighted summary-statistic loss. See
[docs/method.md](method.md) and [docs/training.md](training.md).

## Layout

```
src/deeprvat2_sumstats/
  model.py               DeepSet / DeepSetAggPhiOnly        (from deeprvat2)
  sumstats_data.py       summary-statistic data prep         (from implement_sumstat_training.ipynb)
  train_wes_hyperopt.py  training loop, wandb sweeps          (from deeprvat2_analysis hpopt_1_5)
  wes_data_loader.py     gene split, annotation scaling, WES data prep
  run_burdens.py         variant scoring, burdens, BGEN, allele counts (CLI)
configs/                 run configs
docs/                    mkdocs site
tests/                   synthetic-data tests (no real data)
```

`model.py`, `train_wes_hyperopt.py`, `wes_data_loader.py` and `run_burdens.py` were
extracted with their git history from
[deeprvat2](https://github.com/ShubhankarLondhe/deeprvat2) and
[deeprvat2_analysis](https://github.com/HolEv/deeprvat2_analysis):
`git log --follow <file>` shows where each came from.

## Install

```bash
mamba env create -f environment.yaml
mamba activate deeprvat2_sumstats
pip install -e ".[dev,docs]"
pre-commit install
```

## Use

```python
from deeprvat2_sumstats.sumstats_data import prepare_data_sumstats
from deeprvat2_sumstats.train_wes_hyperopt import run_trainer_sweep_local
```

Full example in [docs/training.md](training.md). Burdens and association-test
inputs: `deeprvat2-sumstats-burdens --help`, see [docs/burdens.md](burdens.md).

## Development

```bash
pytest               # runs on synthetic data, CPU only
mkdocs serve         # docs at http://127.0.0.1:8000
```

Data never goes into the repository: `.gitignore` excludes parquet / pickle /
checkpoint / wandb files, and the `nbstripout` pre-commit hook strips notebook outputs,
which can contain UK Biobank data.

## License

MIT for the source code; see [LICENSE](https://github.com/HolEv/deeprvat2_sumstats/blob/main/LICENSE).
