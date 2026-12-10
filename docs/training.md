# Training

The released PERLoF model is `perlof`: a `PerlofModel` with leaky tanh (tanh + 0.05 z) on its
monotone path, trained on the AC 1 variants of 278 gene-trait units of 259 genes (selected and anchored by
their LOFTEE HC calls), cross-fitted over 5 gene folds, and the mean of 4 such runs that differ only in
their seed. One file describes it,
`configs/genebass_sumstats.yaml`, which is also the template of an experiment's config:

* `seed` and `n_seeds`: the ensemble's members train with `seed` + 0 .. `n_seeds` - 1;
* `data`: how the training data is made (see [Data](data.md)); `scripts/build_training_table.py`
  builds it into one parquet file, the training table, at `training_table`;
* `model`: the arguments of `PerlofModel`, the only place they are set;
* `training`: batches, EMA, checkpointing, early stopping and the Lightning trainer.

## An experiment

```text
EXP_DIR/
  config.yaml                  hand-written: data, model, training, seed, n_seeds (+ ensemble_of, appended)
  training_table.parquet       built from `data` (unless `training_table` points elsewhere)
  seed<k>/config.yaml          generated: config.yaml with seed + k
  seed<k>/crossfit/<model>/    fold0 .. fold4, full: the checkpoint and train_config.yaml,
                               the config that model trained with
```

```bash
mkdir EXP_DIR && cp configs/genebass_sumstats.yaml EXP_DIR/config.yaml   # then edit it
scripts/sumstats_ensemble.sh EXP_DIR
```

Edit only `EXP_DIR/config.yaml`; the seed configs are rewritten from it. A seed that has trained
already is not submitted again, with a warning if its config is no longer the one
`EXP_DIR/config.yaml` gives. A change of `data` needs a new table: give `training_table` a new path
(or drop it, for `EXP_DIR/training_table.parquet`); training refuses a table built from another
`data`.

| Piece | Module |
|---|---|
| `PerlofModel`, `SumStatModelBase`, `load_model`, `score_variants` | `perlof.models` |
| `load_training_table`, `split_train_val`, `drop_heldout`, `make_batches`, `smart_standardize` | `perlof.sumstats_data` |
| `train_once`, `WeightEMA`, `DelayedModelCheckpoint`, `DelayedEarlyStopping` | `perlof.train` |
| `cmd_vep` (CLI `perlof-score`) | `perlof.scoring` |
| fold models, held-out scores, routing and `--apply` | `scripts/sumstats_crossfit.py` |

## How the objective is encoded

`make_batches` lays out a batch with one row per **variant**, so that the masked MSE of
`SumStatModelBase.training_step` is exactly $\mathcal{L}_{\text{SumStat}}$ (see
[Method](method.md)). With $V$ variants and $U$ units:

* `variant_sample_idx = arange(V)` and `variant_gene_idx` = the variant's unit, so the
  scores scattered to `[V, U]` hold $\varphi(\mathbf{x}_k)$ in the variant's unit column;
* `phenotypes[k, j(k)]` $= \hat\beta_k$, zero elsewhere;
* `beta1` holds the units' pLoF anchors $\beta_{1,j}$, so $\hat y_k = \beta_{1,j}\,\varphi_k$;
* the train `phenotype_mask[k, j(k)]` $= w_k / W_j$ (float). `training_step` divides the masked
  squared error by `phenotype_mask.sum()`, which is then $U$: every unit counts equally,
  whatever its number of variants.

The val batch gets a **boolean** mask, which `on_validation_epoch_end` indexes with.
`val_avg_correlation`, the checkpoint and early-stopping metric, is the mean over the val units
of Pearson $r(\hat\beta_k \operatorname{sign}\beta_{1,j},\ \varphi_k)$.

## The model and its training

`model` in `configs/genebass_sumstats.yaml`: the scores enter monotonically, range-scaled onto
[0, 1] and clamped to `score_clamp` ([0, .inf]), a missing score at 0 (the benign end), each
scaled by a context gate; a small unconstrained part beside the monotone core (`free_skip`,
shrunk by its l2 penalty); anchors learned from the pLoF anchor after a 100-epoch warm-up
(`beta1_free`, `beta1_warmup_epochs`), with the penalty that pulls the mean score of the LOFTEE HC
variants to 1 (`anchor_penalty`), which fixes the scale of the score. The module docstring of
`perlof.models.perlof` gives the equations.

`training`: mini-batches of 16 units, a weight EMA (`ema_decay`) that validation and the
checkpoint use, no checkpoint and no early stopping before epoch 200. Validation logs
`val_avg_correlation`, `val_free_rms` (the size of the free part) and `val_beta1_rel_change`
(how far the anchors moved). The metrics go to `<model dir>/logs/metrics.csv`; with a
`training.wandb` block (`project`, `entity`) they go to wandb instead.

## Cross-fitting

The training table assigns every gene to one of 5 folds (`fold`). `scripts/sumstats_crossfit.py`
trains, for each fold k, a model on the genes outside it (`fold0` … `fold4`), and a `full` model on
all genes; each splits its genes into train and val units (`split_train_val`). Rows of other genes
that share a variant id with fold k are dropped from `fold<k>`'s data.

```bash
python scripts/sumstats_crossfit.py --exp-dir EXP --train fold0    # ... fold4, full (or 0..5)
python scripts/sumstats_crossfit.py --exp-dir EXP --score           # once all six are trained
```

`--score` writes the held-out score of every training variant (`training_variant_scores.parquet`,
from the fold model that has not seen its gene), the score of every model on every training
variant, and the per-unit correlations. `--config` defaults to `configs/genebass_sumstats.yaml`.

## The ensemble

```bash
scripts/sumstats_ensemble.sh /path/to/experiments/perlof
```

builds the training table if needed, writes `seed0/ .. seed<n_seeds - 1>/config.yaml` (the config
with `seed` + k), submits one GPU job per seed (`scripts/sumstats_crossfit_packed.sbatch`: the six
models in parallel, then `--score`) and appends `ensemble_of`, the seed dirs, to the experiment's
`config.yaml`. `DRY_RUN=1` prints the
`sbatch` calls instead of submitting. Single runs differ between seeds on non-coding variants;
ensembles of 4 or more do not.

## Scoring variants

```bash
python scripts/sumstats_crossfit.py --apply VARIANTS.parquet --exp-dir /path/to/experiments/perlof \
    --config /path/to/experiments/perlof/config.yaml --output OUT.parquet
```

`VARIANTS.parquet` needs `id`, `region` and the 58 raw (unscaled) annotation columns. Each variant
is scored by a model that has not seen it: a variant of a training gene by the fold model that held
out that gene, a variant of another gene whose id is a training variant by a fold model that held
out that id, everything else by the `full` model (column `model`). With `ensemble_of` the score is
the mean over the seeds. `--apply` reads only the experiment dir: the checkpoints and
`training_variant_scores.parquet`.

For anyone without the experiment dirs, `scripts/export_release.py` writes the ensemble as a
1 MB bundle that `perlof-predict` scores with, see [Scoring variants](scoring.md).

One model alone scores with `perlof-score`. A checkpoint (`<model dir>/best_model.ckpt`) carries
the model class, the annotation list and the annotation scaling fitted on its training variants,
so `load_model(path)` needs nothing else:

```bash
perlof-score --annotation-file annotations.parquet --model-dir <model dir> \
    --model-name perlof --output scores.parquet
```

Only checkpoints of p29 (and of models built on its architecture, `scripts/alternate_training_objective`)
load; those of the earlier releases `p16_rawema` (PERLoF) and `p19_feat` (PERLoF+) no longer do.
