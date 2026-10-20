# Training

`prepare_data_sumstats` builds batches in which one pseudo-sample is one **variant**,
laid out so that the masked MSE of `SumStatModelBase.training_step` is exactly
$\mathcal{L}_{\text{SumStat}}$ (see [Method](method.md)).

| Piece | Module |
|---|---|
| `PerLoFModel`, `SumStatModelBase`, `build_model`, `load_model` | `perlof.models` |
| `prepare_data_sumstats`, `make_batch_sumstats`, `standardize_batches`, gene splits, dataloaders | `perlof.sumstats_data` |
| `train_once`, `run_trainer_sweep_local`, feature/arch selection | `perlof.train` |
| `cmd_vep` (scoring with a trained model) | `perlof.scoring` |

## How the objective is encoded

With $S = V$ pseudo-samples and $G$ genes:

* `variant_sample_idx = arange(V)`, `variant_gene_idx` = the variant's gene, so
  `all_scores[k, j]` $= \varphi(\mathbf{x}_k)$ if $j = g(k)$ and 0 elsewhere;
* `phenotypes[k, g(k)]` $= \hat\beta_k$, zero elsewhere;
* `betas` = the calibration anchors $\beta_{1,j}$, so $\hat y = \varphi\,\beta_1 + b_j$;
* train `phenotype_mask[k, g(k)]` $= w_k / W_j$ (float). `training_step` divides the
  masked squared error by `phenotype_mask.sum()`, which is then exactly $G$.

The val batch gets a **boolean** mask, because `on_validation_epoch_end` indexes with
it. `val_avg_abs_correlation` is then the per-gene correlation between $\hat\beta_k$
and $\varphi(\mathbf{x}_k)$.

**One possible deviation from the method:** the per-gene offset $b_j$ is learned
(`gene_bias: free` or `shrunk`) unless `gene_bias: zero` fixes it at 0, as the method's
$\beta_{0,j} = 0$ does. Within-gene correlation is intercept-invariant, so model selection is
unaffected, but a learned offset does absorb part of the gene's mean effect.

## Training the PerLoF model

`configs/genebass_sumstats.yaml` is the PerLoF model, `p29_permask_balanced_hcz3` of
`analysis/model_search` (`HANDOVER_ROUND29.md`): a `PerLoFModel`
(`perlof.models.perlof`) trained on the AC 1 variants of gene-trait pairs (one
trait per burden mask per gene, `sumstats.traits_per_gene: per_mask`), with a small
unconstrained part beside the monotone core (`free_skip`), anchors learned after a 100-epoch
warm-up with the pooled LOFTEE HC anchor penalty, weight EMA and no checkpoint before epoch
200. These are also `PerLoFModel`'s defaults. The earlier releases, `p16_rawema` (PERLoF) and
`p19_feat` (PERLoF+), set `free_skip: null`, `beta1_free: false`, `anchor_penalty: null` and
`score_clamp: [0, 1.5]` (`configs/genebass_sumstats_vesm.yaml`,
`configs/genebass_sumstats_plus_vesm.yaml`); their checkpoints load as they were trained. The
score is an ensemble, the mean of 4 cross-fitted runs of this config that differ only in their seed:

```bash
scripts/sumstats_ensemble.sh /path/to/experiments/perlof 4
```

This writes `seed0/ .. seed3/` (the config with `repeat: rep0 .. rep3`), submits one GPU job
per seed (`sumstats_crossfit_packed.sbatch`: the 5 fold models and the full model in parallel,
then the held-out scores) and writes the ensemble's `config.yaml`, which lists the seed dirs
under `ensemble_of`. `DRY_RUN=1` prints the `sbatch` calls instead of submitting. Once the jobs
are done the experiment dir scores variants like any crossfit experiment, each variant with
the models that have not seen its gene:

```bash
python scripts/sumstats_crossfit.py --apply VARIANTS.parquet --exp-dir /path/to/experiments/perlof \
    --config /path/to/experiments/perlof/config.yaml --output OUT.parquet
```

A single run (one seed) is `sumstats_crossfit.sbatch`, or `sumstats_crossfit_packed.sbatch`
from a dir holding its `config.yaml`. Single runs differ between seeds on non-coding variants;
ensembles of 4 or more do not (`analysis/model_search/ROUND9.md`).

The checkpoint lands in `<model dir>/best_model.ckpt`. Its hparams carry the model class,
the annotation list and the fitted annotation scaling, so it can be scored without the config:

```bash
perlof-score --annotation-file annotations.parquet --model-dir <model dir> \
    --model-name perlof --output scores.parquet
```

`train_once(..., this_run=None)` trains without wandb; `run_trainer_sweep_local` logs to wandb
(`training.config.wandb_project` / `wandb_entity`).

## Untrained floor

The (unfitted) sum of AlphaMissense and LOFTEE-HC, correlated with the target within
each gene, is the floor a trained model has to clear. On the current data prep it is
`avg_abs_correlation` 0.081 (train) / 0.113 (val).
