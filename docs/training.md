# Training

Training reuses the WES training loop unchanged. Only the data preparation is new:
`prepare_data_sumstats` builds batches in which one pseudo-sample is one **variant**,
laid out so that the stock `DeepSet.training_step` computes exactly
$\mathcal{L}_{\text{SumStat}}$ (see [Method](method.md)).

| Piece | Module |
|---|---|
| `DeepSet` / `DeepSetAggPhiOnly` | `deeprvat2_sumstats.model` |
| `prepare_data_sumstats`, `make_batch_sumstats`, `_trait_scale` | `deeprvat2_sumstats.sumstats_data` |
| `train_once`, `run_trainer_sweep_local`, feature/arch selection | `deeprvat2_sumstats.train_wes_hyperopt` |
| `_split_seed_genes`, `standardize_batches`, dataloaders | `deeprvat2_sumstats.wes_data_loader` |

## How the objective is encoded

With $S = V$ pseudo-samples and $G$ genes:

* `variant_sample_idx = arange(V)`, `variant_gene_idx` = the variant's gene, so
  `all_scores[k, j]` $= \varphi(\mathbf{x}_k)$ if $j = g(k)$ and 0 elsewhere;
* `phenotypes[k, g(k)]` $= \hat\beta_k$, zero elsewhere;
* `betas` = the calibration anchors $\beta_{1,j}$, so $\hat y = \varphi\,\beta_1 + b$;
* train `phenotype_mask[k, g(k)]` $= w_k / W_j$ (float). `training_step` divides the
  masked squared error by `phenotype_mask.sum()`, which is then exactly $G$.

The val batch gets a **boolean** mask, because `on_validation_epoch_end` indexes with
it. `val_avg_abs_correlation` is then the per-gene correlation between $\hat\beta_k$
and $\varphi(\mathbf{x}_k)$.

`tests/test_sumstats_training.py::test_batch_layout_encodes_sumstat_objective` asserts
that the two losses agree, so a drift in the mask construction fails CI instead of
silently training a differently weighted model.

**One deviation from the method:** `bias_single_gene` is a learned per-gene parameter,
where the method fixes $\beta_{0,j} = 0$. Within-gene correlation is intercept-invariant,
so model selection is unaffected, but a learned offset does absorb part of the gene's
mean effect.

## Training the PerLoF model

`configs/genebass_sumstats.yaml` is the PerLoF model, `p29_permask_balanced_hcz3` of
`notebooks/perlof_search` (`HANDOVER_ROUND29.md`): a `PerLoFModel`
(`deeprvat2_sumstats.models.perlof`) trained on the AC 1 variants of gene-trait pairs (one
trait per burden mask per gene, `sumstats.traits_per_gene: per_mask`), with a small
unconstrained part beside the monotone core (`free_skip`), anchors learned after a 100-epoch
warm-up with the pooled LOFTEE HC anchor penalty, weight EMA and no checkpoint before epoch
200. These are also `PerLoFModel`'s defaults. The earlier releases, `p16_rawema` (PERLoF) and
`p19_feat` (PERLoF+), set `free_skip: null`, `beta1_free: false`, `anchor_penalty: null` and
`score_clamp: [0, 1.5]` (`configs/genebass_sumstats_vesm.yaml`,
`configs/genebass_sumstats_plus_vesm.yaml`); their checkpoints load as they were trained. Their
predecessor, `GatedMonoModel`, is `configs/genebass_sumstats_gated_mono.yaml`. The score is an
ensemble, the mean of 4 cross-fitted runs of this config that differ only in their seed:

```bash
notebooks/sumstats_ensemble.sh /path/to/experiments/perlof 4
```

This writes `seed0/ .. seed3/` (the config with `repeat: rep0 .. rep3`), submits one GPU job
per seed (`sumstats_crossfit_packed.sbatch`: the 5 fold models and the full model in parallel,
then the held-out scores) and writes the ensemble's `config.yaml`, which lists the seed dirs
under `ensemble_of`. `DRY_RUN=1` prints the `sbatch` calls instead of submitting. Once the jobs
are done the experiment dir scores variants like any crossfit experiment, each variant with
the models that have not seen its gene:

```bash
python notebooks/sumstats_crossfit.py --apply VARIANTS.parquet --exp-dir /path/to/experiments/perlof \
    --config /path/to/experiments/perlof/config.yaml --output OUT.parquet
```

A single run (one seed) is `sumstats_crossfit.sbatch`, or `sumstats_crossfit_packed.sbatch`
from a dir holding its `config.yaml`. Single runs differ between seeds on non-coding variants;
ensembles of 4 or more do not (`notebooks/perlof_search/ROUND9.md`).

## Running a DeepSet training

The config is `configs/genebass_sumstats_deepset.yaml`: the model / trainer settings plus the
`sumstats` block that drives the data preparation.

```python
from pathlib import Path

import yaml

from deeprvat2_sumstats.sumstats_data import prepare_data_sumstats
from deeprvat2_sumstats.train_wes_hyperopt import (
    run_trainer_sweep_local,
    save_standardize_dict,
)

with open("configs/genebass_sumstats_deepset.yaml") as f:
    config = yaml.safe_load(f)

exp_dir = Path("/path/to/experiments/sumstats_run_1")
exp_dir.mkdir(parents=True, exist_ok=True)
anno_cols = config["rare_variant_annotations"]

batch_dict, betas, standardize_dict, variant_df, scales = prepare_data_sumstats(
    config, anno_cols, seed_gene_val_frac=0.3
)
save_standardize_dict(standardize_dict, exp_dir)

s = config["sumstats"]
config["run_name"] = f"{s['variant_threshold_col']}_{s['variant_threshold']}"
run_trainer_sweep_local(
    config=config,
    log_dir=exp_dir / "logs",
    batch_dict_all=batch_dict,
    betas=betas,
    anno_cols_all=anno_cols,
    feature_groups=None,
    feature_group_sets=None,
    arch_presets=None,
    standardize_dict=standardize_dict,
    checkpoint_dir=exp_dir / config["run_name"],
    sweep_mode=False,
)
```

`run_trainer_sweep_local` logs to wandb (`training.config.wandb_project` /
`wandb_entity`). To train without wandb, call `train_once(..., this_run=None)` with the
same arguments plus `log_dir`.

The checkpoint lands in `<checkpoint_dir>/best_model.ckpt`. Its hparams carry the
annotation list and the fitted annotation scaling, so it can be scored without the
config (see [Burdens & benchmarking](burdens.md)).

## Untrained floor

The (unfitted) sum of AlphaMissense and LOFTEE-HC, correlated with the target within
each gene, is the floor a trained model has to clear. On the current data prep it is
`avg_abs_correlation` 0.081 (train) / 0.113 (val).
