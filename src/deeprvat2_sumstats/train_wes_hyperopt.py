"""Hyperopt runner for DeepRVAT 1.5 (local WES models).

Searches over annotation sets and model architectures at the same time. The
training loop is the one from ``wes_training/train_wes.ipynb`` (single full batch,
``models_anngeno``, betas from the seed genes, phi_only); this script only adds

  * the data being prepared *once* per process over the annotation superset, with
    each trial slicing its annotation columns out of the cached batch,
  * feature groups / named feature sets resolved per trial,
  * architecture presets resolved per trial,
  * wandb sweep plumbing (dotted keys such as ``model.config.phi_layers`` override
    the corresponding config entry).

Typical use::

    wandb sweep --project deeprvat_1_5_hpopt --entity deeprvat2 sweep_stage_a_annotations.yaml
    sbatch run_hpopt.sbatch          # after setting SWEEP_ID
"""

import argparse
import copy
import gc
import hashlib
import json
import logging
import os
import pickle
import re
import sys
from pathlib import Path

import torch
import yaml
import pytorch_lightning as lt
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
import wandb

import deeprvat2_sumstats.model as deeprvat_models
from deeprvat2_sumstats.sumstats_data import make_gene_batch_dataloader
from deeprvat2_sumstats.wes_data_loader import (
    available_annotation_columns,
    make_single_batch_dataloaders,
    prepare_data_wes,
    slice_batch_annotations,
    strip_batch_for_cache,
)

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s",
    stream=sys.stdout,
    level=logging.INFO,
    force=True,
)
logger = logging.getLogger(__name__)
torch.set_float32_matmul_precision("medium")


# --------------------------------------------------------------------------
# sweep config plumbing
# --------------------------------------------------------------------------
def unflatten_dict(flat_dict, sep="."):
    nested_dict = {}
    for key, value in flat_dict.items():
        parts = key.split(sep)
        d = nested_dict
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        d[parts[-1]] = value
    return nested_dict


def deep_update_dict(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update_dict(base[key], value)
        else:
            base[key] = value
    return base


def load_yaml_file(path):
    if not path:
        return None
    with open(path, "rb") as f:
        return yaml.safe_load(f)


class BestScoreToSummary(Callback):
    """Mirror the best validation score into the wandb summary, every epoch.

    wandb's own summary holds the *last* logged value of each metric, and the
    post-fit summary write only happens if training returns normally -- so a run that
    is still going, or that was killed by a time limit or OOM, would be judged on
    whatever epoch it happened to stop at. The checkpointed score is the one that
    matters, so it is written as training proceeds.
    """

    def __init__(self, checkpoint_callback, objective_key, run):
        super().__init__()
        self.checkpoint_callback = checkpoint_callback
        self.objective_key = objective_key
        self.run = run
        self._last_written = None

    def on_validation_end(self, trainer, pl_module):
        if self.run is None or trainer.sanity_checking:
            return
        score = self.checkpoint_callback.best_model_score
        if score is None:
            return
        value = float(score.cpu().item())
        if value == self._last_written:
            return
        self.run.summary[f"best_{self.objective_key}"] = value
        self.run.summary["best_epoch"] = trainer.current_epoch
        self._last_written = value


class DelayedEarlyStopping(EarlyStopping):
    """EarlyStopping that only looks at the epochs from ``start_epoch`` on: the patience
    counts from there, and against the best value since then (an earlier peak is
    forgotten, as `DelayedModelCheckpoint` never saved it)."""

    def __init__(self, start_epoch=0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_epoch = start_epoch
        self._started = False

    def _run_early_stopping_check(self, trainer):
        if trainer.current_epoch < self.start_epoch:
            return
        if not self._started:  # not `== start_epoch`: validation may skip that epoch
            self._started = True
            self.wait_count = 0
            self.best_score = torch.tensor(torch.inf if self.monitor_op == torch.lt else -torch.inf)
        super()._run_early_stopping_check(trainer)


class DelayedModelCheckpoint(ModelCheckpoint):
    """ModelCheckpoint that saves nothing before ``start_epoch``: the best checkpoint is
    the best epoch from ``start_epoch`` on (an early peak of a nearly flat objective, when
    most of the model is still in flux, cannot win)."""

    def __init__(self, start_epoch=0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.start_epoch = start_epoch

    # Lightning saves in one of the two hooks (on_train_epoch_end when validation runs
    # every epoch), so both are delayed
    def on_validation_end(self, trainer, pl_module):
        if trainer.current_epoch < self.start_epoch:
            return
        super().on_validation_end(trainer, pl_module)

    def on_train_epoch_end(self, trainer, pl_module):
        if trainer.current_epoch < self.start_epoch:
            return
        super().on_train_epoch_end(trainer, pl_module)


class WeightEMA(Callback):
    """Exponential moving average of the trainable parameters, updated after every
    training step: ema = decay · ema + (1 − decay) · θ. Validation, early stopping and the
    checkpoint use the averaged weights (swapped in at validation start); the raw weights
    come back when training resumes (not at validation end: Lightning runs the
    checkpoint callback after every other callback's `on_validation_end`). The model is
    left with the averaged weights when the fit ends.

    The average is over the raw parameters. For a weight a model uses as |W| this is not
    the average of the weights it computed with: a raw weight that keeps changing sign
    averages towards 0, a mild shrinkage (it calibrated better at AC > 1 than the
    alternative, perlof_search round 16). `abs_positive` (`training.ema_abs_positive`)
    averages |W| instead for the model's `positive_parameters()`."""

    def __init__(self, decay: float, abs_positive: bool = False):
        super().__init__()
        self.abs_positive = abs_positive
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema_decay must be in (0, 1), not {decay!r}")
        self.decay = decay
        self.ema = None
        self._raw = None

    def _params(self, pl_module):
        return [p for p in pl_module.parameters() if p.requires_grad]

    def _values(self, pl_module):
        """The parameters as averaged: |W| for the model's `positive_parameters`."""
        positive = {id(p) for p in getattr(pl_module, "positive_parameters", list)()} if self.abs_positive else set()
        return [p.detach().abs() if id(p) in positive else p.detach() for p in self._params(pl_module)]

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        values = self._values(pl_module)
        if self.ema is None:
            self.ema = [v.clone() for v in values]
            return
        with torch.no_grad():
            for e, v in zip(self.ema, values):
                e.lerp_(v, 1.0 - self.decay)

    def _swap_in(self, pl_module):
        if self.ema is None or self._raw is not None:
            return
        params = self._params(pl_module)
        self._raw = [p.detach().clone() for p in params]
        with torch.no_grad():
            for p, e in zip(params, self.ema):
                p.copy_(e)

    def _restore(self, pl_module):
        if self._raw is None:
            return
        with torch.no_grad():
            for p, r in zip(self._params(pl_module), self._raw):
                p.copy_(r)
        self._raw = None

    def on_validation_start(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self._swap_in(pl_module)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self._restore(pl_module)

    def on_train_end(self, trainer, pl_module):
        self._swap_in(pl_module)
        self._raw = None


def is_cuda_oom(err: BaseException) -> bool:
    if isinstance(err, torch.cuda.OutOfMemoryError):
        return True
    message = str(err)
    return "CUDA out of memory" in message or "CUBLAS_STATUS_ALLOC_FAILED" in message


# --------------------------------------------------------------------------
# feature and architecture selection
# --------------------------------------------------------------------------
# Features whose NA flag is not named `<feature>_is_na`: both LOFTEE2 calls are
# missing on the same variants and share one flag.
SHARED_NA_FLAGS = {
    "loftee2_relaxed": "loftee2_is_na",
    "loftee2_strict": "loftee2_is_na",
}


def with_na_flags(features, available):
    """Append each feature's NA flag right after it, if the column exists.

    The flag is ``<feature>_is_na`` unless ``SHARED_NA_FLAGS`` says otherwise; a flag
    shared by several features is added once, after the first of them.

    Unconditional by design: every annotation that has an NA flag is always used
    together with it, so the flags can never fall out of sync with the features and
    never become a dimension of the search.
    """
    out = []
    for feature in features:
        if feature not in out:
            out.append(feature)
        na_flag = SHARED_NA_FLAGS.get(feature, f"{feature}_is_na")
        if na_flag in available and na_flag not in features and na_flag not in out:
            out.append(na_flag)
    return out


def prune_groups(groups, available, allow_missing):
    """Drop group features that the annotation parquet does not have.

    The group definitions span two annotation vintages (e.g. ``is_plof`` and the
    ``consequence_stop_*`` terms of the older WES set), so which columns exist is a
    property of the data, not of the sweep. With ``allow_missing_features: false``
    a missing column is an error; otherwise it is dropped loudly and recorded.
    """
    pruned = {}
    dropped = {}
    for name, features in groups.items():
        pruned[name] = [f for f in features if f in available]
        missing = [f for f in features if f not in available]
        if missing:
            dropped[name] = missing
    if dropped:
        message = f"Features missing from the annotation parquet: {dropped}"
        if not allow_missing:
            raise ValueError(
                message + " -- fix the group definitions or set allow_missing_features"
            )
        logger.warning(message)
    empty = [name for name, features in pruned.items() if not features]
    if empty:
        logger.warning("Feature groups are empty after pruning: %s", empty)
    return pruned, dropped


def build_superset(config, groups):
    """Annotation superset to cache: every feature of every group, plus NA flags.

    Intersected with the annotation parquet's schema, so problems with the feature
    definitions surface here instead of hours into the sweep, and NA flags that do
    not exist are simply skipped.
    """
    available = set(available_annotation_columns(config))

    if config.get("rare_variant_annotations_all"):
        # An explicit list is taken literally -- it names the columns the model is
        # trained on, NA flags included or not. Adding twins here would silently
        # widen the model past what the config (and anything reading it later, such
        # as the burden computation) believes it has.
        candidates = list(config["rare_variant_annotations_all"])
        missing = [f for f in candidates if f not in available]
        if missing:
            raise ValueError(
                f"rare_variant_annotations_all lists missing columns: {missing}"
            )
        return candidates, groups, {}

    if not groups:
        raise ValueError(
            "Neither rare_variant_annotations_all nor feature_groups_file is set"
        )
    groups, dropped = prune_groups(
        groups, available, config.get("allow_missing_features", False)
    )
    candidates = []
    for features in groups.values():
        for feature in features:
            if feature not in candidates:
                candidates.append(feature)
    return with_na_flags(candidates, available), groups, dropped


def resolve_feature_selection(config, anno_cols_all, groups, sets):
    """Feature list for one trial, from ``feature_group_set`` / ``feature_groups``.

    Feature groups list bare features, so their `_is_na` twins are appended (always,
    never a sweep parameter). An explicit `rare_variant_annotations` list is used
    verbatim: it is the record of what a trained model expects, so widening it here
    would leave the checkpoint and its own config disagreeing.
    """
    if config.get("feature_group_set"):
        set_name = config["feature_group_set"]
        if not sets or set_name not in sets:
            raise KeyError(f"Unknown feature_group_set: {set_name}")
        group_names = sets[set_name]
    elif config.get("feature_groups"):
        group_names = config["feature_groups"]
    else:
        group_names = None

    from_groups = group_names is not None
    if not from_groups:
        selected = list(config.get("rare_variant_annotations", anno_cols_all))
    else:
        if not groups:
            raise ValueError("feature_groups requested but no groups loaded")
        selected = []
        for group_name in group_names:
            if group_name not in groups:
                raise KeyError(f"Unknown feature group: {group_name}")
            for feature in groups[group_name]:
                if feature not in selected:
                    selected.append(feature)

    if config.get("extra_features"):
        for feature in config["extra_features"]:
            if feature not in selected:
                selected.append(feature)
    if config.get("exclude_features"):
        exclude = set(config["exclude_features"])
        selected = [f for f in selected if f not in exclude]

    if from_groups:
        selected = with_na_flags(selected, set(anno_cols_all))

    # the superset is what got cached; anything outside it cannot be sliced out
    unknown = [f for f in selected if f not in set(anno_cols_all)]
    if unknown:
        raise ValueError(f"Selected features are not in the cached superset: {unknown}")
    return selected


def apply_arch_preset(config, preset_name, arch_presets):
    """Merge the named architecture preset into ``model``.

    Applied *before* the sweep's own overrides, so a sweep over dotted keys such as
    ``model.config.phi_layers`` refines the preset instead of being clobbered by it.
    """
    if not preset_name:
        return config
    if not arch_presets or preset_name not in arch_presets:
        raise KeyError(f"Unknown arch_preset: {preset_name}")
    deep_update_dict(config["model"], copy.deepcopy(arch_presets[preset_name]))
    config["arch_preset"] = preset_name
    return config


ARCH_ABBREV = {
    "phi_hidden_dim": "dim",
    "phi_layers": "l",
    "lr": "lr",
    "weight_decay": "wd",
    "dropout": "do",
    "use_batchnorm": "bn",
    "use_skip_connection": "skip",
    "activation": "act",
    "pool": "pool",
}


def flatten_dict(nested, prefix="", sep="."):
    flat = {}
    for key, value in nested.items():
        path = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten_dict(value, f"{path}{sep}", sep))
        else:
            flat[path] = value
    return flat


def model_type_of(config) -> str:
    """The model a config trains: `model.type` (a name in `deeprvat2_sumstats.models`'
    `MODEL_REGISTRY`), else `model.config.model_class`."""
    return config["model"].get("type") or config["model"]["config"]["model_class"]


def arch_run_label(config, overrides):
    """Label describing the architecture a trial actually trains.

    The preset name alone is not enough in stage B, where the sweep refines a preset
    through dotted keys: every trial would be called `<set>-current_9x5-repN`, they
    would share a checkpoint directory, and the eval would pool them into one row.
    So whatever the sweep overrode under `model` is appended to the label.
    """
    model_cfg = config["model"]["config"]
    preset = config.get("arch_preset")
    overridden = flatten_dict(overrides.get("model", {}))
    if preset:
        label = preset
    elif "phi_hidden_dim" in model_cfg:
        label = f"dim{model_cfg['phi_hidden_dim']}_l{model_cfg['phi_layers']}"
    else:  # not a DeepSet
        label = model_type_of(config)

    tokens = []
    for key in sorted(overridden):
        leaf = key.split(".")[-1]
        if not preset and leaf in ("phi_hidden_dim", "phi_layers"):
            continue  # already spelled out in the label
        value = overridden[key]
        if isinstance(value, float):
            value = f"{value:g}"
        tokens.append(f"{ARCH_ABBREV.get(leaf, leaf)}{value}")
    return "-".join([label] + tokens)


def repeat_seed(config, default=None):
    """Turn a sweep's ``repeat: repN`` into a reproducible seed."""
    repeat = config.get("repeat")
    if repeat is None:
        return default
    match = re.search(r"(\d+)$", str(repeat))
    index = int(match.group(1)) if match else 0
    return int(config.get("base_seed", 1000)) + index


# --------------------------------------------------------------------------
# training -- mirrors train_wes.ipynb cells 41-49
# --------------------------------------------------------------------------
def subset_standardize_dict(standardize_dict, selected_annos):
    """Restrict the fitted factors to a trial's features, reindexed to its columns.

    Saved into the checkpoint's hparams so burdens can later be computed with exactly
    the scaling the model was trained on.
    """
    if not standardize_dict:
        return None
    subset = {}
    for i, feature in enumerate(selected_annos):
        stats = standardize_dict.get(feature)
        if stats is not None:
            subset[feature] = {**stats, "col": i}
    return subset


def train_once(
    config,
    batch_dict_all,
    betas,
    anno_cols_all,
    log_dir,
    feature_groups,
    feature_group_sets,
    arch_presets,
    standardize_dict=None,
    checkpoint_dir=None,
    sweep_mode=False,
    this_run=None,
):
    this_config = copy.deepcopy(config)
    overrides = unflatten_dict(dict(this_run.config)) if this_run is not None else {}
    # preset first, then the sweep's overrides on top of it
    this_config = apply_arch_preset(
        this_config,
        overrides.get("arch_preset", this_config.get("arch_preset")),
        arch_presets,
    )
    deep_update_dict(this_config, overrides)

    if this_config.get("debug", False):
        this_config["training"]["pl_trainer"]["max_epochs"] = 4
        this_config["training"]["pl_trainer"]["min_epochs"] = 1

    seed = repeat_seed(this_config)
    if seed is not None:
        logger.info("Seeding everything with %d", seed)
        lt.seed_everything(seed, workers=True)

    selected_annos = resolve_feature_selection(
        this_config, anno_cols_all, feature_groups, feature_group_sets
    )
    if not selected_annos:
        raise ValueError("Selected feature list is empty")
    logger.info("Using %d annotations: %s", len(selected_annos), selected_annos)

    anno_index = {a: i for i, a in enumerate(anno_cols_all)}
    col_indices = [anno_index[a] for a in selected_annos]
    batch_dict = {
        split: slice_batch_annotations(batch, col_indices)
        for split, batch in batch_dict_all.items()
    }

    model_cfg = this_config["model"]["config"]
    # DeepSet's; None for the other models
    phi_dim = model_cfg.get("phi_hidden_dim")
    phi_layers = model_cfg.get("phi_layers")
    # Naming: an explicit `run_name` always wins. Otherwise a single training run is
    # named after its model directory -- configs get copied from one model dir to the
    # next, and a name baked into the config would then mislabel every copy. Sweep
    # trials compose the name from the grid point, since they all share one config.
    if this_config.get("run_name"):
        run_name = this_config["run_name"]
    elif not sweep_mode:
        run_name = Path.cwd().name
    else:
        run_name = "-".join(
            str(part)
            for part in [
                this_config.get("feature_group_set", "custom"),
                arch_run_label(this_config, overrides),
                this_config.get("repeat", "rep0"),
            ]
        )
    logger.info("Run: %s", run_name)

    objective_key = "val_" + model_cfg["metrics"]["objective"]
    mode = model_cfg["metrics"].get("objective_mode", "min")

    # --- model (cell 48) ---
    model_kwargs = copy.deepcopy(this_config["model"].get("kwargs", {}))
    model_kwargs.setdefault("phi_only", True)
    trial_standardize_dict = subset_standardize_dict(standardize_dict, selected_annos)
    model = deeprvat_models.build_model(
        model_type_of(this_config),
        model_cfg,
        annotations=selected_annos,
        n_genes=len(batch_dict["train"]["genes"]),
        betas=betas,
        train_batch=batch_dict["train"],
        annotation_standardize_dict=trial_standardize_dict,
        **model_kwargs,
    )
    # the calibration metrics (val_calib_crit, val_calib_ece_<group>), if the batches
    # come with a "calib" one (`make_calibration_batch`)
    if "calib" in batch_dict:
        model.calib_batch = batch_dict["calib"]
    elif model_cfg["metrics"]["objective"].startswith("calib_"):
        raise ValueError(
            f"objective {model_cfg['metrics']['objective']!r} needs a calibration batch "
            "(training.calibration_file)"
        )
    if this_config.get("compile_model", False):
        model = torch.compile(model)

    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
    elif sweep_mode:
        # trials share a log dir, so each needs its own directory
        checkpoint_dir = Path(log_dir) / run_name
    else:
        # a single training run: the checkpoint belongs in the model's own directory,
        # not nested under logs/<run_name>/
        checkpoint_dir = Path.cwd()
    os.makedirs(checkpoint_dir, exist_ok=True)
    logger.info("Checkpointing to %s/best_model.ckpt", checkpoint_dir)
    # training.checkpoint.start_epoch: no checkpoint before that epoch (default 0: any epoch)
    ckpt_cfg = this_config["training"].get("checkpoint") or {}
    ckpt_start = ckpt_cfg.get("start_epoch", 0)
    min_epochs = this_config["training"].get("pl_trainer", {}).get("min_epochs") or 0
    if ckpt_start > min_epochs:
        raise ValueError(
            f"training.checkpoint.start_epoch ({ckpt_start}) must be <= pl_trainer.min_epochs "
            f"({min_epochs}): a run stopped before it would have no checkpoint"
        )
    checkpoint_class = ModelCheckpoint if ckpt_start == 0 else DelayedModelCheckpoint
    checkpoint_callback = checkpoint_class(
        **({} if ckpt_start == 0 else {"start_epoch": ckpt_start}),
        monitor=objective_key,
        dirpath=str(checkpoint_dir),
        filename="best_model",
        mode=mode,
        # overwrite best_model.ckpt instead of writing best_model-v1.ckpt next to it
        enable_version_counter=False,
    )
    callbacks = [checkpoint_callback]
    # training.checkpoint.snapshot_every: also keep the weights of every n-th epoch from
    # snapshot_start (default: start_epoch) on, in snapshots/epoch<NNNN>.ckpt, for
    # checkpoint selection after training (default: none)
    snapshot_every = ckpt_cfg.get("snapshot_every") or 0
    if snapshot_every > 0:
        callbacks.append(
            DelayedModelCheckpoint(
                start_epoch=ckpt_cfg.get("snapshot_start", ckpt_start),
                dirpath=str(checkpoint_dir / "snapshots"),
                filename="epoch{epoch:04d}",
                auto_insert_metric_name=False,
                every_n_epochs=snapshot_every,
                save_top_k=-1,
                save_weights_only=True,
                enable_version_counter=False,
            )
        )
    # training.ema_decay: validate and checkpoint an EMA of the weights (default: off)
    ema_decay = this_config["training"].get("ema_decay")
    if ema_decay is not None:
        callbacks.append(WeightEMA(float(ema_decay), this_config["training"].get("ema_abs_positive", False)))
    if this_run is not None:
        callbacks.append(
            BestScoreToSummary(checkpoint_callback, objective_key, this_run)
        )
    if "early_stopping" in this_config["training"]:
        es_config = this_config["training"]["early_stopping"].copy()
        start_epoch = es_config.pop("start_epoch", 0)
        early_stopping_class = EarlyStopping if start_epoch == 0 else DelayedEarlyStopping
        extra = {} if start_epoch == 0 else {"start_epoch": start_epoch}
        callbacks.append(
            early_stopping_class(monitor=objective_key, **extra, **es_config)
        )

    if this_run is not None:
        this_run.name = run_name
        this_run.config.update(
            {
                "annotations": selected_annos,
                "n_annotations": len(selected_annos),
                "model": model_cfg,
                "dataloader_config": this_config["training"].get("dataloader_config"),
                "seed": seed,
                "n_train_genes": len(batch_dict["train"]["genes"]),
                "n_val_genes": len(batch_dict["val"]["genes"]),
                # rows of the batch: variants for the sumstats data, samples for WES
                "n_train_variants": batch_dict["train"].get("n_variants"),
                "n_val_variants": batch_dict["val"].get("n_variants"),
                "dropped_features": this_config.get("dropped_features", {}),
                "standardize_annotations": bool(trial_standardize_dict),
                "n_standardized": len(trial_standardize_dict or {}),
            },
            allow_val_change=True,
        )
        logger_obj = WandbLogger()
        # training.wandb_watch: false logs the scalars only (no gradient histograms)
        if this_config["training"].get("wandb_watch", True):
            logger_obj.watch(model)
    else:
        logger_obj = False

    trainer_defaults = {"num_sanity_val_steps": 1, "precision": "bf16-mixed"}
    trainer_kwargs = this_config["training"].get("pl_trainer", {}).copy()
    for key, value in trainer_defaults.items():
        trainer_kwargs.setdefault(key, value)
    trainer = lt.Trainer(callbacks=callbacks, logger=logger_obj, **trainer_kwargs)

    train_dl, val_dl = make_single_batch_dataloaders(batch_dict)
    genes_per_batch = this_config["training"].get("gene_batch_size") or 0
    if genes_per_batch > 0:
        # mini-batches of genes; validation stays one full batch
        # on the GPU the training batch is moved there once and sliced in place
        on_gpu = torch.cuda.is_available() and trainer_kwargs.get("accelerator") != "cpu"
        train_dl = make_gene_batch_dataloader(
            batch_dict["train"], genes_per_batch, "cuda" if on_gpu else None
        )
        logger.info(
            "Gene batches of %d: %d steps per epoch", genes_per_batch, len(train_dl)
        )
    try:
        trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)
    except Exception as exc:
        if is_cuda_oom(exc):
            logger.warning("CUDA OOM: skipping run %s", run_name)
            if this_run is not None:
                this_run.summary["oom"] = True
                this_run.summary["oom_message"] = str(exc)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            gc.collect()
            return
        raise

    best_score = checkpoint_callback.best_model_score
    logger.info(
        "Finished %s: best %s = %s after %d epochs",
        run_name,
        objective_key,
        best_score,
        trainer.current_epoch,
    )
    if this_run is not None and best_score is not None:
        this_run.summary[f"best_{objective_key}"] = float(best_score.cpu().item())
        this_run.summary["n_epochs"] = trainer.current_epoch
        this_run.summary["feature_group_set"] = this_config.get("feature_group_set")
        this_run.summary["arch_preset"] = this_config.get("arch_preset")
        this_run.summary["n_annotations"] = len(selected_annos)
        this_run.summary["phi_hidden_dim"] = phi_dim
        this_run.summary["phi_layers"] = phi_layers
        optimizer_cfg = model_cfg.get("optimizer") or {}
        this_run.summary["lr"] = optimizer_cfg.get("config", optimizer_cfg).get("lr")
        this_run.summary["dropout"] = model_cfg.get("dropout")
        this_run.summary["arch_label"] = arch_run_label(this_config, overrides)
        this_run.summary["checkpoint_dir"] = str(checkpoint_dir)


def run_trainer_sweep_local(config, log_dir, **kwargs):
    with wandb.init(
        project=config["training"]["config"]["wandb_project"],
        entity=config["training"]["config"]["wandb_entity"],
        dir=str(log_dir),
        settings=wandb.Settings(_service_wait=300),
    ) as parent_run:
        train_once(config=config, log_dir=log_dir, this_run=parent_run, **kwargs)


# --------------------------------------------------------------------------
# config keys that do not change the prepared batches
NOT_DATA_KEYS = ("model", "training", "compile_model", "repeat", "base_seed", "data_cache_file", "run_name")


def data_fingerprint(config, seed_gene_val_frac) -> str:
    """Hash of everything in the config that the prepared batches depend on (the data
    files, the filters, the annotations, the scaling) and of the validation fraction."""
    data = {k: v for k, v in config.items() if k not in NOT_DATA_KEYS}
    text = json.dumps({"config": data, "seed_gene_val_frac": seed_gene_val_frac}, sort_keys=True, default=str)
    return hashlib.sha256(text.encode()).hexdigest()


def load_or_prepare_data(config, anno_cols_all, seed_gene_val_frac, cache_file):
    standardize = config.get("standardize_annotations", False)
    fingerprint = data_fingerprint(config, seed_gene_val_frac)

    if cache_file is not None and Path(cache_file).exists():
        logger.info("Loading prepared batches from %s", cache_file)
        cached = torch.load(cache_file, map_location="cpu", weights_only=False)
        if cached["anno_cols"] != anno_cols_all:
            raise ValueError(
                "Cached annotation superset differs from the configured one; "
                f"delete {cache_file} and re-run the preparation step"
            )
        # the cache holds the *scaled* annotations, so this flag is not cosmetic
        if cached.get("standardized", False) != standardize:
            raise ValueError(
                f"Cache at {cache_file} was built with standardize_annotations="
                f"{cached.get('standardized', False)}, config says {standardize}; "
                "delete it and re-run the preparation step"
            )
        if "fingerprint" not in cached:
            logger.warning(
                "Cache at %s was written without a fingerprint: it can not be checked against "
                "the config's data settings and --seed-gene-val-frac", cache_file,
            )
        elif cached["fingerprint"] != fingerprint:
            raise ValueError(
                f"Cache at {cache_file} was built with other data settings (the config outside "
                f"{list(NOT_DATA_KEYS)}, or --seed-gene-val-frac); delete it and re-run the preparation step"
            )
        return cached["batch_dict"], cached["betas"], cached.get("standardize_dict")

    logger.info("Preparing batches over %d annotations", len(anno_cols_all))
    batch_dict, betas, standardize_dict = prepare_data_wes(
        config, anno_cols_all, seed_gene_val_frac=seed_gene_val_frac
    )
    if cache_file is not None:
        tmp_file = Path(f"{cache_file}.tmp{os.getpid()}")
        tmp_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "batch_dict": strip_batch_for_cache(batch_dict),
                "betas": betas,
                "anno_cols": anno_cols_all,
                "standardized": standardize,
                "standardize_dict": standardize_dict,
                "fingerprint": fingerprint,
            },
            tmp_file,
        )
        tmp_file.replace(cache_file)  # atomic, so parallel agents cannot read a partial file
        logger.info("Wrote prepared batches to %s", cache_file)
    return batch_dict, betas, standardize_dict


def save_standardize_dict(standardize_dict, log_dir):
    """Burdens have to be computed with the same scaling, so keep it next to the logs."""
    if not standardize_dict:
        return None
    path = Path(log_dir) / "anno_standardizing_factors.pkl"
    with open(path, "wb") as f:
        pickle.dump(standardize_dict, f)
    logger.info("Wrote standardization factors to %s", path)
    return str(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="model_config_sweep.yaml")
    parser.add_argument("--sweep-id", default=None, help="entity/project/sweep_id")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--seed-gene-val-frac", type=float, default=0.3)
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument(
        "--run-name",
        default=None,
        help="wandb run name; default is the working directory's name for a single "
        "run, and the grid point for sweep trials",
    )
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="where best_model.ckpt goes; default is the working directory for a "
        "single run, and <log-dir>/<run_name> for sweep trials",
    )
    parser.add_argument(
        "--data-cache",
        default=None,
        help="torch file with the prepared batches; written if missing",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="only build (and cache) the batches, then exit",
    )
    args = parser.parse_args()

    with open(args.config, "rb") as f:
        config = yaml.safe_load(f)
    if args.run_name:
        config["run_name"] = args.run_name

    log_dir = Path(args.log_dir)
    os.makedirs(log_dir, exist_ok=True)

    feature_groups = None
    feature_group_sets = None
    arch_presets = None
    if config.get("feature_groups_file"):
        data = load_yaml_file(config["feature_groups_file"])
        feature_groups = data.get("groups", data)
    if config.get("feature_group_sets_file"):
        data = load_yaml_file(config["feature_group_sets_file"])
        feature_group_sets = data.get("sets", data)
    if config.get("arch_presets_file"):
        data = load_yaml_file(config["arch_presets_file"])
        arch_presets = data.get("presets", data)

    anno_cols_all, feature_groups, dropped_features = build_superset(
        config, feature_groups
    )
    config["dropped_features"] = dropped_features
    logger.info(
        "Annotation superset (%d columns): %s", len(anno_cols_all), anno_cols_all
    )

    cache_file = args.data_cache or config.get("data_cache_file")
    batch_dict, betas, standardize_dict = load_or_prepare_data(
        config, anno_cols_all, args.seed_gene_val_frac, cache_file
    )
    save_standardize_dict(standardize_dict, log_dir)
    if args.prepare_only:
        logger.info("--prepare-only given, done")
        return

    trial_kwargs = dict(
        batch_dict_all=batch_dict,
        betas=betas,
        anno_cols_all=anno_cols_all,
        standardize_dict=standardize_dict,
        feature_groups=feature_groups,
        feature_group_sets=feature_group_sets,
        arch_presets=arch_presets,
        checkpoint_dir=args.checkpoint_dir or config.get("checkpoint_dir"),
        sweep_mode=args.sweep_id is not None,
    )

    if args.sweep_id is None:
        logger.info("No --sweep-id given: running a single trial from the config")
        run_trainer_sweep_local(config, log_dir, **trial_kwargs)
        return

    wandb.agent(
        args.sweep_id,
        lambda: run_trainer_sweep_local(config, log_dir, **trial_kwargs),
        count=args.count,
    )


if __name__ == "__main__":
    main()
