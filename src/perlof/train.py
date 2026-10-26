"""Training of one PERLoF model: `train_once` trains it on the batches of
`perlof.sumstats_data.make_batches` (the crossfit runs of `scripts/sumstats_crossfit.py` call it
once per fold), with gene mini-batches, a weight EMA, and a checkpoint and early stopping that
start at a given epoch. The config's `model` is `PerlofModel`'s arguments, `training` the rest:

    training:
      gene_batch_size: 16          units per training step (0: the full batch)
      ema_decay: 0.995             validate and checkpoint an EMA of the weights (null: off)
      checkpoint: {start_epoch: 200}
      early_stopping: {start_epoch: 200, patience: 50, min_delta: 1.0e-07, mode: max, verbose: true}
      pl_trainer: {...}            arguments of pytorch_lightning.Trainer
      wandb: {project: ..., entity: ...}   optional: log to wandb instead of a CSV file

The checkpoint is the best epoch of `val_avg_correlation` from checkpoint.start_epoch on.
"""

import copy
import logging
import sys
from pathlib import Path

import torch
import pytorch_lightning as lt
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger, WandbLogger

from perlof.models import PerlofModel
from perlof.models.perlof import ANCHOR_COLUMNS
from perlof.models.base import OBJECTIVE
from perlof.sumstats_data import make_gene_batch_dataloader, make_single_batch_dataloader

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s",
    stream=sys.stdout,
    level=logging.INFO,
    force=True,
)
logger = logging.getLogger(__name__)
torch.set_float32_matmul_precision("medium")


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
    averages towards 0, a mild shrinkage (it calibrated better at AC > 1 than averaging |W|,
    model search round 16)."""

    def __init__(self, decay: float):
        super().__init__()
        if not 0.0 < decay < 1.0:
            raise ValueError(f"ema_decay must be in (0, 1), not {decay!r}")
        self.decay = decay
        self.ema = None
        self._raw = None

    def _params(self, pl_module):
        return [p for p in pl_module.parameters() if p.requires_grad]

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        values = [p.detach() for p in self._params(pl_module)]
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


def train_once(config, batch_dict, betas, annotations, standardize_dict, model_dir, run_name=None):
    """Train one model on `batch_dict` ({"train", "val"} of `make_batches`) and write its
    `model_dir/best_model.ckpt`; the metrics go to `model_dir/logs/` (or to wandb, with
    `training.wandb`). `betas` are the train units' anchors, `standardize_dict` the annotation
    scaling the batches were made with, stored in the checkpoint. Returns the best
    val_avg_correlation."""
    training = config["training"]
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    run_name = run_name or model_dir.name
    logger.info("Seeding everything with %d", config["seed"])
    lt.seed_everything(config["seed"], workers=True)
    model = PerlofModel(
        annotations=annotations,
        n_genes=len(batch_dict["train"]["genes"]),
        betas=betas,
        sign_batch=batch_dict["train"],
        annotation_standardize_dict=standardize_dict,
        # the anchor variants of the training table
        anchor_columns=list(config.get("data", {}).get("anchor_columns", ANCHOR_COLUMNS)),
        **copy.deepcopy(config["model"]),
    )

    # no checkpoint before training.checkpoint.start_epoch
    ckpt_start = training["checkpoint"]["start_epoch"]
    min_epochs = training["pl_trainer"].get("min_epochs") or 0
    if ckpt_start > min_epochs:
        raise ValueError(
            f"training.checkpoint.start_epoch ({ckpt_start}) must be <= pl_trainer.min_epochs "
            f"({min_epochs}): a run stopped before it would have no checkpoint"
        )
    checkpoint = DelayedModelCheckpoint(
        start_epoch=ckpt_start,
        monitor=OBJECTIVE,
        mode="max",
        dirpath=str(model_dir),
        filename="best_model",
        # overwrite best_model.ckpt instead of writing best_model-v1.ckpt next to it
        enable_version_counter=False,
    )
    callbacks = [checkpoint]
    if training.get("ema_decay") is not None:
        callbacks.append(WeightEMA(float(training["ema_decay"])))
    if training.get("early_stopping"):
        early_stopping = dict(training["early_stopping"])
        callbacks.append(DelayedEarlyStopping(start_epoch=early_stopping.pop("start_epoch", 0), monitor=OBJECTIVE, **early_stopping))

    if training.get("wandb"):
        run_logger = WandbLogger(name=run_name, save_dir=str(model_dir), **training["wandb"])
    else:
        run_logger = CSVLogger(str(model_dir), name="logs", version="")
    trainer_kwargs = {"num_sanity_val_steps": 1, **training["pl_trainer"]}
    trainer = lt.Trainer(callbacks=callbacks, logger=run_logger, **trainer_kwargs)

    train_dl = make_single_batch_dataloader(batch_dict["train"])
    val_dl = make_single_batch_dataloader(batch_dict["val"])
    genes_per_batch = training.get("gene_batch_size") or 0
    if genes_per_batch > 0:
        # mini-batches of units; validation stays one full batch. On the GPU the training
        # batch is moved there once and sliced in place
        on_gpu = torch.cuda.is_available() and trainer_kwargs.get("accelerator") != "cpu"
        train_dl = make_gene_batch_dataloader(batch_dict["train"], genes_per_batch, "cuda" if on_gpu else None)
        logger.info("Gene batches of %d: %d steps per epoch", genes_per_batch, len(train_dl))
    trainer.fit(model, train_dataloaders=train_dl, val_dataloaders=val_dl)

    best = checkpoint.best_model_score
    logger.info("Finished %s: best %s = %s after %d epochs", run_name, OBJECTIVE, best, trainer.current_epoch)
    return None if best is None else float(best)
