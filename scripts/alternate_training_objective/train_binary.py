#!/usr/bin/env python3
"""Train PERLoF's model on a binary variant objective, or score variants with a trained one.

    # one model: dataset (resample) 0, initialisation seed 0
    python train_binary.py train --config avi/avi_coding.yaml --dataset 0 --seed 0 --exp-dir EXP_DIR
    # score an annotation table with it (perlof.scoring, with PerlofBinaryModel registered)
    python train_binary.py score --model-dir EXP_DIR/d0_s0 --annotation-file ANNOTATIONS.parquet \\
        --model-name avi_coding --output SCORES.parquet

The features (the annotation columns of base_config's `training_table`) and `model` are those of
`base_config` (default configs/genebass_sumstats.yaml, the current PERLoF model); the arm config overrides only what the objective changes (`model`: the
score signs, no genes, the warm-up and the lr schedule) and sets the data and the training. See
binary_objective.py for the model and scripts/alternate_training_objective/README.md for the arms.

Training (`train`):
- the training rows are those with `data.train_column` (with {dataset} filled in) true, the
  validation rows those with `data.val_column` true; `data.label_column` is the 0/1 label;
- annotations scaled as PERLoF's training does (`smart_standardize`, fitted on the training rows,
  the fill values of missing scores left out of the fit), the factors stored in the checkpoint;
- random variant mini-batches of `training.batch_size`, a new order every epoch;
- validation on the whole val set every epoch; the checkpoint is the epoch with the best
  `training.monitor` (val_auprc), and training stops after `training.patience` epochs without
  an improvement of at least `training.min_delta`, or at `pl_trainer.max_epochs`;
- writes EXP_DIR/d{dataset}_s{seed}/: best_model.ckpt, logs/ (CSV metrics), summary.yaml.
"""

import argparse
import copy
import logging
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytorch_lightning as lt
import torch
import yaml
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binary_objective import PerlofBinaryModel  # noqa: E402  (registers "perlof_binary")

from perlof.paths import load_yaml  # noqa: E402
from perlof.sumstats_data import NA_SUFFIX, _nan_where_flagged, annotation_columns, smart_standardize  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
logging.basicConfig(format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s", stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger("train_binary")
torch.set_float32_matmul_precision("medium")

TRAINER_DEFAULTS = {"num_sanity_val_steps": 0, "enable_progress_bar": False, "log_every_n_steps": 50}
VAL_BATCH_SIZE = 65536


def load_config(path) -> dict:
    """The arm config with `base_config`'s features (the annotation columns of its training table)
    and `model` under it: {"annotations", "model", "data", "training", "base_seed"}.
    `extra_annotations` (optional) are appended to base_config's features (CADD arm A: the non-coding
    consequence columns); `drop_annotations` (optional) are removed from them (the CADD control
    without the genomic language models; the arm config must then drop the scores from
    `model.score_columns` and `model.score_signs` too)."""
    cfg = load_yaml(path)
    base_path = Path(cfg.get("base_config", "configs/genebass_sumstats.yaml"))
    if not base_path.is_absolute():
        base_path = REPO / base_path
    base = load_yaml(base_path)
    model = copy.deepcopy(base["model"])
    model.update(cfg.get("model", {}))
    # as scripts/sumstats_ensemble.sh: relative to the experiment dir, default its training_table.parquet
    annotations = annotation_columns(base_path.parent / base.get("training_table", "training_table.parquet"))
    extra = list(cfg.get("extra_annotations") or [])
    if set(extra) & set(annotations):
        raise ValueError(f"extra_annotations already in base_config: {sorted(set(extra) & set(annotations))}")
    drop = list(cfg.get("drop_annotations") or [])
    if set(drop) - set(annotations):
        raise ValueError(f"drop_annotations not in base_config: {sorted(set(drop) - set(annotations))}")
    annotations = [a for a in annotations if a not in drop]
    return {
        "annotations": annotations + extra,
        "model": model,
        "base_config": str(base_path),
        "data": cfg["data"],
        "training": cfg["training"],
        "base_seed": cfg.get("base_seed", 1000),
    }


class VariantBatches:
    """Mini-batches {"annotations": [B, A], "label": [B]} of in-memory tensors; with `shuffle` a
    new random order every pass (from `generator`)."""

    def __init__(self, x: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool, generator=None):
        self.x, self.y, self.batch_size, self.shuffle, self.generator = x, y, batch_size, shuffle, generator

    def __len__(self):
        return math.ceil(len(self.y) / self.batch_size)

    def __iter__(self):
        n = len(self.y)
        order = torch.randperm(n, generator=self.generator) if self.shuffle else torch.arange(n)
        for start in range(0, n, self.batch_size):
            rows = order[start : start + self.batch_size]
            yield {"annotations": self.x[rows], "label": self.y[rows]}


def load_split(table, annotations, label_column, select_column):
    d = pl.scan_parquet(table).filter(pl.col(select_column)).select([*annotations, label_column]).collect()
    if d.height == 0:
        raise ValueError(f"no rows with {select_column} in {table}")
    x = d.select(annotations).to_numpy().astype(np.float64)
    y = d[label_column].to_numpy().astype(np.float32)
    return x, y


def standardize(x_train, x_val, annotations):
    _, factors = smart_standardize(_nan_where_flagged(x_train, annotations, NA_SUFFIX), annotations)
    x_train, _ = smart_standardize(x_train, annotations, factors)
    x_val, _ = smart_standardize(x_val, annotations, factors)
    return x_train, x_val, factors


def cmd_train(args):
    cfg = load_config(args.config)
    data, training = cfg["data"], cfg["training"]
    train_column = data["train_column"].format(dataset=args.dataset)
    run_dir = Path(args.exp_dir) / f"d{args.dataset}_s{args.seed}"
    if (run_dir / "best_model.ckpt").exists() and not args.overwrite:
        logger.info(f"{run_dir}/best_model.ckpt exists; skipped (--overwrite to retrain)")
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg["base_seed"] + 100 * args.dataset + args.seed
    lt.seed_everything(seed, workers=True)

    annotations = cfg["annotations"]
    x_train, y_train = load_split(data["table"], annotations, data["label_column"], train_column)
    x_val, y_val = load_split(data["table"], annotations, data["label_column"], data["val_column"])
    x_train, x_val, factors = standardize(x_train, x_val, annotations)
    x_train, x_val = torch.tensor(x_train, dtype=torch.float32), torch.tensor(x_val, dtype=torch.float32)
    y_train, y_val = torch.from_numpy(y_train), torch.from_numpy(y_val)
    logger.info(
        f"train ({train_column}): {len(y_train):,} variants, {y_train.mean():.3f} label 1; "
        f"val ({data['val_column']}): {len(y_val):,}, {y_val.mean():.3f} label 1"
    )

    model = PerlofBinaryModel(
        annotations=annotations,
        sign_batch={"annotations": x_train},
        annotation_standardize_dict=factors,
        **cfg["model"],
    )
    generator = torch.Generator().manual_seed(seed)
    train_loader = VariantBatches(x_train, y_train, training["batch_size"], shuffle=True, generator=generator)
    val_loader = VariantBatches(x_val, y_val, VAL_BATCH_SIZE, shuffle=False)

    monitor, mode = training.get("monitor", "val_auprc"), training.get("mode", "max")
    checkpoint = ModelCheckpoint(
        dirpath=run_dir, filename="best_model", monitor=monitor, mode=mode, save_top_k=1,
        auto_insert_metric_name=False, enable_version_counter=False,
    )
    stopping = EarlyStopping(
        monitor=monitor, mode=mode, patience=training["patience"], min_delta=training.get("min_delta", 0.0),
        verbose=True,
    )
    trainer = lt.Trainer(
        **{**TRAINER_DEFAULTS, **training.get("pl_trainer", {})},
        callbacks=[checkpoint, stopping, LearningRateMonitor(logging_interval="step")],
        logger=CSVLogger(run_dir, name="logs", version=""),
        default_root_dir=run_dir,
    )
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    best = checkpoint.best_model_score
    summary = {
        "config": str(Path(args.config).resolve()),
        "base_config": cfg["base_config"],
        "dataset": args.dataset,
        "seed": args.seed,
        "global_seed": seed,
        "train_column": train_column,
        "val_column": data["val_column"],
        "n_train": len(y_train),
        "n_val": len(y_val),
        "monitor": monitor,
        "best_score": None if best is None else float(best),
        "best_epoch": None if best is None else int(torch.load(checkpoint.best_model_path, map_location="cpu", weights_only=False)["epoch"]),
        "epochs_run": int(trainer.current_epoch),
        "stopped_early": bool(stopping.stopped_epoch),
    }
    with open(run_dir / "summary.yaml", "w") as fh:
        yaml.safe_dump(summary, fh, sort_keys=False)
    logger.info(f"best {monitor} {summary['best_score']} at epoch {summary['best_epoch']}; wrote {run_dir}")


def cmd_score(args):
    from perlof.scoring import cmd_vep

    cmd_vep(args)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train one model")
    t.add_argument("--config", required=True, help="arm config, e.g. avi/avi_coding.yaml")
    t.add_argument("--dataset", type=int, required=True, help="resample k: data.train_column with {dataset} = k")
    t.add_argument("--seed", type=int, required=True, help="initialisation seed")
    t.add_argument("--exp-dir", required=True, help="the run goes to EXP_DIR/d{dataset}_s{seed}")
    t.add_argument("--overwrite", action="store_true")
    t.set_defaults(func=cmd_train)
    s = sub.add_parser("score", help="score an annotation table (perlof.scoring)")
    s.add_argument("--annotation-file", required=True)
    s.add_argument("--model-dir", required=True)
    s.add_argument("--model-name", required=True)
    s.add_argument("--output", required=True)
    s.set_defaults(func=cmd_score)
    return p


def main():
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
