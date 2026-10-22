#!/usr/bin/env python3
"""AVI's ensemble of a sweep, and its scores.

    # pick the members: the N best runs by their validation score, at most one per resample
    python select_ensemble.py select --exp-dir EXP_DIR [--n 6]
    # or every finished run (CADD: one training set, its seeds)
    python select_ensemble.py select --exp-dir EXP_DIR --all-runs
    # score an annotation table with them: the mean of the members' logits
    python select_ensemble.py score --exp-dir EXP_DIR --annotation-file ANNOTATIONS.parquet \\
        --model-name avi_coding --output SCORES.parquet

`select` reads EXP_DIR/d*_s*/summary.yaml (written by train_binary.py) and writes
EXP_DIR/ensemble.yaml (or --ensemble-file): the members, their dataset, seed and best validation score (AVI: the six
best of 10 resamples x 50 seeds, each from a different resample, averaged as logits). Only the
objective's own validation set is used, no benchmark.

`score` scores every row (variant, gene) of the annotation table with each member, each with its
own annotation scaling (stored in its checkpoint, fitted on its own resample), and writes id,
region and the mean logit as `--model-name`.
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binary_objective  # noqa: E402,F401  (registers "perlof_binary")

from perlof.models import load_model, score_variants  # noqa: E402
from perlof.sumstats_data import smart_standardize  # noqa: E402

logging.basicConfig(format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s", stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger("select_ensemble")
BATCH_ROWS = 2_000_000


def runs(exp_dir: Path) -> pl.DataFrame:
    rows = []
    for f in sorted(exp_dir.glob("d*_s*/summary.yaml")):
        s = yaml.safe_load(open(f))
        if s.get("best_score") is None or not (f.parent / "best_model.ckpt").exists():
            continue
        rows.append({"run": f.parent.name, "dataset": s["dataset"], "seed": s["seed"],
                     "best_score": s["best_score"], "best_epoch": s["best_epoch"], "monitor": s["monitor"]})
    if not rows:
        raise FileNotFoundError(f"no finished runs (d*_s*/summary.yaml with best_model.ckpt) in {exp_dir}")
    return pl.DataFrame(rows)


def cmd_select(args):
    exp_dir = Path(args.exp_dir)
    d = runs(exp_dir)
    if d["monitor"].n_unique() != 1:
        raise ValueError(f"runs with different monitors: {d['monitor'].unique().to_list()}")
    if args.all_runs:
        # one training set (CADD): every seed, as PERLoF's seed ensembles
        members = d.sort("run")
    else:
        # the best run of each resample, then the n best of those
        best = d.sort("best_score", descending=True).unique("dataset", keep="first").sort("best_score", descending=True)
        if best.height < args.n:
            raise ValueError(f"only {best.height} resamples have a finished run; --n {args.n}")
        members = best.head(args.n)
    out = {
        "monitor": d["monitor"][0],
        "n_runs": d.height,
        "n_datasets": d["dataset"].n_unique(),
        "members": [dict(r) for r in members.iter_rows(named=True)],
    }
    path = Path(args.ensemble_file or exp_dir / "ensemble.yaml")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        yaml.safe_dump(out, fh, sort_keys=False)
    with pl.Config(tbl_rows=-1):
        print(members)
    logger.info(f"{args.n} members of {d.height} runs ({out['n_datasets']} resamples); wrote {path}")


def load_members(exp_dir, ensemble_file=None, device=None) -> list:
    """The ensemble's models (eval mode, on `device`)."""
    exp_dir = Path(exp_dir)
    members = yaml.safe_load(open(ensemble_file or exp_dir / "ensemble.yaml"))["members"]
    models = [
        load_model(exp_dir / m["run"] / "best_model.ckpt").eval().to(device or "cpu")
        for m in members
    ]
    if any(list(m.hparams.annotations) != list(models[0].hparams.annotations) for m in models):
        raise ValueError("the members have different annotation lists")
    return models


def ensemble_scores(models, annotation_file, name="score") -> pl.DataFrame:
    """id, region and the members' mean logit (`name`) for every row of `annotation_file`.

    Missing `consequence_*` inputs are 0, as for PERLoF (analysis/_shared/scoring.py:
    the annotation pipeline only makes the flags of consequences that occur); any other
    missing input is an error."""
    anno_cols = list(models[0].hparams.annotations)
    device = next(models[0].parameters()).device
    table = pl.scan_parquet(annotation_file)
    missing = [c for c in anno_cols if c not in table.collect_schema().names()]
    if [c for c in missing if not c.startswith("consequence_")]:
        raise ValueError(f"annotations missing in {annotation_file}: {missing}")
    if missing:
        logger.info(f"{annotation_file} has none of these consequences, set to 0: {missing}")
        table = table.with_columns(pl.lit(0, dtype=pl.Int8).alias(c) for c in missing)
    keys = table.select("id", "region").collect()
    logger.info(f"scoring {keys.height:,} rows with {len(models)} members on {device}")
    total = np.zeros(keys.height, dtype=np.float64)
    with torch.no_grad():
        for start in range(0, keys.height, BATCH_ROWS):
            raw = table.slice(start, BATCH_ROWS).select(anno_cols).collect().to_numpy()
            for model in models:
                x, _ = smart_standardize(raw, anno_cols, model.hparams.annotation_standardize_dict)
                phi = score_variants(model, torch.tensor(x, dtype=torch.float32, device=device))
                total[start : start + len(raw)] += phi.double().cpu().numpy()
            logger.info(f"{min(start + BATCH_ROWS, keys.height):,} / {keys.height:,}")
    return keys.with_columns(pl.Series(name, (total / len(models)).astype(np.float32)))


def cmd_score(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_members(args.exp_dir, args.ensemble_file, device)
    out = ensemble_scores(models, args.annotation_file, args.model_name)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.output)
    logger.info(f"wrote {args.output}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("select")
    s.add_argument("--exp-dir", required=True)
    s.add_argument("--n", type=int, default=6, help="ensemble size (AVI: 6)")
    s.add_argument("--all-runs", action="store_true", help="every finished run, ignoring --n (CADD: one training set, all seeds)")
    s.add_argument("--ensemble-file", help="default: EXP_DIR/ensemble.yaml")
    s.set_defaults(func=cmd_select)
    c = sub.add_parser("score")
    c.add_argument("--exp-dir", required=True)
    c.add_argument("--annotation-file", required=True)
    c.add_argument("--model-name", required=True)
    c.add_argument("--output", required=True)
    c.add_argument("--ensemble-file", help="default: EXP_DIR/ensemble.yaml")
    c.set_defaults(func=cmd_score)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
