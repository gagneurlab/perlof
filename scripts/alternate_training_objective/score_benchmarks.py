#!/usr/bin/env python3
"""Score the benchmark variant sets with an objective-arm ensemble, in the layout the benchmark
code reads for PERLoF.

    python score_benchmarks.py --exp-dir EXP_DIR --out-dir SCORES_DIR [--sets genebass proteingym clinvar]
    python analysis/_shared/benchmarks.py --out-dir OUT --models perlof=PERLOF_DIR avi_coding=SCORES_DIR \\
        --no-rerun --benchmarks ukbbgym proteingym clinvar --strata coding

Writes SCORES_DIR/benchmark_scores/<set>.parquet (id, region, score, model) for the same rows
`benchmarks.score_all` scores for PERLoF:
- genebass: the (id, region) of the ukbbgym master table, from the Genebass training annotation;
- proteingym: proteingym_snv_annotated.parquet, ids with the `chr` prefix, (id, region) unique;
- clinvar: clinvar_annotated.parquet.
The paths are those of configs/perlof_benchmarks.yaml. SCORES_DIR has no checkpoints, so the
benchmark code reads these scores as they are (--no-rerun). The score is the ensemble's mean
logit (select_ensemble.py); `model` is "ensemble".
"""

import argparse
import logging
import sys
import tempfile
from pathlib import Path

import polars as pl
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from select_ensemble import ensemble_scores, load_members  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
logging.basicConfig(format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s", stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger("score_benchmarks")
SETS = ("genebass", "proteingym", "clinvar")


def variant_file(name, paths, tmp) -> str:
    """The rows `benchmarks.score_all` scores for variant set `name`."""
    if name == "genebass":
        out = f"{tmp}/genebass.parquet"
        keys = pl.scan_parquet(paths["genebass_master"]).select("id", "region").unique()
        pl.scan_parquet(paths["genebass_anno"]).join(keys, on=["id", "region"], how="semi").sink_parquet(out)
        return out
    if name == "proteingym":
        out = f"{tmp}/proteingym.parquet"
        (
            pl.read_parquet(paths["proteingym"])
            .with_columns(pl.concat_str(pl.lit("chr"), pl.col("id")).alias("id"))
            .unique(["id", "region"], keep="first", maintain_order=True)
            .write_parquet(out)
        )
        return out
    if name == "clinvar":
        return paths["clinvar"]
    raise ValueError(f"unknown variant set {name!r}; one of {SETS}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp-dir", required=True, help="the arm's sweep (select_ensemble.py select)")
    p.add_argument("--ensemble-file", help="default: EXP_DIR/ensemble.yaml")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--sets", nargs="*", default=list(SETS))
    p.add_argument("--config", default=str(REPO / "configs" / "perlof_benchmarks.yaml"))
    args = p.parse_args()

    from perlof.paths import load_yaml

    paths = load_yaml(args.config)["paths"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = load_members(args.exp_dir, args.ensemble_file, device)
    out_dir = Path(args.out_dir) / "benchmark_scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for name in args.sets:
            scores = ensemble_scores(models, variant_file(name, paths, tmp)).with_columns(pl.lit("ensemble").alias("model"))
            n_dup = scores.height - scores.select("id", "region").n_unique()
            if n_dup or scores["score"].null_count():
                raise ValueError(f"{name}: {n_dup} duplicated (id, region), {scores['score'].null_count()} null scores")
            scores.write_parquet(out_dir / f"{name}.parquet")
            logger.info(f"{name}: {scores.height:,} rows -> {out_dir / f'{name}.parquet'}")


if __name__ == "__main__":
    main()
