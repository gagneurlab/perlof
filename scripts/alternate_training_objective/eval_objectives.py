#!/usr/bin/env python3
r"""The primary benchmarks of PERLoF and the objective arms: per-unit values and their means.

    python eval_objectives.py --out-dir OUT --models PERLOF=PERLOF_DIR avi_coding=SCORES_A avi_perlof_genes=SCORES_B

Every model is benchmarked by analysis/_shared/benchmarks.py, unchanged (configs/
perlof_benchmarks.yaml), on the strata of the paper's figures (STRATA: those of
analysis/benchmarks/perlof_benchmarks_data.ipynb, Fig. 1-2), next to the baseline scores it compares:
- UKBB-Gym: mean Spearman rho per (gene, trait) (`ukbbgym_benchmark`), coding;
- variance explained: F_captured of the singletons' carrier mean phenotypes, missing values
  penalized, with the LOFTEE / AlphaMissense baselines and the paired difference to the first model
  (`ukbbgym_variance_benchmark`, the paper's settings), coding;
- ProteinGym: mean Spearman rho per (gene, assay) (`proteingym_benchmark`), missense (as Fig. 2c);
- ClinVar: mean auROC of P/LP vs B/LB per gene (`clinvar_benchmark`), coding.
A model dir is a crossfit experiment or a scores-only dir with benchmark_scores/<set>.parquet
(score_benchmarks.py); the scores are read as they are (no re-scoring).

Each benchmark runs on two variant subsets:
- all: the full benchmark sets;
- unseen (--exclude-ids): AVI's test rule, the benchmark variants at genomic positions that no
  training or validation variant has. The positions are those of the rows of the --exclude-ids
  tables, with --seen-columns those where any matching boolean column is true:
  - AVI arms: `--exclude-ids avi_training.parquet --seen-columns '^(a_d\d+|perlof_d\d+|val_balanced)$'`
    (every resample of both arms and the validation set);
  - CADD arms: `--exclude-ids cadd_labels.parquet` (all of CADD's training variants, which CADD v1.7
    saw too).

Writes OUT/<subset>/<benchmark>.parquet (per unit and score), and OUT/summary.parquet / .tsv:
per benchmark, subset and score the mean over units and its CI (mean +- ci_width s.e.m., as
benchmarks.summarize; variance explained: F_captured with its bootstrap CI). No tests here: the figure
notebooks test the first model against each score on the per-unit tables (paired Wilcoxon,
benchmarks.pairwise_order, as perlof_benchmarks_figure.ipynb). The variance benchmark's paired
bootstrap difference to the first model (F_diff) stays in OUT/<subset>/variance.parquet.
"""

import argparse
import copy
import sys
import tempfile
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "analysis" / "_shared"))
import benchmarks as db  # noqa: E402

# the stratum of each benchmark, as perlof_benchmarks_data.ipynb's STRATA for the paper figures (ProteinGym: Fig. 2c)
STRATA = {"ukbbgym": "coding", "variance": "coding", "proteingym": "missense", "clinvar": "coding"}


def position_of(id_col="id"):
    """chrom:pos of a chrom:pos:ref:alt id, without the `chr` prefix."""
    return pl.col(id_col).str.extract(r"^(?:chr)?([^:]+:[^:]+):", 1)


def restrict_unseen(cfg, tmp, ids_files, seen_columns=None) -> dict:
    """cfg with the benchmark tables without the variants at the positions of `ids_files` (parquets
    with `id`); with `seen_columns` (a regex) only the rows where a matching column is true count."""
    cfg = copy.deepcopy(cfg)
    p = cfg["paths"]
    seen = []
    for f in ids_files:
        t = pl.scan_parquet(f)
        if seen_columns:
            t = t.filter(pl.any_horizontal(pl.col(seen_columns)))
        seen.append(t.select(position_of().alias("_pos")))
    seen = pl.concat(seen).unique()
    for key in ("genebass_master", "proteingym", "clinvar"):
        out = f"{tmp}/unseen_{key}.parquet"
        (
            pl.scan_parquet(p[key]).with_columns(position_of().alias("_pos"))
            .join(seen, on="_pos", how="anti").drop("_pos").sink_parquet(out)
        )
        p[key] = out
    return cfg


def summarize_units(per_unit, ci_width) -> pl.DataFrame:
    """Per score: the mean of `value` over units and its CI, mean +- ci_width s.e.m. (as
    benchmarks.summarize; units without a value left out)."""
    v = pl.col("value")
    return (
        per_unit.filter(v.is_not_null() & v.is_not_nan())
        .group_by("annotation")
        .agg(mean=v.mean(), sem=v.std() / pl.len().sqrt(), n_units=pl.len().cast(pl.Int64))
        .select("annotation", "mean", ci_low=pl.col("mean") - ci_width * pl.col("sem"),
                ci_high=pl.col("mean") + ci_width * pl.col("sem"), n_units="n_units")
    )


def evaluate(cfg, models, out_dir) -> pl.DataFrame:
    names, reference = list(models), list(models)[0]
    scores = db.score_all(cfg, models, rerun=False, sets=("genebass", "proteingym", "clinvar"))
    def stratum(b):
        return {STRATA[b]: db.STRATA[STRATA[b]]}

    per_unit = {
        "ukbbgym": db.ukbbgym_benchmark(cfg, names, scores["genebass"], stratum("ukbbgym"))[STRATA["ukbbgym"]],
        "proteingym": db.proteingym_benchmark(cfg, names, scores["proteingym"], stratum("proteingym"))[STRATA["proteingym"]],
        "clinvar": db.clinvar_benchmark(cfg, names, db.load_clinvar(cfg, names, scores["clinvar"]), stratum("clinvar"))[STRATA["clinvar"]],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for b, pu in per_unit.items():
        if pu is None:
            continue
        pu.write_parquet(out_dir / f"{b}.parquet")
        rows.append(summarize_units(pu, cfg["ci_width"]).with_columns(benchmark=pl.lit(b)))
    var = db.ukbbgym_variance_benchmark(
        cfg, names, scores["genebass"], (STRATA["variance"],), missing="penalize", baselines=True, paired=True, reference=reference
    )[STRATA["variance"]]
    if var is not None:
        var.write_parquet(out_dir / "variance.parquet")
        rows.append(var.select(
            "annotation", pl.col("F_captured").alias("mean"), pl.col("F_low").alias("ci_low"),
            pl.col("F_high").alias("ci_high"), pl.col("n_units").cast(pl.Int64),
        ).with_columns(benchmark=pl.lit("variance")))
    return pl.concat(rows, how="diagonal_relaxed")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--models", nargs="+", required=True, metavar="NAME=DIR", help="the first is the reference")
    p.add_argument("--config", default=db.DEFAULT_CONFIG)
    p.add_argument("--subsets", nargs="+", default=["all", "unseen"], choices=["all", "unseen"])
    p.add_argument("--exclude-ids", nargs="+", help="subset `unseen`: parquets with `id`, the training and validation variants")
    p.add_argument("--seen-columns", help="subset `unseen`: a regex of boolean columns of --exclude-ids; only rows where one is true count")
    args = p.parse_args()
    if "unseen" in args.subsets and not args.exclude_ids:
        p.error("subset unseen needs --exclude-ids")
    models = dict(m.split("=", 1) for m in args.models)
    cfg = db.load_config(args.config)
    out = Path(args.out_dir)
    summaries = []
    with tempfile.TemporaryDirectory() as tmp:
        for subset in args.subsets:
            c = {"all": lambda: cfg,
                 "unseen": lambda: restrict_unseen(cfg, tmp, args.exclude_ids, args.seen_columns)}[subset]()
            summaries.append(evaluate(c, models, out / subset).with_columns(subset=pl.lit(subset)))
    summary = pl.concat(summaries, how="diagonal_relaxed").select(
        "benchmark", "subset", "annotation", "mean", "ci_low", "ci_high", "n_units"
    ).sort("benchmark", "subset", "mean", descending=[False, False, True])
    summary.write_parquet(out / "summary.parquet")
    summary.write_csv(out / "summary.tsv", separator="\t")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, float_precision=4):
        print(summary.filter(pl.col("annotation").is_in(list(models)) | pl.col("annotation").is_in(["alphagenome_avi", "am_pathogenicity", "cadd_raw", "gpn-star-hg38-p243-200m"])))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
