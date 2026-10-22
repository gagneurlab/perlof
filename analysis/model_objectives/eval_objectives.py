#!/usr/bin/env python3
"""The primary benchmarks of PERLoF and the objective arms, with paired intervals.

    python eval_objectives.py --out-dir OUT --models PERLOF=PERLOF_DIR avi_coding=SCORES_A avi_genes246=SCORES_B

Every model is benchmarked by analysis/_shared/benchmarks.py, unchanged (configs/
deeprvat_benchmarks.yaml), on the coding stratum, next to the baseline scores it compares:
- UKBB-Gym: mean Spearman rho per (gene, trait) (`ukbbgym_benchmark`);
- variance explained: F_captured of the singletons' carrier mean phenotypes, missing values
  penalized, with the LOFTEE / AlphaMissense baselines and the paired difference to the first model
  (`ukbbgym_variance_benchmark`, the paper's settings);
- ProteinGym: mean Spearman rho per (gene, assay) (`proteingym_benchmark`);
- ClinVar: mean auROC of P/LP vs B/LB per gene (`clinvar_benchmark`).
A model dir is a crossfit experiment or a scores-only dir with benchmark_scores/<set>.parquet
(score_benchmarks.py); the scores are read as they are (no re-scoring).

Each benchmark runs on two variant subsets:
- all: the full benchmark sets;
- unseen (--exclude-ids): AVI's test rule, the benchmark variants at genomic positions that no
  training or validation variant has. The positions are those of the rows of the --exclude-ids
  tables, with --seen-columns those where any matching boolean column is true:
  - AVI arms: `--exclude-ids avi_training.parquet --seen-columns '^(a_d\d+|b_d\d+|val_balanced)$'`
    (every resample of both arms and the validation set);
  - CADD arms: `--exclude-ids cadd_labels.parquet` (all of CADD's training variants, which CADD v1.7
    saw too).

Writes OUT/<subset>/<benchmark>.parquet (per unit and score), and OUT/summary.parquet / .tsv:
per benchmark, subset and score the mean over units, its CI (mean +- 1.96 s.e.m.) and the paired
difference first model - score with a 95% bootstrap interval over the same units (variance
explained: the benchmark's own paired bootstrap, F_diff).
"""

import argparse
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "analysis" / "_shared"))
import benchmarks as db  # noqa: E402

STRATUM = "coding"
N_BOOT, SEED = 2000, 0
UNIT_COLS = {"ukbbgym": ["region", "phenotype"], "proteingym": ["region", "file_name"], "clinvar": ["region"]}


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


def paired_diff(per_unit, unit_cols, reference, rng) -> pl.DataFrame:
    """Per score: mean over units, its s.e.m. CI, and reference - score over the units both rate,
    with a bootstrap interval over those units."""
    wide = per_unit.pivot(on="annotation", index=unit_cols, values="value")
    ref = wide[reference].to_numpy()
    rows = []
    for a in [c for c in wide.columns if c not in unit_cols]:
        v = wide[a].to_numpy()
        ok = ~np.isnan(v)
        d = (ref - v)[ok & ~np.isnan(ref)]
        boot = rng.integers(0, len(d), (N_BOOT, len(d))) if len(d) else None
        means = d[boot].mean(1) if boot is not None else np.array([np.nan])
        sem = v[ok].std(ddof=1) / np.sqrt(ok.sum()) if ok.sum() > 1 else np.nan
        rows.append({
            "annotation": a, "mean": float(v[ok].mean()), "ci_low": float(v[ok].mean() - 1.96 * sem),
            "ci_high": float(v[ok].mean() + 1.96 * sem), "n_units": int(ok.sum()),
            "diff": float(d.mean()) if len(d) else np.nan,
            "diff_low": float(np.quantile(means, 0.025)), "diff_high": float(np.quantile(means, 0.975)),
            "n_paired": len(d),
        })
    return pl.DataFrame(rows)


def evaluate(cfg, models, out_dir, rng) -> pl.DataFrame:
    names, reference = list(models), list(models)[0]
    scores = db.score_all(cfg, models, rerun=False, sets=("genebass", "proteingym", "clinvar"))
    strata = {STRATUM: db.STRATA[STRATUM]}
    per_unit = {
        "ukbbgym": db.ukbbgym_benchmark(cfg, names, scores["genebass"], strata)[STRATUM],
        "proteingym": db.proteingym_benchmark(cfg, names, scores["proteingym"], strata)[STRATUM],
        "clinvar": db.clinvar_benchmark(cfg, names, db.load_clinvar(cfg, names, scores["clinvar"]), strata)[STRATUM],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for b, pu in per_unit.items():
        if pu is None:
            continue
        pu.write_parquet(out_dir / f"{b}.parquet")
        rows.append(paired_diff(pu, UNIT_COLS[b], reference, rng).with_columns(benchmark=pl.lit(b)))
    var = db.ukbbgym_variance_benchmark(
        cfg, names, scores["genebass"], (STRATUM,), missing="penalize", baselines=True, paired=True, reference=reference
    )[STRATUM]
    if var is not None:
        var.write_parquet(out_dir / "variance.parquet")
        rows.append(var.select(
            "annotation", pl.col("F_captured").alias("mean"), pl.col("F_low").alias("ci_low"),
            pl.col("F_high").alias("ci_high"), pl.col("n_units").cast(pl.Int64), pl.col("F_diff").alias("diff"),
            pl.col("F_diff_low").alias("diff_low"), pl.col("F_diff_high").alias("diff_high"),
            pl.col("n_units").cast(pl.Int64).alias("n_paired"),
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
    rng = np.random.default_rng(SEED)
    summaries = []
    with tempfile.TemporaryDirectory() as tmp:
        for subset in args.subsets:
            c = {"all": lambda: cfg,
                 "unseen": lambda: restrict_unseen(cfg, tmp, args.exclude_ids, args.seen_columns)}[subset]()
            summaries.append(evaluate(c, models, out / subset, rng).with_columns(subset=pl.lit(subset)))
    summary = pl.concat(summaries, how="diagonal_relaxed").select(
        "benchmark", "subset", "annotation", "mean", "ci_low", "ci_high", "diff", "diff_low", "diff_high", "n_units", "n_paired"
    ).sort("benchmark", "subset", "mean", descending=[False, False, True])
    summary.write_parquet(out / "summary.parquet")
    summary.write_csv(out / "summary.tsv", separator="\t")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=220, float_precision=4):
        print(summary.filter(pl.col("annotation").is_in(list(models)) | pl.col("annotation").is_in(["alphagenome_avi", "am_pathogenicity", "cadd_raw", "gpn-star-hg38-p243-200m"])))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
