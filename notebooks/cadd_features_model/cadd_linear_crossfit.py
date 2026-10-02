"""Refit, cross-fit and benchmark-score the linear summary-statistic model -- the "exact
linear fits" of sumstat_training_cadd_features.ipynb -- on CADD's features or on
DeepRVAT's.

    python cadd_linear_crossfit.py --fit               # refit + cross-fit, held-out evaluation
    python cadd_linear_crossfit.py --score-benchmark   # the GPN benchmark variants
    sbatch cadd_linear_crossfit.sbatch --fit            # same arguments

    # the same model on DeepRVAT's inputs (`rare_variant_annotations` of --config)
    python cadd_linear_crossfit.py --fit --features deeprvat [--variants all]

`--features cadd` (default): the notebook's CADD-scaled feature table with interaction
terms; SNVs only, CADD has no indel features. `--features deeprvat`: the annotation
table and feature list of --config, the inputs of the DeepRVAT models; `--variants all`
also trains on (and scores) indels, `snv` (default) keeps the rows the CADD model has.
Genes, pLoF anchors and gene folds always come from all variants
(`assign_gene_folds`, as in `sumstats_crossfit.py`, so the folds are the DeepRVAT
cross-fitting's -- checked against --deeprvat-crossfit-dir). Models:

* `full`: all genes. The penalty (ridge lambda, or elastic-net alpha and l1_ratio) is
  chosen by gene-grouped CV over the genes, then the model is refitted on all of them.
* `fold{k}`: the genes outside fold k, rows sharing a variant id with fold k dropped
  (`drop_heldout`), the penalty chosen by CV within those genes. Fold k is never seen,
  neither by the weights nor by the penalty choice.

Outputs in --out-dir:
    run_config.json, gene_folds.parquet
    {fold0..fold4,full}/weights.tsv     feature, weight (on CADD-scaled features)
    {fold0..fold4,full}/setting.json    the penalty CV chose, with its CV score
    {fold0..fold4,full}/cv.parquet      CV score of every setting
    training_variant_scores.parquet     per training SNV: heldout_score (its fold's
                                        model), full_score, cadd_score (CADD's weights
                                        on the same features), cadd_rawscore (CADD's
                                        own) and, if available, DeepRVAT's held-out score
    per_gene_correlation.parquet        per gene corr(beta, score) for these scores,
                                        on the rows all scores have (+ all rows)
    heldout_comparison.parquet          paired bootstrap of the held-out model against
                                        the others, over all genes
    benchmark_cadd_lines.parquet        CADD lines of the benchmark variants (cache)
    gpn_msa_benchmarks_scored.parquet   as `sumstats_crossfit.py --apply`: id, region,
                                        score, model, is_training_row,
                                        id_in_training_data; null for non-SNVs and
                                        variants without a CADD line

The benchmark scores come from CADD's lines for `cadd` features, and straight from the
benchmark's annotation table for `deeprvat` features (a `consequence_*` column that
table lacks is 0, as in benchmarks/deeprvat_scoring.py).

To add the scores to benchmarks/gpn_msa/fig2.ipynb, list --out-dir under
`deeprvat_models` in configs/gpn_msa_benchmarks.yaml: the notebook reads
gpn_msa_benchmarks_scored.parquet from there.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from deeprvat2_sumstats.cadd_features import (
    cadd_feature_columns,
    extract_cadd_lines,
    is_snv,
    load_cadd_model,
    score_linear_cadd,
)
from deeprvat2_sumstats.linear_sumstat import (
    linear_sumstat_cv,
    paired_bootstrap,
    per_gene_correlation,
    select_best,
    summarise,
    sumstat_design_from_table,
)
from deeprvat2_sumstats.sumstats_data import (
    assign_gene_folds,
    drop_heldout,
    load_sumstats_table,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sumstats_crossfit import routing  # noqa: E402

REPO_DIR = Path(__file__).resolve().parents[2]
PROJECT = Path("${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats")
DEFAULTS = {
    "config": REPO_DIR / "configs" / "genebass_sumstats_deepset.yaml",
    "cadd_feature_file": PROJECT / "annotation/genebass/"
    "cadd_v1.7_model_features_interactions_caddscaled.parquet",
    # default: experiments/sumstats_cadd_features/linear_crossfit[_deeprvat_features][_all_variants]
    "out_dir": None,
    "deeprvat_crossfit_dir": PROJECT / "experiments/hyperopted_all_annos_sig_genes_cv/crossfit",
    "benchmark_config": REPO_DIR / "configs" / "gpn_msa_benchmarks.yaml",
    "cadd_file": Path("${PERLOF_DATA}/raw/cadd/v1.7/GRCh38/whole_genome_SNVs.parquet"),
}
# the notebook's grid: ridge lambda in Adam weight_decay units, elastic-net l1_ratios
RIDGE_LAMBDAS = sorted(set(np.logspace(-2, 3, 21).round(6)) | {1e-4, 1e-3, 1e-2, 0.1, 1.0, 2.0, 3.0})
L1_RATIOS = [0.1, 0.5, 0.9, 1.0]
FULL = "full"

logger = logging.getLogger("cadd_linear_crossfit")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")


def model_names(n_folds):
    return [f"fold{k}" for k in range(n_folds)] + [FULL]


def load_training_table(args):
    """The notebook's data prep up to the batches: all variants, with the features."""
    with open(args.config, "rb") as f:
        config = yaml.safe_load(f)
    config["sumstats"]["variant_threshold"] = 1  # as the notebook sets it
    if args.features == "cadd":
        config["annotation_file"] = str(args.cadd_feature_file)
        anno_cols = cadd_feature_columns(include_interactions=True)
    else:
        anno_cols = list(config["rare_variant_annotations"])
    df, _ = load_sumstats_table(config, anno_cols)
    folds = assign_gene_folds(df, args.n_folds)
    return df, folds, anno_cols


def training_rows(df, args):
    return df.filter(is_snv()) if args.variants == "snv" else df


def check_folds(folds, args):
    """The folds must be the ones fitted and, if available, DeepRVAT's."""
    path = args.out_dir / "gene_folds.parquet"
    if path.exists():
        if not pl.read_parquet(path).sort("gene_id").equals(folds.sort("gene_id")):
            raise ValueError(f"Gene folds differ from {path}: data or config changed")
    else:
        folds.write_parquet(path)
    dv = Path(args.deeprvat_crossfit_dir) / "gene_folds.parquet"
    if dv.exists():
        same = pl.read_parquet(dv).sort("gene_id").equals(folds.sort("gene_id"))
        logger.info("Gene folds identical to DeepRVAT's cross-fitting (%s): %s", dv, same)
    else:
        logger.info("No DeepRVAT gene folds at %s to compare with", dv)


def fit_model(rows, anno_cols, args, model_dir):
    """Penalty by gene-grouped CV on `rows`, then the weights refitted on all of them."""
    t0 = time.time()
    design = sumstat_design_from_table(rows, anno_cols)
    settings, cv, weights = linear_sumstat_cv(
        design, RIDGE_LAMBDAS, L1_RATIOS, n_folds=args.inner_folds,
        standardize=args.scaling == "train_sd",
    )
    best = select_best(settings, cv)
    w = weights[best["score"]]
    model_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"feature": anno_cols, "weight": w}).write_csv(
        model_dir / "weights.tsv", separator="\t"
    )
    (model_dir / "setting.json").write_text(json.dumps(best, indent=2, default=float))
    summarise(cv).join(settings, on="score").write_parquet(model_dir / "cv.parquet")
    logger.info(
        "%s: %d genes, %d SNVs -> %s (CV avg_abs_correlation %.4f, %d non-zero) in %.0f s",
        model_dir.name, len(np.unique(design["gene"])), len(design["t"]), best["score"],
        best["avg_abs_correlation"], best["n_nonzero"], time.time() - t0,
    )
    return w


def load_weights(args):
    names = model_names(args.n_folds)
    missing = [n for n in names if not (args.out_dir / n / "weights.tsv").exists()]
    if missing:
        raise FileNotFoundError(f"No weights yet for {missing} in {args.out_dir}: run --fit")
    weights, anno_cols = {}, None
    for n in names:
        tbl = pl.read_csv(args.out_dir / n / "weights.tsv", separator="\t")
        anno_cols = anno_cols or tbl["feature"].to_list()
        assert tbl["feature"].to_list() == anno_cols
        weights[n] = tbl["weight"].to_numpy()
    return weights, anno_cols


def fit(args):
    df, folds, anno_cols = load_training_table(args)
    check_folds(folds, args)
    train = training_rows(df, args)
    logger.info(
        "%s features (%d), %s: %d of %d rows, %d genes", args.features, len(anno_cols),
        args.variants, train.height, df.height, df["gene_id"].n_unique(),
    )

    weights = {}
    for name in model_names(args.n_folds):
        if name == FULL:
            rows = train
        else:
            k = int(name.removeprefix("fold"))
            rows = drop_heldout(train, folds.filter(pl.col("fold") == k)["gene_id"].to_list())
        weights[name] = fit_model(rows, anno_cols, args, args.out_dir / name)

    # --- held-out scores of every training SNV --------------------------------
    scored = train.join(folds.select("gene_id", "fold"), on="gene_id", how="left", validate="m:1")
    x = scored.select(anno_cols).to_numpy().astype(np.float64)
    fold = scored["fold"].to_numpy()
    heldout = np.full(scored.height, np.nan)
    for k in range(args.n_folds):
        heldout[fold == k] = x[fold == k] @ weights[f"fold{k}"]
    scored = scored.select(
        "id", pl.col("gene_id").alias("region"), "phenotype", "beta", "SE", "w", "beta1", "fold",
    ).with_columns(
        heldout_score=pl.Series(heldout),
        full_score=pl.Series(x @ weights[FULL]),
    )
    score_cols = ["heldout_score", "full_score"]
    if args.features == "cadd":
        # CADD's weights on the same (CADD-scaled) features
        coefs, intercept = load_cadd_model()
        cadd = dict(coefs.select("feature", "coef").iter_rows())
        cadd_w = np.array([cadd.get(a, 0.0) for a in anno_cols])
        scored = scored.with_columns(cadd_score=pl.Series(x @ cadd_w + intercept))
        score_cols.append("cadd_score")
    if Path(args.cadd_feature_file).exists():
        # CADD's own score, SNVs only: the evaluation is on the rows every score has
        scored = scored.join(
            pl.read_parquet(args.cadd_feature_file, columns=["id", "region", "cadd_rawscore"]),
            on=["id", "region"], how="left", validate="1:1",
        )
        score_cols.append("cadd_rawscore")
    dv = Path(args.deeprvat_crossfit_dir) / "training_variant_scores.parquet"
    if dv.exists():
        scored = scored.join(
            pl.read_parquet(dv).select("id", "region", pl.col("heldout_score").alias("deeprvat_heldout")),
            on=["id", "region"], how="left", validate="1:1",
        )
        score_cols.append("deeprvat_heldout")
    scored.write_parquet(args.out_dir / "training_variant_scores.parquet")

    # --- held-out evaluation over all genes, the same rows for every score ---------
    # "common": the rows every score has (CADD's own: SNVs); with indels in training
    # also "all rows", without the CADD scores
    subsets = {"common": score_cols}
    if args.variants == "all":
        subsets["all rows"] = [c for c in score_cols if c not in ("cadd_score", "cadd_rawscore")]
    per_gene, comparison = [], []
    for subset, cols in subsets.items():
        rows = scored.drop_nulls(cols)
        logger.info("Evaluation '%s': %d of %d rows", subset, rows.height, scored.height)
        ev = {"gene": rows["region"].to_numpy(), "bhat": rows["beta"].to_numpy(),
              "sign": np.sign(rows["beta1"].to_numpy())}
        pg = pl.concat([per_gene_correlation(ev, rows[c].to_numpy(), c) for c in cols])
        per_gene.append(pg.with_columns(subset=pl.lit(subset)))
        comparison += [
            {"subset": subset, **paired_bootstrap(pg, "heldout_score", b)}
            for b in cols if b != "heldout_score"
        ]
    per_gene, comparison = pl.concat(per_gene), pl.DataFrame(comparison)
    per_gene.write_parquet(args.out_dir / "per_gene_correlation.parquet")
    comparison.write_parquet(args.out_dir / "heldout_comparison.parquet")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, fmt_str_lengths=40, tbl_width_chars=200):
        print(summarise(per_gene, by=("subset", "score")).sort("subset", "avg_abs_correlation", descending=[False, True]))
        print(comparison)


def score_benchmark(args):
    weights, anno_cols = load_weights(args)
    df, folds, _ = load_training_table(args)
    check_folds(folds, args)
    train = training_rows(df, args)

    bench = yaml.safe_load(Path(args.benchmark_config).read_text())
    annotation_file = Path(bench["annotation_dir"]) / "vep_annotations_processed_cadd_fill_na.parquet"
    keys = pl.scan_parquet(annotation_file).select("id", "region").unique().collect()
    logger.info("%s: %d (id, region), %d variants", annotation_file, keys.height, keys["id"].n_unique())

    if args.features == "cadd":
        lines = args.out_dir / "benchmark_cadd_lines.parquet"
        if not lines.exists():
            extract_cadd_lines(args.cadd_file, keys["id"].unique(), lines)

    # every (id, region) by a model that has not seen it, as sumstats_crossfit.apply_models
    exact, by_id = routing(train, folds)
    routed = (
        keys.join(exact, on=["id", "region"], how="left", validate="1:1")
        .join(by_id, on="id", how="left", validate="m:1")
        .with_columns(
            is_training_row=pl.col("fold").is_not_null(),
            id_in_training_data=pl.col("id_fold").is_not_null(),
            model=pl.when(pl.col("id_fold").is_not_null())
            .then(pl.lit("fold") + pl.coalesce("fold", "id_fold").cast(pl.String))
            .otherwise(pl.lit(FULL)),
        )
        .drop("fold", "id_fold")
    )
    if args.features == "cadd":
        scores = score_linear_cadd(keys, lines, weights, anno_cols)
    else:
        scores = score_annotation_table(annotation_file, weights, anno_cols)
        if args.variants == "snv":
            # trained on SNVs: indels would be scored off the training distribution
            scores = scores.with_columns(
                pl.when(is_snv()).then(pl.col(n)).alias(n) for n in weights
            )
    score = pl.lit(None, pl.Float64)
    for n in weights:
        score = pl.when(pl.col("model") == n).then(pl.col(n)).otherwise(score)
    out = (
        routed.join(scores, on=["id", "region"], how="left", validate="1:1")
        .select("id", "region", score.alias("score"), "model", "is_training_row", "id_in_training_data")
    )
    output = args.out_dir / "gpn_msa_benchmarks_scored.parquet"
    out.write_parquet(output)
    logger.info(
        "Wrote %s: %d (id, region), %d scored, by model %s",
        output, out.height, out["score"].is_not_null().sum(),
        dict(out.group_by("model").len().sort("model").iter_rows()),
    )


def score_annotation_table(annotation_file, weights, anno_cols, chunk_rows=2_000_000):
    """Every model on every (id, region) of an annotation table with raw `anno_cols`,
    chunk by chunk. A `consequence_*` column the table lacks is 0: the annotation
    pipeline only makes the columns of consequences that occur (deeprvat_scoring.py)."""
    anno = pl.scan_parquet(annotation_file)
    columns = anno.collect_schema().names()
    missing = [a for a in anno_cols if a not in columns]
    other = [a for a in missing if not a.startswith("consequence_")]
    if other:
        raise ValueError(f"{annotation_file} lacks model inputs {other}")
    if missing:
        logger.info("Not in %s, set to 0: %s", annotation_file, missing)
    anno = anno.with_columns(pl.lit(0.0).alias(a) for a in missing)
    names = list(weights)
    w_mat = np.stack([weights[n] for n in names], axis=1)
    n_rows = anno.select(pl.len()).collect().item()
    out = []
    for start in range(0, n_rows, chunk_rows):
        chunk = anno.slice(start, chunk_rows).select("id", "region", *anno_cols).collect()
        s = chunk.select(anno_cols).to_numpy().astype(np.float64) @ w_mat
        out.append(chunk.select("id", "region").with_columns(
            pl.Series(n, s[:, j]).fill_nan(None) for j, n in enumerate(names)
        ))
    return pl.concat(out).unique(subset=["id", "region"], keep="first")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    step = parser.add_mutually_exclusive_group(required=True)
    step.add_argument("--fit", action="store_true", help="refit + cross-fit, held-out evaluation")
    step.add_argument("--score-benchmark", action="store_true", help="score the GPN benchmark variants")
    for key, value in DEFAULTS.items():
        parser.add_argument(f"--{key.replace('_', '-')}", type=Path, default=value)
    parser.add_argument("--features", choices=["cadd", "deeprvat"], default="cadd",
                        help="CADD's features, or DeepRVAT's (rare_variant_annotations of --config)")
    parser.add_argument("--variants", choices=["snv", "all"], default="snv",
                        help="train and score on SNVs only, or all variants (deeprvat features)")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=5, help="CV folds for the penalty")
    parser.add_argument("--scaling", choices=["train_sd", "cadd_sd"], default="train_sd",
                        help="train_sd: features also standardised on the training SNVs")
    args = parser.parse_args()
    if args.features == "cadd" and args.variants == "all":
        parser.error("CADD's pre-scored table has no indel features: --variants all needs --features deeprvat")
    if args.out_dir is None:
        name = "linear_crossfit"
        name += "_deeprvat_features" if args.features == "deeprvat" else ""
        name += "_all_variants" if args.variants == "all" else ""
        args.out_dir = PROJECT / "experiments/sumstats_cadd_features" / name
    args.out_dir.mkdir(parents=True, exist_ok=True)

    run_config = {k: str(v) for k, v in vars(args).items()}
    path = args.out_dir / "run_config.json"
    if args.fit:
        path.write_text(json.dumps(run_config, indent=2))
        fit(args)
    else:
        fitted = json.loads(path.read_text()) if path.exists() else {}
        # fits from before --features / --variants existed were cadd / snv
        fitted = {"features": "cadd", "variants": "snv", **fitted} if fitted else {}
        for key in ("config", "cadd_feature_file", "n_folds", "scaling", "features", "variants"):
            if fitted and fitted[key] != run_config[key]:
                raise ValueError(f"--{key} differs from the fit's ({fitted[key]})")
        score_benchmark(args)


if __name__ == "__main__":
    main()
