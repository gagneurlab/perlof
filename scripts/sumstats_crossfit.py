"""Cross-fitted PERLoF models, their held-out scores, and scoring new variants with them.

The training table (scripts/build_training_table.py, `training_table` in the config) assigns
every gene to one of N cross-fitting folds (`fold`).

* `fold{k}`: trained on every gene outside fold k, split into train and val units
  (`split_train_val`), so it has seen none of fold k's variants, neither as a training target
  nor for early stopping. Its scores on fold k are the held-out predictions. Rows of other
  genes that share a variant id with fold k are dropped too.
* `full`: trained on all genes (same split). It scores every variant that is not in the
  training table, and its scores on the training variants are the "has seen it" check
  against the held-out ones.

    python sumstats_crossfit.py --exp-dir EXP --train fold0      # ... fold4, full
    python sumstats_crossfit.py --exp-dir EXP --score            # once all are trained

    # any annotation parquet (id, region, the raw annotation columns)
    python sumstats_crossfit.py --exp-dir EXP --apply new_variants.parquet --output new_scores.parquet

With `ensemble_of` in the config (a list of crossfit experiment dirs, the same data with different
seeds; scripts/sumstats_ensemble.sh writes it), `--apply` gives every variant the mean score of the
members.

Routing (`route`, used by --apply): every variant of a training gene -- a training row or not,
e.g. one above the allele-count threshold -- is scored by the fold model that held out that gene;
a variant of another gene whose id is in the training data by a fold model that held out that id;
everything else by the full model. `model` in the output says which. --apply needs only the
experiment dir: the checkpoints and training_variant_scores.parquet (which training variants are
in which fold).

Outputs in <exp-dir>/<name>/:
    {fold0..fold4,full}/                 best_model.ckpt, gene_roles.parquet, train_config.yaml, logs/
    variant_scores_long.parquet          every model x every training variant, with the
                                         variant's role for that model (train/val/test)
    training_variant_scores.parquet      one row per training variant: heldout_score,
                                         full_score (+ full_role), fold_train_score_mean
    per_gene_correlation.parquet         per-unit corr(beta, beta1 * score) per score
"""

import argparse
import copy
import logging
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import torch
import yaml

from perlof.models import load_model, score_variants
from perlof.scoring import cmd_vep
from perlof.sumstats_data import (
    drop_heldout,
    load_training_table,
    make_batches,
    smart_standardize,
    split_train_val,
)
from perlof.train import train_once

REPO_DIR = Path(__file__).resolve().parent.parent  # scripts/ lives in the repo root
VAL_FRAC = 0.3
FULL = "full"

logger = logging.getLogger("sumstats_crossfit")
logging.basicConfig(level=logging.INFO)
torch.set_float32_matmul_precision("medium")


def load_config(config_path, max_epochs=None, min_epochs=None):
    config_path = Path(config_path).resolve()  # relative to the current directory
    logger.info("Config: %s", config_path)
    with open(config_path, "rb") as f:
        config = yaml.safe_load(f)
    if "training" in config:
        trainer = config["training"]["pl_trainer"]
        if max_epochs is not None:
            trainer["max_epochs"] = max_epochs
        if min_epochs is not None:
            trainer["min_epochs"] = min_epochs
    return config


def model_names(n_folds):
    return [f"fold{k}" for k in range(n_folds)] + [FULL]


def n_folds_of(df):
    return int(df["fold"].max()) + 1


def gene_split(df, name):
    """The rows a model trains on, and its units by role: train, val, test (held out)."""
    if name == FULL:
        test = []
        rest = df
    else:
        k = int(name.removeprefix("fold"))
        held_out = df.filter(pl.col("fold") == k)
        test = held_out["unit"].unique().sort().to_list()
        rest = drop_heldout(df, held_out["region"].unique().to_list())
    return rest, {**split_train_val(rest, VAL_FRAC), "test": test}


def train(config, out_dir, name):
    df, annotations = load_training_table(config["training_table"])
    names = model_names(n_folds_of(df))
    if name not in names:
        raise ValueError(f"--train must be one of {names}, not {name!r}")
    train_df, roles = gene_split(df, name)

    model_dir = out_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    # a record of what this model was trained with
    with open(model_dir / "train_config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    pl.concat(
        [pl.DataFrame({"unit": pl.Series(units, dtype=pl.String), "role": role}) for role, units in roles.items() if units]
    ).write_parquet(model_dir / "gene_roles.parquet")
    logger.info("%s: %s", name, ", ".join(f"{len(u)} {role} units" for role, u in roles.items()))

    batch_dict, betas, standardize_dict = make_batches(train_df, roles, annotations)
    train_once(config, batch_dict, betas, annotations, standardize_dict, model_dir, run_name=f"crossfit_{name}")


def score_table(model_dir, df):
    """φ of `model_dir`'s model for every row of the training table `df` (raw annotations)."""
    model = load_model(model_dir / "best_model.ckpt")
    anno_cols = list(model.hparams.annotations)
    x, _ = smart_standardize(df.select(anno_cols).to_numpy(), anno_cols, model.hparams.annotation_standardize_dict)
    with torch.no_grad():
        return score_variants(model, torch.tensor(x, dtype=torch.float32)).numpy()


def per_gene_correlation(scores, score_cols):
    """corr(beta, beta1 * score) within each unit -- the validation metric,
    `val_avg_correlation` -- for each score column."""
    return (
        scores.group_by("unit", "full_role", "fold")
        .agg(
            pl.len().alias("n_variants"),
            *[
                (pl.corr("beta", c) * pl.col("beta1").first().sign()).alias(c)
                for c in score_cols
            ],
        )
        .unpivot(
            index=["unit", "full_role", "fold", "n_variants"],
            on=score_cols,
            variable_name="score",
            value_name="correlation",
        )
    )


def score(config, out_dir):
    df, _ = load_training_table(config["training_table"])
    names = model_names(n_folds_of(df))
    missing = [n for n in names if not (out_dir / n / "best_model.ckpt").exists()]
    if missing:
        raise FileNotFoundError(f"No best_model.ckpt yet for {missing} in {out_dir}")
    training = df.select("id", "unit", "phenotype", "beta", "SE", "w", "beta1", "region", "fold")

    # --- every model on every training variant -------------------------------
    long = []
    for name in names:
        roles = pl.read_parquet(out_dir / name / "gene_roles.parquet")
        scored = training.select("id", "unit").with_columns(score=score_table(out_dir / name, df)).join(
            roles, on="unit", how="left", validate="m:1"
        )
        # rows `drop_heldout` removed: their unit is train/val, but they share a
        # variant id with the held-out fold, so this model never saw them
        test_ids = scored.filter(pl.col("role") == "test")["id"].implode()
        long.append(
            scored.with_columns(
                model=pl.lit(name),
                role=pl.when((pl.col("role") != "test") & pl.col("id").is_in(test_ids))
                .then(pl.lit("dropped_shared_id"))
                .otherwise(pl.col("role")),
            )
        )
    long = pl.concat(long)
    long.write_parquet(out_dir / "variant_scores_long.parquet")

    heldout = long.filter(pl.col("role") == "test")
    assert heldout.select("id", "unit").is_duplicated().sum() == 0
    fold_train = (
        long.filter((pl.col("model") != FULL) & (pl.col("role") == "train"))
        .group_by("id", "unit")
        .agg(
            pl.col("score").mean().alias("fold_train_score_mean"),
            pl.len().alias("n_fold_models_trained_on"),
        )
    )
    per_variant = (
        training.join(
            heldout.select("id", "unit", pl.col("score").alias("heldout_score"), pl.col("model").alias("heldout_model")),
            on=["id", "unit"],
            how="left",
            validate="1:1",
        )
        .join(
            long.filter(pl.col("model") == FULL).select(
                "id", "unit", pl.col("score").alias("full_score"), pl.col("role").alias("full_role")
            ),
            on=["id", "unit"],
            how="left",
            validate="1:1",
        )
        .join(fold_train, on=["id", "unit"], how="left", validate="1:1")
    )
    n_unscored = per_variant["heldout_score"].null_count()
    if n_unscored:
        raise ValueError(f"{n_unscored} training variants have no held-out score")
    # region = the gene, as the evaluations and `routing_rows` expect
    per_variant.write_parquet(out_dir / "training_variant_scores.parquet")

    # --- sanity check: held-out vs seen, per-unit correlation with the target ------
    score_cols = ["heldout_score", "full_score", "fold_train_score_mean"]
    corr = per_gene_correlation(per_variant, score_cols)
    corr.write_parquet(out_dir / "per_gene_correlation.parquet")
    with pl.Config(tbl_rows=-1):
        print(
            # NaN: constant score/target in a unit, or no fold model trained on it
            corr.filter(pl.col("correlation").is_not_nan())
            .group_by("full_role", "score")
            .agg(
                pl.len().alias("n_units"),
                pl.col("correlation").mean().alias("avg_correlation"),
                pl.col("correlation").abs().mean().alias("avg_abs_correlation"),
            )
            .sort("full_role", "score")
        )
        print(
            per_variant.group_by("full_role").agg(
                pl.corr("heldout_score", "full_score").alias("corr_heldout_vs_full"),
                pl.corr("heldout_score", "full_score", method="spearman").alias("spearman_heldout_vs_full"),
            )
        )


# --------------------------------------------------------------------------
# scoring new variants
# --------------------------------------------------------------------------
def routing_rows(crossfit_dir):
    """(id, region, fold) of every training variant of a crossfit experiment, from its
    training_variant_scores.parquet (`--score`)."""
    return (
        pl.read_parquet(Path(crossfit_dir) / "training_variant_scores.parquet", columns=["id", "region", "fold"])
        .unique()
        .sort("region", "id")
    )


def route(keys, rows):
    """Which model scores each (id, region) of `keys`: one that has seen neither the gene
    nor, where possible, the variant id. `rows` are the training variants (`routing_rows`).

    * region is a training gene -> the fold that held out that gene, for every variant
      of it, in the training table or not (e.g. above the allele-count threshold). That
      fold also dropped the gene's training ids under every other gene (`drop_heldout`).
    * region is not a training gene, but the id is in the training table under some
      gene -> the lowest fold that held out one of its genes; any such fold has dropped
      all copies of the id.
    * everything else -> the full model, which has seen neither.

    The one case no model covers: a variant of training gene A that is not a training
    row of A, but is one of another gene B in a different fold. A's fold still wins
    (never seen the gene), but it has trained on the id through B; these rows are
    counted in the log.
    """
    gene_fold = rows.select("region", pl.col("fold").alias("gene_fold")).unique()
    by_id = rows.group_by("id").agg(pl.col("fold").min().alias("id_fold"))
    routed = (
        keys.join(rows, on=["id", "region"], how="left", validate="1:1")
        .join(gene_fold, on="region", how="left", validate="m:1")
        .join(by_id, on="id", how="left", validate="m:1")
        .with_columns(
            is_training_row=pl.col("fold").is_not_null(),
            in_training_gene=pl.col("gene_fold").is_not_null(),
            id_in_training_data=pl.col("id_fold").is_not_null(),
            model=pl.when(pl.col("gene_fold").is_not_null() | pl.col("id_fold").is_not_null())
            .then(pl.lit("fold") + pl.coalesce("gene_fold", "id_fold").cast(pl.String))
            .otherwise(pl.lit(FULL)),
        )
    )
    # fold k trained on an id unless one of the id's training genes is in fold k
    id_seen = (
        routed.filter(pl.col("in_training_gene") & ~pl.col("is_training_row"))
        .select("id", "region", "gene_fold")
        .join(rows.select("id", "fold"), on="id")
        .group_by("id", "region")
        .agg((pl.col("fold") != pl.col("gene_fold")).all().alias("id_seen"))
        .filter("id_seen")
    )
    if id_seen.height:
        logger.warning(
            "%d rows of a training gene are training rows of another gene in a "
            "different fold: their gene's fold model has trained on the variant id",
            id_seen.height,
        )
    return routed.drop("fold", "gene_fold", "id_fold")


def model_annotations(crossfit_dir):
    """The annotations the models of a crossfit experiment take, from its full model's checkpoint."""
    ckpt = torch.load(Path(crossfit_dir) / FULL / "best_model.ckpt", map_location="cpu", weights_only=False)
    return list(ckpt["hyper_parameters"]["annotations"])


def apply_models(crossfit_dir, annotation_file, output, rows=None):
    """Score every (id, region) of `annotation_file` with a model of `crossfit_dir` that has never
    seen its gene (see `route`). `annotation_file` needs `id`, `region` and the raw (unscaled)
    annotation columns the models were trained on; consequence one-hots absent from it are 0."""
    crossfit_dir = Path(crossfit_dir)
    rows = routing_rows(crossfit_dir) if rows is None else rows
    names = model_names(int(rows["fold"].max()) + 1)
    missing = [n for n in names if not (crossfit_dir / n / "best_model.ckpt").exists()]
    if missing:
        raise FileNotFoundError(f"No best_model.ckpt for {missing} in {crossfit_dir}")
    anno_cols = model_annotations(crossfit_dir)

    annotations = pl.scan_parquet(annotation_file)
    # consequence one-hots absent from the file (no variant has that consequence)
    # are all-zero; any other missing annotation is still an error in cmd_vep
    present = set(annotations.collect_schema().names())
    absent = [c for c in anno_cols if c not in present and c.startswith("consequence_")]
    if absent:
        logger.warning("Filling absent consequence columns with 0: %s", absent)
        annotations = annotations.with_columns(pl.lit(0, dtype=pl.Float32).alias(c) for c in absent)
    # the annotation file should be NA-filled, but older files left the protein
    # domain flags null for variants outside any gene (region = null)
    schema = annotations.collect_schema()
    n_null = annotations.select(pl.col(anno_cols).null_count()).collect().row(0, named=True)
    n_null = {c: n for c, n in n_null.items() if n}
    if n_null:
        logger.warning("Filling nulls with 0 in %s (null counts: %s)", annotation_file, n_null)
        annotations = annotations.with_columns(pl.col(c).fill_null(pl.lit(0).cast(schema[c])) for c in n_null)
    routed = route(annotations.select("id", "region").collect(), rows)
    logger.info(
        "Routing %s: %s", annotation_file, dict(routed.group_by("model").len().sort("model").iter_rows())
    )

    # one annotation subset per model, so each variant is scored exactly once
    tmp_dir = Path(output).parent / f".{Path(output).stem}_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for name in names:
        keys = routed.filter(pl.col("model") == name).select("id", "region")
        if keys.is_empty():
            continue
        subset = tmp_dir / f"{name}.parquet"
        # nulls_equal: variants outside any gene have region = null
        annotations.join(keys.lazy(), on=["id", "region"], how="semi", nulls_equal=True).sink_parquet(subset)
        parts.append(
            cmd_vep(SimpleNamespace(annotation_file=str(subset), model_dir=str(crossfit_dir / name),
                                    model_name="score", return_only=True))
        )
        subset.unlink()
    tmp_dir.rmdir()

    scores = routed.join(
        pl.concat(parts), on=["id", "region"], how="left", validate="1:1", nulls_equal=True
    ).select("id", "region", "score", "model", "is_training_row", "in_training_gene", "id_in_training_data")
    assert scores["score"].null_count() == 0
    scores.write_parquet(output)
    logger.info(
        "Wrote %s: %d variants, %d by a held-out fold model", output, scores.height, (scores["model"] != FULL).sum()
    )
    return scores


def ensemble_rows(member_dirs):
    """The members' common `routing_rows`: they must have been trained on the same data."""
    rows = routing_rows(member_dirs[0])
    for d in member_dirs[1:]:
        if not routing_rows(d).equals(rows):
            raise ValueError(f"{d}: other training variants or folds than {member_dirs[0]}")
    return rows


def apply_ensemble(members, name, annotation_file, output):
    """`apply_models` for an ensemble (`members`: crossfit experiment dirs trained on the same
    data with different seeds): every (id, region) gets the mean score of the members, each
    member scoring it with its own model that has not seen the gene. The folds are the data's, so
    every member routes a variant to the same model. A member's score of the same variant set is
    reused if it is cached next to the member as the output is next to the ensemble
    (<member>/<output's parent dir>/<output's name>, e.g. benchmark_scores/clinvar.parquet) and
    is newer than the member's checkpoints."""
    members = [Path(m) for m in members]
    rows = ensemble_rows([m / name for m in members])
    total = None
    for member in members:
        ckpts = list((member / name).glob("*/best_model.ckpt"))
        cached = member / output.parent.name / output.name
        if cached.exists() and ckpts and cached.stat().st_mtime > max(c.stat().st_mtime for c in ckpts):
            logger.info("%s: cached %s", member.name, cached)
            scores = pl.read_parquet(cached)
        else:
            part = output.with_name(f".{output.stem}_{member.name}.parquet")
            scores = apply_models(member / name, annotation_file, part, rows=rows)
            part.unlink()
        if total is None:
            total = scores
            continue
        total = total.join(
            scores.select("id", "region", "score", "model"), on=["id", "region"], how="inner",
            validate="1:1", nulls_equal=True, suffix="_member",
        )
        assert total.height == scores.height and (total["model"] == total["model_member"]).all(), (
            f"{member}: scores other variants, or routes them to other models"
        )
        total = total.with_columns(score=pl.col("score") + pl.col("score_member")).drop("score_member", "model_member")
    total = total.with_columns(score=(pl.col("score") / len(members)).cast(pl.Float32))
    total.write_parquet(output)
    logger.info("Wrote %s: %d variants, mean of %d members", output, total.height, len(members))
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_DIR / "configs" / "genebass_sumstats.yaml",
        help="config yaml, relative to the current directory "
        "(default: configs/genebass_sumstats.yaml in the repo); with --apply only its "
        "`ensemble_of` is read",
    )
    parser.add_argument("--exp-dir", type=Path, required=True)
    parser.add_argument("--name", default="crossfit", help="subdirectory of --exp-dir")
    parser.add_argument(
        "--train",
        default=None,
        help="model to train: fold0..fold{n-1} or full, or its index in that list (the slurm array task id)",
    )
    parser.add_argument("--score", action="store_true", help="score the training variants, once all are trained")
    parser.add_argument(
        "--apply",
        type=Path,
        default=None,
        help="annotation parquet (id, region, raw annotations) to score, each variant "
        "with a model that has not seen it; needs --output",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--min-epochs", type=int, default=None)
    args = parser.parse_args()
    if sum([args.train is not None, args.score, args.apply is not None]) != 1:
        parser.error("give exactly one of --train, --score and --apply")
    if (args.apply is None) != (args.output is None):
        parser.error("--apply and --output go together")

    config = load_config(args.config, args.max_epochs, args.min_epochs)
    if config.get("ensemble_of") and args.apply is None:
        parser.error("an ensemble experiment (ensemble_of) has no models of its own: only --apply")
    out_dir = args.exp_dir / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.score:
        score(config, out_dir)
    elif args.apply is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if config.get("ensemble_of"):
            apply_ensemble(config["ensemble_of"], args.name, args.apply, args.output)
        else:
            apply_models(out_dir, args.apply, args.output)
    else:
        name = args.train
        if name.isdigit():
            df, _ = load_training_table(config["training_table"])
            name = model_names(n_folds_of(df))[int(name)]
        train(copy.deepcopy(config), out_dir, name)


if __name__ == "__main__":
    main()
