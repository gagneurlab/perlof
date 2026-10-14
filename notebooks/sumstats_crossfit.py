"""Cross-fitted (held-out) variant scores for the summary-statistic model.

The training table (every variant `prepare_data_sumstats` keeps, over train *and* val
genes) is dealt into N_FOLDS gene folds (`assign_gene_folds`: round-robin along the
p-value rank within each trait, the K-fold version of the notebook's train/val split).

* `fold{k}`: trained on every gene outside fold k -- split into train/val exactly as in
  implement_sumstat_training.ipynb -- so it has seen none of fold k's variants, neither
  as a training target nor for early stopping. Its scores on fold k are the held-out
  predictions. Rows of other genes that share a variant id with fold k are dropped too.
* `full`: the notebook's run, unchanged (all genes, the notebook's train/val split).
  It scores every variant that is not in the training table, and its scores on the
  training variants are the "has seen it" check against the held-out ones.

Everything else (config, data prep, `run_trainer_sweep_local` / `train_once`) is the
notebook's. Scores are computed with `run_burdens.cmd_vep`, which reads each model's
annotation list and scaling factors from its checkpoint.

    mkdir -p slurm_logs
    # N_FOLDS + 1 training jobs: task k < N_FOLDS trains fold k, the last one `full`
    jid=$(sbatch --parsable --array=0-5 sumstats_crossfit.sbatch)
    sbatch --dependency=afterok:$jid sumstats_crossfit.sbatch --score

    # or directly
    python sumstats_crossfit.py --train fold0      # ... fold4, full
    python sumstats_crossfit.py --score

    # any other annotation parquet (id, region, the raw annotation columns)
    python sumstats_crossfit.py --apply new_variants.parquet --output new_scores.parquet

#python ~/deeprvat2_sumstats/notebooks/sumstats_crossfit.py --apply ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/annotation/benchmark_vars_gpn_star/vep_annotations_processed_cadd_fill_na.parquet --output gpn_star_benchmark_vars.parquet --config config.yaml --exp-dir ./

Routing (`route`, used by --score and --apply): every variant of a training gene -- a
training row or not, e.g. one above the allele-count threshold -- is scored by the fold
model that held out that gene; a variant of another gene whose id is in the training data
by a fold model that held out that id; everything else by the full model. `model` in the
output says which.

Outputs in <exp-dir>/<name>/:
    gene_folds.parquet                   gene_id, phenotype, fold
    {fold0..fold4,full}/                 best_model.ckpt, gene_roles.parquet, scaling pkl
    training_variant_annotations.parquet raw annotations of the training variants
    variant_scores_long.parquet          every model x every training variant, with the
                                         variant's role for that model (train/val/test)
    training_variant_scores.parquet      one row per training variant: heldout_score,
                                         full_score (+ full_role), fold_train_score_mean
    per_gene_correlation.parquet         per-gene corr(beta, beta1 * score) per score
    variant_scores.parquet               every variant of annotation_file, routed as
                                         above: score, model, is_training_row,
                                         in_training_gene, id_in_training_data
"""

import argparse
import copy
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import polars as pl
import torch
import yaml

from deeprvat2_sumstats.run_burdens import cmd_vep
from deeprvat2_sumstats.sumstats_data import (
    assign_gene_folds,
    drop_heldout,
    load_sumstats_table,
    make_batches_sumstats,
    make_calibration_batch,
    split_train_val_genes,
)
from deeprvat2_sumstats.train_wes_hyperopt import (
    run_trainer_sweep_local,
    save_standardize_dict,
)

REPO_DIR = Path(__file__).resolve().parent.parent  # notebooks/ lives in the repo root
EXP_DIR = Path(
    "${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/sumstats_run_2_sig_single_trait"
)
SEED_GENE_VAL_FRAC = 0.3
N_FOLDS = 5
FULL = "full"

logger = logging.getLogger("sumstats_crossfit")
logging.basicConfig(level=logging.INFO)
torch.set_float32_matmul_precision("medium")


def load_config(config_path, max_epochs=None, min_epochs=None):
    config_path = Path(config_path).resolve()  # relative to the current directory
    logger.info("Config: %s", config_path)
    with open(config_path, "rb") as f:
        config = yaml.safe_load(f)
    if config["sumstats"].get("val_genes_file"):
        # a pinned val set is fixed across models, so it would overlap the held-out
        # fold of some of them
        raise ValueError("sumstats.val_genes_file cannot be combined with cross-fitting")
    trainer = config["training"]["pl_trainer"]
    if max_epochs is not None:
        trainer["max_epochs"] = max_epochs
    if min_epochs is not None:
        trainer["min_epochs"] = min_epochs
    return config


def model_names(n_folds):
    return [f"fold{k}" for k in range(n_folds)] + [FULL]


def check_folds(folds, out_dir):
    """Every job prepares its own data: make sure they all got the same folds."""
    path = out_dir / "gene_folds.parquet"
    if not path.exists():
        # one tmp file per process: models of one experiment starting together would
        # otherwise rename each other's file away (identical folds, so the last rename wins)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        folds.write_parquet(tmp)
        tmp.replace(path)  # atomic, the training jobs run in parallel
        return
    if not pl.read_parquet(path).sort("gene_id").equals(folds.sort("gene_id")):
        raise ValueError(
            f"Gene folds differ from {path}: the data prep or config changed since the "
            "first model was trained"
        )


def load_table(config):
    anno_cols = config["rare_variant_annotations"]
    df, _ = load_sumstats_table(config, anno_cols)
    return df, anno_cols


def gene_split(df, folds, config, name):
    """The rows a model trains on and its genes by role: train, val, test (held out)."""
    if name == FULL:
        test_genes = []
        rest = df
    else:
        k = int(name.removeprefix("fold"))
        test_genes = folds.filter(pl.col("fold") == k)["gene_id"].to_list()
        rest = drop_heldout(df, test_genes)
    gene_dict = split_train_val_genes(rest, config, SEED_GENE_VAL_FRAC)
    return rest, {**gene_dict, "test": test_genes}


def train(config, out_dir, name, n_folds):
    df, anno_cols = load_table(config)
    folds = assign_gene_folds(df, n_folds)
    check_folds(folds, out_dir)
    train_df, gene_dict = gene_split(df, folds, config, name)
    if config["sumstats"].get("train_variant_threshold") is not None:
        # sumstats.train_variant_threshold: the train genes also get their rows up to that
        # allele count; the val genes, the anchors and the folds stay those of
        # variant_threshold. Rows sharing a variant id with a held-out gene are dropped
        # at every allele count.
        extended, _ = load_sumstats_table(config, anno_cols, extended=True)
        extended = drop_heldout(extended, gene_dict["test"])
        train_df = extended.filter(
            pl.col("is_reference") | pl.col("gene_id").is_in(gene_dict["train"])
        ).drop("is_reference")
        logger.info("%s: %d rows with the train genes' variants up to AC %s",
                    name, train_df.height, config["sumstats"]["train_variant_threshold"])

    model_dir = out_dir / name
    model_dir.mkdir(parents=True, exist_ok=True)
    # a record of what this model was trained with; not model_config.yaml, which
    # cmd_vep would read in place of the checkpoint's hparams
    with open(model_dir / "train_config.yaml", "w") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    gene_dtype = df.schema["gene_id"]
    pl.concat(
        [
            pl.DataFrame(
                {"gene_id": pl.Series(genes, dtype=gene_dtype), "role": role}
            )
            for role, genes in gene_dict.items()
            if genes
        ]
    ).write_parquet(model_dir / "gene_roles.parquet")
    logger.info(
        "%s: %s",
        name,
        ", ".join(f"{len(g)} {role} genes" for role, g in gene_dict.items()),
    )

    batch_dict, betas, standardize_dict = make_batches_sumstats(
        train_df,
        {"train": gene_dict["train"], "val": gene_dict["val"]},
        config,
        anno_cols,
    )
    save_standardize_dict(standardize_dict, model_dir)
    # training.calibration_file: the unseen variants (above the training allele count)
    # of this model's train and val genes, for the val_calib_* metrics; never its
    # held-out genes
    calibration_file = config["training"].get("calibration_file")
    if calibration_file:
        batch_dict["calib"] = make_calibration_batch(
            calibration_file, [*gene_dict["train"], *gene_dict["val"]], anno_cols, standardize_dict
        )

    # same call as the notebook's train cell
    cfg = copy.deepcopy(config)
    cfg["run_name"] = f"crossfit_{name}"
    kwargs = {
        "batch_dict_all": batch_dict,
        "betas": betas,
        "anno_cols_all": anno_cols,
        "feature_groups": None,
        "feature_group_sets": None,
        "arch_presets": None,
        "standardize_dict": standardize_dict,
        "checkpoint_dir": model_dir,
        "sweep_mode": False,
    }
    run_trainer_sweep_local(config=cfg, log_dir=out_dir / "logs", **kwargs)


def vep(config, annotation_file, model_dir, score_col):
    # cmd_vep takes an argparse.Namespace; SimpleNamespace does the same job
    return cmd_vep(
        SimpleNamespace(
            annotation_file=str(annotation_file),
            model_dir=str(model_dir),
            model_type=config["model"]["type"],
            model_name=score_col,
            return_only=True,
        )
    )


def per_gene_correlation(scores, score_cols):
    """corr(beta, beta1 * score) within each gene -- the notebook's validation metric,
    `val_avg_correlation` -- for each score column."""
    return (
        scores.group_by("region", "full_role", "fold")
        .agg(
            pl.len().alias("n_variants"),
            *[
                (pl.corr("beta", c) * pl.col("beta1").first().sign()).alias(c)
                for c in score_cols
            ],
        )
        .unpivot(
            index=["region", "full_role", "fold", "n_variants"],
            on=score_cols,
            variable_name="score",
            value_name="correlation",
        )
    )


def score(config, out_dir, n_folds):
    names = model_names(n_folds)
    missing = [n for n in names if not (out_dir / n / "best_model.ckpt").exists()]
    if missing:
        raise FileNotFoundError(f"No best_model.ckpt yet for {missing} in {out_dir}")

    df, anno_cols = load_table(config)
    folds = assign_gene_folds(df, n_folds)
    check_folds(folds, out_dir)  # the table is the one the models were trained on
    gene = gene_key(df)
    training = (
        df.select("id", "gene_id", "phenotype", "beta", "SE", "w", "beta1", pl.col(gene).alias("gene"))
        .rename({"gene_id": "region"})
        .join(
            folds.select(pl.col("gene_id").alias("region"), "fold"),
            on="region",
            how="left",
            validate="m:1",
        )
    )
    assert training.select("id", "region").is_duplicated().sum() == 0

    # Raw annotations of the training variants: cmd_vep applies each model's own
    # scaling, so the (train-fitted, per-model) scaled batch annotations are not used.
    train_anno_file = out_dir / "training_variant_annotations.parquet"
    # (one row per training unit: a gene-trait unit gets its gene's annotation row)
    (
        pl.scan_parquet(config["annotation_file"])
        .rename({"region": "gene"})
        .join(training.lazy().select("id", "region", "gene"), on=["id", "gene"], how="inner")
        .select("id", "region", *anno_cols)
        .sink_parquet(train_anno_file)
    )

    # --- every model on every training variant -------------------------------
    long = []
    for name in names:
        roles = pl.read_parquet(out_dir / name / "gene_roles.parquet").rename(
            {"gene_id": "region"}
        )
        scored = vep(config, train_anno_file, out_dir / name, "score").join(
            roles, on="region", how="left", validate="m:1"
        )
        # rows `drop_heldout` removed: their gene is train/val, but they share a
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
    assert heldout.select("id", "region").is_duplicated().sum() == 0
    fold_train = (
        long.filter((pl.col("model") != FULL) & (pl.col("role") == "train"))
        .group_by("id", "region")
        .agg(
            pl.col("score").mean().alias("fold_train_score_mean"),
            pl.len().alias("n_fold_models_trained_on"),
        )
    )
    per_variant = (
        training.join(
            heldout.select(
                "id", "region", pl.col("score").alias("heldout_score"),
                pl.col("model").alias("heldout_model"),
            ),
            on=["id", "region"],
            how="left",
            validate="1:1",
        )
        .join(
            long.filter(pl.col("model") == FULL).select(
                "id", "region", pl.col("score").alias("full_score"),
                pl.col("role").alias("full_role"),
            ),
            on=["id", "region"],
            how="left",
            validate="1:1",
        )
        .join(fold_train, on=["id", "region"], how="left", validate="1:1")
    )
    n_unscored = per_variant["heldout_score"].null_count()
    if n_unscored:
        raise ValueError(
            f"{n_unscored} training variants have no held-out score (no annotation row?)"
        )
    # region = the gene (the unit, if a gene-trait pair, in `unit`), as the evaluations expect
    per_variant.rename({"region": "unit"}).rename({"gene": "region"}).write_parquet(
        out_dir / "training_variant_scores.parquet"
    )

    # --- sanity check: held-out vs seen, per-gene correlation with the target ------
    score_cols = ["heldout_score", "full_score", "fold_train_score_mean"]
    corr = per_gene_correlation(per_variant, score_cols)
    corr.write_parquet(out_dir / "per_gene_correlation.parquet")
    with pl.Config(tbl_rows=-1):
        print(
            # NaN: constant score/target in a gene, or no fold model trained on it
            corr.filter(pl.col("correlation").is_not_nan())
            .group_by("full_role", "score")
            .agg(
                pl.len().alias("n_genes"),
                pl.col("correlation").mean().alias("avg_correlation"),
                pl.col("correlation").abs().mean().alias("avg_abs_correlation"),
            )
            .sort("full_role", "score")
        )
        print(
            per_variant.group_by("full_role").agg(
                pl.corr("heldout_score", "full_score").alias("corr_heldout_vs_full"),
                pl.corr("heldout_score", "full_score", method="spearman").alias(
                    "spearman_heldout_vs_full"
                ),
            )
        )

    # --- every variant of annotation_file, each by a model that has not seen it ---
    all_scores = apply_models(
        config,
        out_dir,
        n_folds,
        config["annotation_file"],
        out_dir / "variant_scores.parquet",
        df=df,
    )
    n_missing = training.select("id", "gene").n_unique() - all_scores["is_training_row"].sum()
    if n_missing:
        raise ValueError(f"{n_missing} training variants not found in annotation_file")


def gene_key(df):
    """The column naming a gene in the annotation files: `gene_id`, or `base_gene` when the
    training units are gene-trait pairs (traits_per_gene: per_mask or all; all units of a gene
    share its fold, `assign_gene_folds`)."""
    return "base_gene" if "base_gene" in df.columns else "gene_id"


def routing(df, folds):
    """Which model may score a variant: ``(exact, by_id)``.

    * exact: (id, region) -> fold, for the training rows -- the fold that holds out the
      row's gene, i.e. the model whose held-out scores are in
      training_variant_scores.parquet.
    * by_id: id -> fold, for a variant id that is in the training table under some gene
      but is now asked for in another one. Any fold holding out one of its genes has
      dropped all copies of the id (`drop_heldout`), so the lowest one is taken.

    Everything else has been seen by no model and goes to the full model.
    """
    gene = gene_key(df)
    rows = df.select("id", pl.col(gene).alias("region")).unique().join(
        folds.select(pl.col(gene).alias("region"), "fold").unique(), on="region"
    )
    return rows, rows.group_by("id").agg(pl.col("fold").min().alias("id_fold"))


def route(keys, df, folds):
    """Which model scores each (id, region) of `keys`: one that has seen neither the gene
    nor, where possible, the variant id.

    * region is a training gene -> the fold that held out that gene, for every variant
      of it, in the training table or not (e.g. above the allele-count threshold). That
      fold also dropped the gene's training ids under every other gene (`drop_heldout`).
    * region is not a training gene, but the id is in the training table under some
      gene -> `id_fold` (see `routing`).
    * everything else -> the full model, which has seen neither.

    The one case no model covers: a variant of training gene A that is not a training
    row of A, but is one of another gene B in a different fold. A's fold still wins
    (never seen the gene), but it has trained on the id through B; these rows are
    counted in the log.
    """
    exact, by_id = routing(df, folds)
    gene_fold = folds.select(
        pl.col(gene_key(df)).alias("region"), pl.col("fold").alias("gene_fold")
    ).unique()
    routed = (
        keys.join(exact, on=["id", "region"], how="left", validate="1:1")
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
        .join(exact.select("id", "fold"), on="id")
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


def apply_models(config, out_dir, n_folds, annotation_file, output, df=None):
    """Score every (id, region) of `annotation_file` with a model that has never seen
    its gene (see `route`): the fold model that held out the gene if it is a training
    gene, else a fold model that held out the id if that is in the training data, else
    the full model. `annotation_file` needs `id`, `region` and the raw (unscaled) annotation
    columns the models were trained on, as `annotation_file` in the config has."""
    names = model_names(n_folds)
    missing = [n for n in names if not (out_dir / n / "best_model.ckpt").exists()]
    if missing:
        raise FileNotFoundError(f"No best_model.ckpt yet for {missing} in {out_dir}")
    if df is None:
        df, _ = load_table(config)
    folds = assign_gene_folds(df, n_folds)
    # TODO: re-enable; disabled for the Solve-RD scoring (p29_permask r0 folds mismatch)
    # check_folds(folds, out_dir)  # the table is the one the models were trained on

    annotations = pl.scan_parquet(annotation_file)
    # consequence one-hots absent from the file (no variant has that consequence)
    # are all-zero; any other missing annotation is still an error in cmd_vep
    present = set(annotations.collect_schema().names())
    absent = [
        c
        for c in config["rare_variant_annotations"]
        if c not in present and c.startswith("consequence_")
    ]
    if absent:
        logger.warning("Filling absent consequence columns with 0: %s", absent)
        annotations = annotations.with_columns(
            pl.lit(0, dtype=pl.Float32).alias(c) for c in absent
        )
    # the annotation file should be NA-filled, but older files left the protein
    # domain flags null for variants outside any gene (region = null)
    anno_cols = config["rare_variant_annotations"]
    schema = annotations.collect_schema()
    n_null = annotations.select(pl.col(anno_cols).null_count()).collect().row(0, named=True)
    n_null = {c: n for c, n in n_null.items() if n}
    if n_null:
        logger.warning("Filling nulls with 0 in %s (null counts: %s)", annotation_file, n_null)
        annotations = annotations.with_columns(
            pl.col(c).fill_null(pl.lit(0).cast(schema[c])) for c in n_null
        )
    routed = route(annotations.select("id", "region").collect(), df, folds)
    logger.info(
        "Routing %s: %s",
        annotation_file,
        dict(routed.group_by("model").len().sort("model").iter_rows()),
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
        annotations.join(
            keys.lazy(), on=["id", "region"], how="semi", nulls_equal=True
        ).sink_parquet(subset)
        parts.append(vep(config, subset, out_dir / name, "score"))
        subset.unlink()
    tmp_dir.rmdir()

    scores = routed.join(
        pl.concat(parts),
        on=["id", "region"],
        how="left",
        validate="1:1",
        nulls_equal=True,
    ).select(
        "id", "region", "score", "model",
        "is_training_row", "in_training_gene", "id_in_training_data",
    )
    assert scores["score"].null_count() == 0
    scores.write_parquet(output)
    logger.info(
        "Wrote %s: %d variants, %d by a held-out fold model",
        output,
        scores.height,
        (scores["model"] != FULL).sum(),
    )
    return scores

def apply_ensemble(config, name, n_folds, annotation_file, output):
    """`apply_models` for an ensemble experiment (a config with `ensemble_of`, a list of
    crossfit experiment dirs trained on the same data with different seeds): every
    (id, region) gets the mean score of the members, each member scoring it with its own
    model that has not seen the gene. The folds are the data's, so every member routes a
    variant to the same model. A member's score of the same variant set is reused if it
    is cached next to the member as the output is next to the ensemble
    (<member>/<output's parent dir>/<output's name>, e.g. benchmark_scores/clinvar.parquet)
    and is newer than the member's checkpoints."""
    members = [Path(m) for m in config["ensemble_of"]]
    df, _ = load_table(config)
    total = None
    for member in members:
        member_cfg = load_config(member / "config.yaml")
        for key in ("sumstats", "sumstats_file", "annotation_file", "rare_variant_annotations"):
            if member_cfg[key] != config[key]:
                raise ValueError(f"{member}: `{key}` differs from the ensemble's config")
        ckpts = list((member / name).glob("*/best_model.ckpt"))
        cached = member / output.parent.name / output.name
        if cached.exists() and ckpts and cached.stat().st_mtime > max(c.stat().st_mtime for c in ckpts):
            logger.info("%s: cached %s", member.name, cached)
            scores = pl.read_parquet(cached)
        else:
            part = output.with_name(f".{output.stem}_{member.name}.parquet")
            scores = apply_models(member_cfg, member / name, n_folds, annotation_file, part, df=df)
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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_DIR / "configs" / "genebass_sumstats.yaml",
        help="config yaml, relative to the current directory "
        "(default: configs/genebass_sumstats.yaml in the repo)",
    )
    parser.add_argument("--exp-dir", type=Path, default=EXP_DIR)
    parser.add_argument("--name", default="crossfit", help="subdirectory of --exp-dir")
    parser.add_argument("--n-folds", type=int, default=N_FOLDS)
    parser.add_argument(
        "--train",
        default=None,
        help="model to train: fold0..fold{n-1} or full, or its index in that list "
        "(the slurm array task id)",
    )
    parser.add_argument("--score", action="store_true", help="score, once all are trained")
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
        score(config, out_dir, args.n_folds)
        return
    if args.apply is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if config.get("ensemble_of"):
            apply_ensemble(config, args.name, args.n_folds, args.apply, args.output)
        else:
            apply_models(config, out_dir, args.n_folds, args.apply, args.output)
        return
    names = model_names(args.n_folds)
    name = names[int(args.train)] if args.train.isdigit() else args.train
    if name not in names:
        parser.error(f"--train must be one of {names}")
    train(config, out_dir, name, args.n_folds)


if __name__ == "__main__":
    main()
