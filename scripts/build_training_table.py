"""Build PERLoF's training table from the Genebass summary statistics.

    python scripts/build_training_table.py --output training_table.parquet
    python scripts/build_training_table.py --recipe configs/training_table.yaml --output ...

The recipe (configs/training_table.yaml) names the three inputs and the filters; see there for what
the rows are. The output is the one data file training needs (`training_table` in
configs/genebass_sumstats.yaml): one row per (variant, gene-trait unit) with

    id, region          the variant and its gene
    unit                the gene-trait unit, "<gene>|<phenocode>"
    phenotype, Pvalue   the unit's trait and burden P (they order the folds and the val split)
    beta, SE, w         the variant's effect and its SE in trait SDs, w = 1 / SE^2
    beta1               the unit's pLoF anchor, the IVW mean beta of its LOFTEE HC variants
    fold                the gene's cross-fitting fold (all units of a gene share it)
    <annotations>       the model's inputs, raw (unscaled), in the recipe's order
"""

import argparse
import logging
from pathlib import Path

import polars as pl
import yaml

REPO = Path(__file__).resolve().parents[1]
# columns of the inputs
PHENO, TARGET, SE, AC, GENE_P, PLOF = "phenocode", "mean_pheno_value", "SE", "AC_proxy", "Pvalue_Burden", "loftee_hc"

logger = logging.getLogger("build_training_table")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")


def trait_scale(df):
    """Residual SD per trait, s_t = sqrt(median_k(AC_proxy_k * SE_k^2)).

    `AC_proxy * SE^2` is constant within a trait to well under a percent, so this is a robust
    estimate of the trait's residual variance under the SAIGE null model. Dividing beta and SE by
    it makes every trait's loss term dimensionless, so traits with a large residual variance don't
    dominate.
    """
    return (
        df.with_columns((pl.col(AC) * pl.col("SE") ** 2).alias("resid_var"))
        .group_by("phenotype")
        .agg(pl.col("resid_var").median().sqrt().alias("trait_sd"))
    )


def units_per_mask(candidates, recipe):
    """(gene_id, phenotype) pairs: per gene the most significant trait of each mask in
    `recipe["masks"]` (the gene-trait association table `mask_pairs_file`; burden P <=
    gene_pval_threshold), so a gene can enter once with the trait its pLoF burden found and once
    with the one its missense burden found. A gene significant for none of the masks keeps its one
    most significant trait."""
    best = candidates.sort("Pvalue", "phenotype").unique(subset=["gene_id"], keep="first", maintain_order=True)
    masks = (
        pl.scan_parquet(recipe["mask_pairs_file"])
        .filter(pl.col("annotation").is_in(recipe["masks"]))
        .group_by("region", "phenocode", "annotation")
        .agg(pl.col(GENE_P).min().alias("mask_p"))
        .filter(pl.col("mask_p") <= recipe["gene_pval_threshold"])
        .rename({"region": "gene_id", "phenocode": "phenotype"})
        .collect()
    )
    masks = masks.with_columns(
        pl.col("gene_id").cast(candidates.schema["gene_id"]),
        pl.col("phenotype").cast(candidates.schema["phenotype"]),
    )
    per_mask = (
        candidates.join(masks, on=["gene_id", "phenotype"], how="inner")
        .sort("mask_p", "phenotype")
        .unique(subset=["gene_id", "annotation"], keep="first", maintain_order=True)
        .select("gene_id", "phenotype", "Pvalue")
    )
    rest = best.join(per_mask, on="gene_id", how="anti")
    return pl.concat([per_mask, rest]).unique(["gene_id", "phenotype"]).select("gene_id", "phenotype")


def assign_folds(df, n_folds):
    """(region, fold): within each trait, genes are ranked by the burden P of their most
    significant unit and gene k of the ranking goes to fold k mod n_folds, so every fold spans the
    whole significance range of every trait. Deterministic: the gene id breaks ties."""
    genes = (
        df.select("unit", "phenotype", "Pvalue", "region")
        .unique()
        .sort("Pvalue", "phenotype", "unit")
        .unique("region", keep="first", maintain_order=True)
        .select("region", "phenotype", "Pvalue")
    )
    return (
        genes.sort("phenotype", "Pvalue", "region")
        .with_columns(fold=(pl.int_range(pl.len()).over("phenotype") % n_folds).cast(pl.Int32))
        .select("region", "fold")
    )


def build(recipe):
    annotations = list(recipe["annotations"])
    keep = list(dict.fromkeys(["id", "region", PHENO, TARGET, SE, AC, GENE_P, PLOF, *annotations]))
    df = (
        pl.scan_parquet(recipe["sumstats_file"])
        .join(pl.scan_parquet(recipe["annotation_file"]), on=["id", "region"], how="inner")
        .select(keep)
        .filter(
            (pl.col(GENE_P) <= recipe["gene_pval_threshold"])
            & (pl.col(AC).round() <= recipe["max_allele_count"])
            & (pl.col(SE) > 0)
            & pl.col(TARGET).is_not_null()
            & pl.col(TARGET).is_finite()
        )
        .collect()
        .rename({TARGET: "beta", "region": "gene_id", PHENO: "phenotype", GENE_P: "Pvalue"})
    )
    logger.info("%d rows of %d genes pass the variant and gene filters", df.height, df["gene_id"].n_unique())
    scales = trait_scale(df)

    # --- gene-trait units ----------------------------------------------------
    candidates = df.select("gene_id", "phenotype", "Pvalue").unique(maintain_order=True)
    df = df.join(units_per_mask(candidates, recipe), on=["gene_id", "phenotype"], how="semi")
    df = df.with_columns(
        region=pl.col("gene_id"), unit=pl.col("gene_id") + "|" + pl.col("phenotype").cast(pl.String)
    ).filter(~pl.col("unit").is_in(list(recipe["units_to_exclude"])))

    # --- per-trait scale, inverse-variance weights ---------------------------
    df = df.join(scales, on="phenotype", how="left").with_columns(
        beta=pl.col("beta") / pl.col("trait_sd"), SE=pl.col("SE") / pl.col("trait_sd")
    )
    df = df.with_columns(w=1.0 / pl.col("SE") ** 2)

    # --- the pLoF anchor beta1 of each unit ----------------------------------
    anchor = (
        df.filter(pl.col(PLOF) == 1)
        .group_by("unit")
        .agg(((pl.col("w") * pl.col("beta")).sum() / pl.col("w").sum()).alias("beta1"), pl.len().alias("n_plof"))
        .filter((pl.col("n_plof") >= recipe["min_plof_variants"]) & (pl.col("beta1").abs() >= recipe["min_abs_beta1"]))
    )
    df = df.join(anchor.select("unit", "beta1"), on="unit", how="inner")

    # --- units with too few variants carry no within-unit signal -------------
    n = df.group_by("unit").len()
    df = df.join(n.filter(pl.col("len") >= recipe["min_variants_per_gene"]).select("unit"), on="unit", how="semi")

    df = df.join(assign_folds(df, recipe["n_folds"]), on="region", how="left", validate="m:1")
    df = df.select("id", "region", "unit", "phenotype", "Pvalue", "beta", "SE", "w", "beta1", "fold", *annotations)
    df = df.sort("region", "unit", "id")
    logger.info(
        "Training table: %d rows, %d variants, %d units of %d genes over %d traits",
        df.height, df["id"].n_unique(), df["unit"].n_unique(), df["region"].n_unique(), df["phenotype"].n_unique(),
    )
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--recipe", type=Path, default=REPO / "configs" / "training_table.yaml")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with open(args.recipe) as f:
        recipe = yaml.safe_load(f)
    build(recipe).write_parquet(args.output)
    logger.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
