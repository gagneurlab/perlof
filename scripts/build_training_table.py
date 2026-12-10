"""Build PERLoF's training table from the Genebass summary statistics.

    python scripts/build_training_table.py                         # configs/genebass_sumstats.yaml
    python scripts/build_training_table.py --config EXP/config.yaml [--output ...]

The `data` section of the config names the three inputs and the filters; see
configs/genebass_sumstats.yaml for what the rows are. The output (default: the config's
`training_table`) is the one data file training needs: one row per (variant, gene-trait unit) with

    id, region          the variant and its gene
    unit                the gene-trait unit, "<gene>|<phenocode>"
    phenotype, Pvalue   the unit's trait and burden P (they order the folds and the val split)
    beta, SE, w         the variant's effect and its SE in trait SDs, w = 1 / SE^2
    beta1               the unit's pLoF anchor, the IVW mean beta of its anchor variants: those with
                        any of `data.anchor_columns` 1 (default: loftee_hc, the LOFTEE HC calls)
    fold                the gene's cross-fitting fold (all units of a gene share it)
    <annotations>       the model's inputs, raw (unscaled), in the order of `data.annotations`

and the `data` section in its parquet metadata (perlof.sumstats_data.table_recipe), which training
checks against its config. An existing output is left alone if it records the same `data`, given
that metadata if it has none and the same rows (a table built before the metadata), and otherwise
only replaced with --overwrite.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal
import yaml

from perlof.models.perlof import ANCHOR_COLUMNS
from perlof.paths import expand
from perlof.sumstats_data import RECIPE_KEY, table_recipe

REPO = Path(__file__).resolve().parents[1]
# columns of the inputs
PHENO, TARGET, SE, AC, GENE_P = "phenocode", "mean_pheno_value", "SE", "AC_proxy", "Pvalue_Burden"
# the burden mask of the pLoF variants in `masks`; a unit significant for it alone is pLoF-only
PLOF_MASK = "pLoF"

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


def significant_masks(recipe):
    """(gene_id, phenotype, annotation, mask_p): the gene-trait pairs significant for a mask of
    `recipe["masks"]` (burden P <= gene_pval_threshold in mask_pairs_file), one row per mask."""
    return (
        pl.scan_parquet(recipe["mask_pairs_file"])
        .filter(pl.col("annotation").is_in(recipe["masks"]))
        .group_by("region", "phenocode", "annotation")
        .agg(pl.col(GENE_P).min().alias("mask_p"))
        .filter(pl.col("mask_p") <= recipe["gene_pval_threshold"])
        .rename({"region": "gene_id", "phenocode": "phenotype"})
        .collect()
    )


def balanced_units(units, recipe):
    """The units of `units` (a list of "<gene>|<phenocode>") left after `recipe["balance_plof_only"]`
    ({"seed": ...}): the pLoF-only units (significant for PLOF_MASK alone) and the units significant
    for another mask of `masks` are subsampled, the larger group to the size of the smaller, with
    the seed. The other units, which `units_per_mask` takes for a gene significant for no mask of
    `masks` (its most significant trait, e.g. by the combined pLoF|missense|LC mask), are kept."""
    masks = significant_masks(recipe).with_columns(
        unit=pl.col("gene_id").cast(pl.String) + "|" + pl.col("phenotype").cast(pl.String)
    )
    other = set(masks.filter(pl.col("annotation") != PLOF_MASK)["unit"])
    plof = set(masks.filter(pl.col("annotation") == PLOF_MASK)["unit"]) - other
    groups = [sorted(set(units) & plof), sorted(set(units) & other)]
    n = min(len(g) for g in groups)
    rng = np.random.default_rng(recipe["balance_plof_only"]["seed"])
    dropped = {u for g in groups for u in g} - {u for g in groups for u in rng.choice(g, n, replace=False)}
    logger.info(
        "balance_plof_only: %d pLoF-only and %d units significant for another mask, %d of each kept",
        len(groups[0]), len(groups[1]), n,
    )
    return [u for u in units if u not in dropped]


def units_per_mask(candidates, recipe):
    """(gene_id, phenotype) pairs: per gene the most significant trait of each mask in
    `recipe["masks"]` (the gene-trait association table `mask_pairs_file`; burden P <=
    gene_pval_threshold), so a gene can enter once with the trait its pLoF burden found and once
    with the one its missense burden found. A gene significant for none of the masks keeps its one
    most significant trait."""
    best = candidates.sort("Pvalue", "phenotype").unique(subset=["gene_id"], keep="first", maintain_order=True)
    masks = significant_masks(recipe).with_columns(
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


def anchor_z(recipe, anchor_columns):
    """(unit, z_plof): per gene-trait unit, the IVW mean effect of its anchor variants with an AC
    (AC_proxy rounded) in `recipe["z_plof_allele_counts"]` ([low, high]) over its SE. Neither the
    per-trait scale nor the sign of the effect changes |z|. A unit without such a variant has none."""
    low, high = recipe["z_plof_allele_counts"]
    w = 1.0 / pl.col(SE) ** 2
    return (
        pl.scan_parquet(recipe["sumstats_file"])
        .join(pl.scan_parquet(recipe["annotation_file"]).select("id", "region", *anchor_columns), on=["id", "region"], how="inner")
        .filter(
            (pl.col(GENE_P) <= recipe["gene_pval_threshold"])
            & pl.col(AC).round().is_between(low, high)
            & (pl.col(SE) > 0)
            & pl.col(TARGET).is_finite()
            & pl.any_horizontal(pl.col(c) == 1 for c in anchor_columns)
        )
        .group_by(pl.col("region") + "|" + pl.col(PHENO).cast(pl.String))
        .agg(((w * pl.col(TARGET)).sum() / w.sum().sqrt()).alias("z_plof"))
        .rename({"region": "unit"})
        .collect()
    )


def build(recipe, units=units_per_mask):
    # units: (candidates, recipe) -> the (gene_id, phenotype) units; another rule than units_per_mask
    # gives the table of other units under the same filters (analysis/variant_effects/variant_effects_data.ipynb)
    annotations = list(recipe["annotations"])
    anchor_columns = list(recipe.get("anchor_columns", ANCHOR_COLUMNS))
    keep = list(dict.fromkeys(["id", "region", PHENO, TARGET, SE, AC, GENE_P, *anchor_columns, *annotations]))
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
    df = df.join(units(candidates, recipe), on=["gene_id", "phenotype"], how="semi")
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
        df.filter(pl.any_horizontal(pl.col(c) == 1 for c in anchor_columns))
        .group_by("unit")
        .agg(((pl.col("w") * pl.col("beta")).sum() / pl.col("w").sum()).alias("beta1"), pl.len().alias("n_plof"))
        .filter((pl.col("n_plof") >= recipe["min_plof_variants"]) & (pl.col("beta1").abs() >= recipe["min_abs_beta1"]))
    )
    df = df.join(anchor.select("unit", "beta1"), on="unit", how="inner")
    # only units with a precise anchor effect, from their variants of higher AC (not trained on)
    if recipe.get("min_abs_z_plof") is not None:
        z = anchor_z(recipe, anchor_columns).filter(pl.col("z_plof").abs() >= recipe["min_abs_z_plof"])
        df = df.join(z.select("unit"), on="unit", how="semi")

    # --- units with too few variants carry no within-unit signal -------------
    n = df.group_by("unit").len()
    df = df.join(n.filter(pl.col("len") >= recipe["min_variants_per_gene"]).select("unit"), on="unit", how="semi")
    if recipe.get("balance_plof_only") is not None:
        df = df.filter(pl.col("unit").is_in(balanced_units(df["unit"].unique().sort().to_list(), recipe)))

    df = df.join(assign_folds(df, recipe["n_folds"]), on="region", how="left", validate="m:1")
    df = df.select("id", "region", "unit", "phenotype", "Pvalue", "beta", "SE", "w", "beta1", "fold", *annotations)
    df = df.sort("region", "unit", "id")
    logger.info(
        "Training table: %d rows, %d variants, %d units of %d genes over %d traits",
        df.height, df["id"].n_unique(), df["unit"].n_unique(), df["region"].n_unique(), df["phenotype"].n_unique(),
    )
    return df


def write(df, recipe, output):
    tmp = output.with_name(output.name + ".tmp")
    df.write_parquet(tmp, metadata={RECIPE_KEY: json.dumps(recipe)})
    tmp.replace(output)
    logger.info("Wrote %s", output)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=REPO / "configs" / "genebass_sumstats.yaml", help="a config with `data`")
    p.add_argument("--output", type=Path, default=None, help="default: the config's training_table")
    p.add_argument("--overwrite", action="store_true", help="replace an output built from another `data`")
    args = p.parse_args()
    with open(args.config) as f:
        config = expand(yaml.safe_load(f))  # ${PERLOF_DATA} -> the data root
    recipe = config["data"]
    output = args.output or Path(config["training_table"])
    if not output.exists():
        write(build(recipe), recipe, output)
        return
    built_from = table_recipe(output)
    if built_from == recipe:
        logger.info("%s is built from this `data` already", output)
        return
    if built_from is None and not args.overwrite:
        existing = pl.read_parquet(output)
        try:  # beta1 is a parallel sum: equal up to the order of summation
            assert_frame_equal(build(recipe), existing, check_exact=False, rel_tol=1e-12, abs_tol=0)
        except AssertionError as e:
            raise SystemExit(f"{output} has other rows than this `data` gives; --overwrite to replace it\n{e}")
        logger.info("%s has the same rows: recording its `data`", output)
        write(existing, recipe, output)
        return
    if not args.overwrite:
        raise SystemExit(f"{output} is built from another `data`; --overwrite to replace it")
    write(build(recipe), recipe, output)


if __name__ == "__main__":
    main()
