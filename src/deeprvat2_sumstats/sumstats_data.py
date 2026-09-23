import logging
from pathlib import Path

import polars as pl
import torch

from deeprvat2_sumstats.wes_data_loader import _split_seed_genes, standardize_batches

logger = logging.getLogger(__name__)


def _trait_scale(df, enabled):
    """Residual SD per trait, s_t = sqrt(median_k(AC_proxy_k * SE_k^2)).

    `AC_proxy * SE^2` is constant within a trait to well under a percent, so this is a
    robust estimate of the trait's residual variance under the SAIGE null model. It is
    the scale the per-gene loss carries: with beta and SE in trait units u_t, the term
    w_k (beta_k - pred_k)^2 is dimensionless but W_j = sum_k w_k has units u_t^-2, so
    loss_j has units u_t^2 and traits with a large residual variance would dominate.
    """
    if not enabled:
        return df.select("phenotype").unique().with_columns(trait_sd=pl.lit(1.0))
    return (
        df.with_columns((pl.col("AC_proxy") * pl.col("SE") ** 2).alias("resid_var"))
        .group_by("phenotype")
        .agg(pl.col("resid_var").median().sqrt().alias("trait_sd"))
    )


def make_batch_sumstats(df, genes, anno_cols, weighted_mask):
    """One full batch in the layout the stock `DeepSet` expects: one pseudo-sample per
    variant.

    Mirrors `wes_data_loader.make_batch`, with sample -> variant. `phenotypes` and
    `phenotype_mask` are one-hot in the gene axis, so both are [V, G] but hold only V
    non-zeros -- that density is the price of not writing a custom training step
    (~0.5 GiB per [V, G] tensor on the train split, plus as much again for the pooling
    buffers inside `DeepSetAggPhiOnly.forward`).

    `weighted_mask` selects which of the two mask roles this batch plays:

    * True (train): float mask holding `w_k / W_j`, which turns `DeepSet.training_step`'s
      `masked.sum() / mask.sum()` into exactly the tex objective.
    * False (val): boolean mask, because `on_validation_epoch_end` indexes with it.
    """
    sub = df.filter(pl.col("gene_id").is_in(genes)).sort("gene_id", "id")
    genes = sub.get_column("gene_id").unique(maintain_order=True).to_list()
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    gene_tbl = sub.select("gene_id", "phenotype", "beta1", "n_plof").unique(
        subset=["gene_id"], keep="first", maintain_order=True
    )
    assert gene_tbl["gene_id"].to_list() == genes

    n_variants = sub.height
    gene_idx = torch.tensor(
        sub.get_column("gene_id")
        .replace_strict(gene_to_idx, return_dtype=pl.Int64)
        .to_numpy(),
        dtype=torch.long,
    )
    n_genes = len(genes)
    target = torch.tensor(sub["beta"].to_numpy(), dtype=torch.float32)
    weight = torch.tensor(sub["w"].to_numpy(), dtype=torch.float32)
    rows = torch.arange(n_variants, dtype=torch.long)

    phenotypes = torch.zeros(n_variants, n_genes, dtype=torch.float32)
    phenotypes[rows, gene_idx] = target

    if weighted_mask:
        # W_j = sum of w_k over the gene's variants; mask.sum() is then exactly n_genes
        total_w = torch.zeros(n_genes, dtype=torch.float32).index_add_(
            0, gene_idx, weight
        )
        phenotype_mask = torch.zeros(n_variants, n_genes, dtype=torch.float32)
        phenotype_mask[rows, gene_idx] = weight / total_w[gene_idx]
    else:
        phenotype_mask = torch.zeros(n_variants, n_genes, dtype=torch.bool)
        phenotype_mask[rows, gene_idx] = True

    batch = {
        "annotations": torch.tensor(
            sub.select(anno_cols).to_numpy(), dtype=torch.float32
        ),
        "variant_sample_idx": rows,
        "variant_gene_idx": gene_idx,
        "phenotypes": phenotypes,
        "phenotype_mask": phenotype_mask,
        "genes": genes,
        "phenotype_cols": gene_tbl["phenotype"].to_list(),
        "n_genes": n_genes,
        # `train_once` and Lightning read n_samples for batch-size logging; here one
        # "sample" is one variant.
        "n_samples": n_variants,
        "n_variants": n_variants,
        # Compact per-variant copies. The model never looks at these -- they are for the
        # diagnostics and the objective check below, which would otherwise have to dig
        # them back out of the one-hot matrices. NB: do not add a key called `gene_idx`,
        # which `DeepSet._select_gene_params` would read as a gene-batch subset.
        ## NOT ACTUALLY USED IN TRAINING, just for diagnostics and the objective check below.
        "target": target,
        "weight": weight,
        "beta1": torch.tensor(gene_tbl["beta1"].to_numpy(), dtype=torch.float32),
    }
    return batch



def prepare_data_sumstats(config, anno_cols, seed_gene_val_frac=0.3, sanity_check=False):
    """Build the train/val batches over the full annotation superset.

    Returns ``(batch_dict, betas, standardize_dict, variant_df)``; as in the WES runner,
    trials slice annotation columns out of the cached batches, so every trial of a sweep
    sees exactly the same variants and genes.
    """
    kw = config["sumstats"]
    sumstat_parquet = Path(config["sumstats_file"])
    annotation_parquet = Path(config["annotation_file"])

    meta_cols = [
        "id",
        "region",
        kw["pheno_col"],
        kw["target_col"],
        kw["se_col"],
        kw["variant_threshold_col"],
        kw["gene_pval_col"],
        "AC_proxy",
        kw["plof_col"],
    ]
    keep = list(dict.fromkeys(meta_cols + list(anno_cols)))

    sumstats = pl.scan_parquet(sumstat_parquet)
    annotations = pl.scan_parquet(annotation_parquet)
    if sanity_check:
        sumstats.join(annotations, on=["id", "region"], how="left", validate = "m:1").collect()

    df = (
        sumstats
        .join(annotations, on = ['id', 'region'], how = 'inner')
        .select(keep)
        .filter(
            # (~pl.col("is_cross_gene_beta"))
            (pl.col(kw['gene_pval_col']) <= kw["gene_pval_threshold"])
            & (pl.col(kw["variant_threshold_col"]).round() <= kw["variant_threshold"])
            # & (pl.col("AF") < kw["max_af"])
            & (pl.col(kw["se_col"]) > 0)
            & pl.col(kw["target_col"]).is_not_null()
            & pl.col(kw["target_col"]).is_finite()
        )
        .collect()
    )
    print(len(df), "variants after filtering")
    df = df.rename({kw["target_col"]: "beta", "region": "gene_id", 
                    kw["pheno_col"]: "phenotype", kw["gene_pval_col"]: "Pvalue"})

    if kw["se_col"] != "SE":
        df = df.rename({kw["se_col"]: "SE"})
    logger.info(
        "After filters: %d rows, %d variants, %d genes, %d traits",
        df.height,
        df["id"].n_unique(),
        df["gene_id"].n_unique(),
        df["phenotype"].n_unique(),
    )

    # --- one trait per gene: the most significant gene-level association -------
    excluded = set(kw.get("genes_to_exclude", []))
    # `phenotype` breaks ties in pval_fdr: without it the trait picked for a gene with
    # two equally significant associations depends on polars' row order, and the whole
    # train/val split moves between runs.
    scales = _trait_scale(df, kw["standardize_targets_per_trait"])

    pairs = (
        df.select("gene_id", "phenotype", "Pvalue")
        .unique(maintain_order=True)
        .filter(~pl.col("gene_id").is_in(list(excluded)) if excluded else pl.lit(True))
        .sort("Pvalue", "phenotype")
        .unique(subset=["gene_id"], keep="first", maintain_order=True)
    )
    df = df.join(pairs.select("gene_id", "phenotype"), on=["gene_id", "phenotype"], how="semi")
    logger.info(
        "Gene-trait pairs: %d genes over %d traits",
        pairs.height,
        pairs["phenotype"].n_unique(),
    )

    # --- per-trait standardisation, then the inverse-variance weights ----------
    df = df.join(scales, on="phenotype", how="left").with_columns(
        beta=pl.col("beta") / pl.col("trait_sd"),
        SE=pl.col("SE") / pl.col("trait_sd"),
    )
    df = df.with_columns(w=1.0 / pl.col("SE") ** 2)

    # --- calibration anchor beta_{1,j} over high-confidence pLoF variants ------
    anchor = (
        df.filter(pl.col(kw["plof_col"]) == 1)
        .group_by("gene_id")
        .agg(
            ((pl.col("w") * pl.col("beta")).sum() / pl.col("w").sum()).alias("beta1"),
            pl.len().alias("n_plof"),
        )
    )
    n_anchor_all = anchor.height
    anchor = anchor.filter(
        (pl.col("n_plof") >= kw["min_plof_variants"])
        & (pl.col("beta1").abs() >= kw["min_abs_beta1"])
    )
    logger.info(
        "Anchor: %d of %d genes have a pLoF anchor, %d pass n_plof>=%d and |beta1|>=%s",
        n_anchor_all,
        df["gene_id"].n_unique(),
        anchor.height,
        kw["min_plof_variants"],
        kw["min_abs_beta1"],
    )
    df = df.join(anchor, on="gene_id", how="inner")

    # --- genes with too few variants carry no within-gene signal ---------------
    big_enough = (
        df.group_by("gene_id")
        .agg(pl.len().alias("n"))
        .filter(pl.col("n") >= kw["min_variants_per_gene"])
        .select("gene_id")
    )
    df = df.join(big_enough, on="gene_id", how="semi")
    logger.info(
        "Final: %d rows over %d genes (median %d variants/gene)",
        df.height,
        df["gene_id"].n_unique(),
        int(df.group_by("gene_id").len()["len"].median()),
    )

    # --- train/val split on genes (imported from the WES data loader) ----------
    # `_split_seed_genes` splits along the p-value rank within each trait, so the sort
    # has to be total -- `gene_id` breaks ties in pval_fdr.
    seed_df = (
        df.select("gene_id", "phenotype", "Pvalue")
        .unique(maintain_order=True)
        .sort("phenotype", "Pvalue", "gene_id")
    )
    gene_dict = _split_seed_genes(seed_df, seed_gene_val_frac)
    logger.info(
        "Split into %d train genes and %d val genes",
        len(gene_dict["train"]),
        len(gene_dict["val"]),
    )

    batch_dict = {
        split: make_batch_sumstats(
            # the w_k are all the same (~1) for MAC =1. 
            # but the weighting also normalizes for gene length (--> w_k / W_j) 
            # where W_j = sum_k w_k over the gene's variants so if w_k = 1 for all variants, 
            # then W_j = n_variants for that gene.
            df, genes, anno_cols, weighted_mask= (split == "train") 
        )
        for split, genes in gene_dict.items()
    }

    standardize_dict = None
    if config.get("standardize_annotations", False):
        batch_dict, standardize_dict = standardize_batches(batch_dict, anno_cols)

    betas = batch_dict["train"]["beta1"].clone()
    return batch_dict, betas, standardize_dict, df, scales
