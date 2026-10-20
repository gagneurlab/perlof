import logging
from pathlib import Path

import numpy as np
import polars as pl
import torch

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# annotation scaling, gene splits and single-batch loaders (from the former
# wes_data_loader.py, the individual-level WES path this training started from)
# --------------------------------------------------------------------------
def smart_standardize(annos_np, anno_cols, standardize_dict=None):
    """Standardize only continuous features, leave binary/categorical alone.

    Copied from ``wgs_training/train_data_loader.py``. Binary columns (values in
    {0, 1}) keep their meaning; everything else is scaled by median and IQR, which
    are robust to the spiky, heavy-tailed annotation distributions. Pass the dict
    fitted on train when transforming val, so validation genes never inform it.
    """
    # Identify binary features (only take values 0, 1, or NaN)
    if standardize_dict is None:
        binary_features = []
        standardize_dict = {}
        for i, col_name in enumerate(anno_cols):
            unique_vals = np.unique(annos_np[:, i][~np.isnan(annos_np[:, i])])
            if len(unique_vals) <= 2 and set(unique_vals).issubset({0, 1}):
                binary_features.append(i)
            else:
                col = annos_np[:, i]
                mask = ~np.isnan(col)
                if mask.sum() > 0:
                    median = np.median(col[mask])
                    iqr = np.percentile(col[mask], 75) - np.percentile(col[mask], 25)
                    standardize_dict[col_name] = {
                        "col": i,
                        "median": median,
                        "iqr": iqr,
                    }

    annos_standardized = annos_np.copy()

    for _, stats in standardize_dict.items():
        i = stats["col"]
        median = stats["median"]
        iqr = stats["iqr"]
        col = annos_np[:, i]
        if iqr > 1e-6:
            annos_standardized[:, i] = (col - median) / iqr
        else:
            annos_standardized[:, i] = col - median

    return annos_standardized, standardize_dict


def _nan_where_flagged(annos_np, anno_cols, na_suffix):
    """Copy of the annotations with every value whose `<column>_is_na` flag is set
    replaced by NaN, so that the fill values do not enter the fitted factors."""
    out = annos_np.astype(np.float64, copy=True)
    index = {a: i for i, a in enumerate(anno_cols)}
    for name, i in index.items():
        base = name[: -len(na_suffix)]
        if name.endswith(na_suffix) and base in index:
            out[annos_np[:, i] == 1, index[base]] = np.nan
    return out


def standardize_batches(batch_dict, anno_cols, na_suffix=None):
    """Fit smart_standardize on the train batch, apply it to train and val.

    With `na_suffix` (e.g. "_is_na"), a value whose flag `<column><na_suffix>` is set
    is a fill value, not a measurement, and is left out of the fit (it is still
    transformed, the model masks it).
    """
    train_np = batch_dict["train"]["annotations"].numpy()
    fit_np = train_np if na_suffix is None else _nan_where_flagged(train_np, anno_cols, na_suffix)
    _, standardize_dict = smart_standardize(fit_np, anno_cols)
    train_annos, _ = smart_standardize(train_np, anno_cols, standardize_dict=standardize_dict)
    batch_dict["train"]["annotations"] = torch.tensor(
        train_annos, dtype=torch.float32
    )
    val_annos, _ = smart_standardize(
        batch_dict["val"]["annotations"].numpy(),
        anno_cols,
        standardize_dict=standardize_dict,
    )
    batch_dict["val"]["annotations"] = torch.tensor(val_annos, dtype=torch.float32)
    logger.info(
        "Standardized %d of %d annotations (the rest are binary)",
        len(standardize_dict),
        len(anno_cols),
    )
    return batch_dict, standardize_dict


def slice_batch_annotations(batch, col_indices):
    """Select a subset of annotation columns (notebook cell 32's am_plof_idx idiom).

    Shallow copy: only ``annotations`` is replaced, everything else is shared with
    the cached batch, so this costs one tensor per trial instead of a deep copy.
    """
    new_batch = dict(batch)
    new_batch["annotations"] = batch["annotations"][:, col_indices]
    return new_batch


class OneBatchDataset(torch.utils.data.Dataset):
    """Verbatim from train_wes.ipynb (cell 42)."""

    def __init__(self, batch):
        self.batch = batch

    def __len__(self):
        return 1  # only one batch

    def __getitem__(self, idx):
        return self.batch  # always return the same batch


def make_single_batch_dataloaders(batch_dict):
    """Verbatim from train_wes.ipynb (cell 42)."""
    data_loaders = {}
    for key in ["train", "val"]:
        batch = batch_dict[key]
        ds = OneBatchDataset(batch)
        dl = torch.utils.data.DataLoader(
            ds,
            batch_size=None,  # IMPORTANT: dataset directly returns a dict
            shuffle=False,
        )
        data_loaders[key] = dl
    return data_loaders["train"], data_loaders["val"]


def _split_seed_genes(present_seed_df, seed_gene_val_frac):
    """Notebook cell 18: even split along the p-value rank, per phenotype."""
    genes_to_sample = (
        present_seed_df.group_by("phenotype")
        .agg(pl.len().alias("count"))
        .with_columns((pl.col("count") * seed_gene_val_frac).round().alias("n_genes"))
    )
    genes_to_sample = dict(
        zip(genes_to_sample["phenotype"], genes_to_sample["n_genes"].cast(int))
    )

    val_genes = []
    train_genes = []
    for key in genes_to_sample.keys():
        sub_df = present_seed_df.filter(pl.col("phenotype") == key)
        L = len(sub_df)
        boolean_vector = np.zeros(L, dtype=bool)
        if genes_to_sample[key] > 0:
            true_indices = np.round(
                np.linspace(0, L - 1, genes_to_sample[key])
            ).astype(int)
            boolean_vector[true_indices] = True
        val_genes.extend(sub_df.filter(boolean_vector)["gene_id"].to_list())
        train_genes.extend(sub_df.filter(~boolean_vector)["gene_id"].to_list())
    return {"train": train_genes, "val": val_genes}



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


def train_mask(weight, gene_idx, n_genes, normalize_per_gene=True):
    """[V, G] float mask of the train batch, one non-zero per variant.

    `SumStatModelBase.training_step` computes `sum(mask * err^2) / sum(mask)`, so the mask is
    the loss weighting:

    * normalize_per_gene (the tex objective): `w_k / W_j`, W_j = sum of the gene's
      w_k. `mask.sum()` is n_genes, i.e. every gene counts equally, whatever its
      number of variants.
    * otherwise `w_k`: the loss is the IVW mean over all train variants, so a gene
      counts in proportion to W_j (~ its variant count, the w_k being ~1 at MAC 1).
    """
    n_variants = weight.shape[0]
    rows = torch.arange(n_variants, dtype=torch.long)
    values = weight
    if normalize_per_gene:
        total_w = torch.zeros(n_genes, dtype=torch.float32).index_add_(
            0, gene_idx, weight
        )
        values = weight / total_w[gene_idx]
    mask = torch.zeros(n_variants, n_genes, dtype=torch.float32)
    mask[rows, gene_idx] = values
    return mask


def make_batch_sumstats(
    df, genes, anno_cols, weighted_mask, normalize_per_gene=True, anchor_variance=False
):
    """One full batch in the layout `SumStatModelBase` trains on: one pseudo-sample per
    variant.

    Mirrors the former WES loader's `make_batch`, with sample -> variant. `phenotypes` and
    `phenotype_mask` are one-hot in the gene axis, so both are [V, G] but hold only V
    non-zeros -- the layout of the individual-level training this started from
    (~0.5 GiB per [V, G] tensor on the train split).

    `weighted_mask` selects which of the two mask roles this batch plays:

    * True (train): float mask holding `w_k / W_j`, which turns `SumStatModelBase.training_step`'s
      `masked.sum() / mask.sum()` into exactly the tex objective; `w_k` alone with
      `normalize_per_gene=False` (see `train_mask`).
    * False (val): boolean mask, because `on_validation_epoch_end` indexes with it.

    `anchor_variance` adds `beta1_var` [G], the sampling variance of each gene's anchor,
    and `anchor_row` [V], whether the variant is one of the anchor's own: with them
    `SumStatModelBase.training_step` corrects the loss for the noise in beta1.
    """
    sub = df.filter(pl.col("gene_id").is_in(genes)).sort("gene_id", "id")
    genes = sub.get_column("gene_id").unique(maintain_order=True).to_list()
    gene_to_idx = {g: i for i, g in enumerate(genes)}

    gene_tbl = sub.select("gene_id", "phenotype", "beta1", "beta1_var", "n_plof").unique(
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
        phenotype_mask = train_mask(weight, gene_idx, n_genes, normalize_per_gene)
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
        # them back out of the one-hot matrices.
        ## NOT ACTUALLY USED IN TRAINING, just for diagnostics and the objective check below.
        "target": target,
        "weight": weight,
        "beta1": torch.tensor(gene_tbl["beta1"].to_numpy(), dtype=torch.float32),
    }
    if anchor_variance:
        batch["beta1_var"] = torch.tensor(gene_tbl["beta1_var"].to_numpy(), dtype=torch.float32)
        batch["anchor_row"] = torch.tensor(sub["anchor_row"].to_numpy(), dtype=torch.bool)
    return batch



# the per-variant entries of a batch (one row per variant); the rest are per gene or
# per batch
PER_VARIANT_KEYS = (
    "annotations",
    "variant_gene_idx",
    "phenotypes",
    "phenotype_mask",
    "target",
    "weight",
    "gene_features",
    "anchor_row",
)


class GeneBatches(torch.utils.data.IterableDataset):
    """Mini-batches of genes from a full batch of `make_batch_sumstats`: each epoch the
    genes are shuffled (with torch's global RNG, so seeded runs repeat) and dealt into
    batches of `genes_per_batch`, each holding all variants of its genes.

    A mini-batch has the full batch's layout: the gene axis of `phenotypes` /
    `phenotype_mask`, `beta1` and `genes` stay whole, only the rows are subset. The
    train mask holds w_k / W_j, so the training loss of a mini-batch is the mean of
    its genes' IVW terms, an unbiased estimate of the full-batch loss.

    With `device`, the batch is moved there once and the mini-batches are cut from it
    on the device, instead of on the CPU and copied every step.
    """

    def __init__(self, batch: dict, genes_per_batch: int, device=None):
        if device is not None:
            batch = {
                k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()
            }
        self.batch = batch
        self.genes_per_batch = genes_per_batch
        gene_idx = batch["variant_gene_idx"].long()
        self.order = torch.argsort(gene_idx, stable=True)
        counts = torch.bincount(gene_idx, minlength=batch["n_genes"]).cpu()
        self.starts = (torch.cumsum(counts, 0) - counts).tolist()
        self.counts = counts.tolist()

    def __len__(self):
        return -(-self.batch["n_genes"] // self.genes_per_batch)

    def rows(self, genes: torch.Tensor) -> torch.Tensor:
        return torch.cat(
            [self.order[self.starts[g] : self.starts[g] + self.counts[g]] for g in genes.tolist()]
        )

    def subset(self, rows: torch.Tensor) -> dict:
        sub = dict(self.batch)
        for key in PER_VARIANT_KEYS:
            if key in sub:
                sub[key] = self.batch[key][rows]
        n = len(rows)
        sub.update(
            variant_sample_idx=torch.arange(n, device=rows.device), n_samples=n, n_variants=n
        )
        return sub

    def __iter__(self):
        perm = torch.randperm(self.batch["n_genes"])
        for genes in perm.split(self.genes_per_batch):
            yield self.subset(self.rows(genes))


def make_gene_batch_dataloader(batch: dict, genes_per_batch: int, device=None):
    return torch.utils.data.DataLoader(
        GeneBatches(batch, genes_per_batch, device), batch_size=None
    )


CALIB_GROUPS = {
    "all": pl.lit(True),
    "hc": pl.col("cls") == "LOFTEE HC",
    "mis": pl.col("cls") == "missense / inframe",
    "syn": pl.col("cls") == "synonymous",
}


def make_calibration_batch(calibration_file, genes, anno_cols, standardize_dict=None):
    """The batch of `SumStatModelBase`'s calibration metrics (`calibration_criterion`):
    the rows of `calibration_file` in `genes` that are not anchors and have an allele
    count above the training range.

    `calibration_file` holds one row per variant with `region` (the gene id), `cls`,
    `ac_bin`, `is_anchor`, `beta`, `beta1`, `v1`, `weight_beta` (plof_eval's evaluation
    table) and the raw annotations `anno_cols`, which are scaled here with the model's
    `standardize_dict`. With training on AC 1, these are unseen variants of `genes`.
    """
    df = (
        pl.scan_parquet(calibration_file)
        .filter(
            pl.col("region").is_in(list(genes))
            & ~pl.col("is_anchor")
            & ~pl.col("ac_bin").str.starts_with("1 ")
        )
        .collect()
        .drop_nulls(["beta", "beta1", "weight_beta"])
    )
    annos = df.select(anno_cols).to_numpy()
    if standardize_dict is not None:
        annos, _ = smart_standardize(annos, anno_cols, standardize_dict)
    ww = df["weight_beta"] * df["beta1"] ** 2
    f32 = lambda s: torch.tensor(s.to_numpy(), dtype=torch.float32)  # noqa: E731
    logger.info("Calibration batch: %d variants of %d genes", df.height, df["region"].n_unique())
    return {
        "annotations": torch.tensor(annos, dtype=torch.float32),
        "y": f32(df["beta"] / df["beta1"]),
        "ww": f32(ww),
        "wc": f32(df["weight_beta"] * (df["beta1"] ** 2 - df["v1"])),
        "gene_idx": torch.tensor(df["region"].rank("dense").to_numpy() - 1, dtype=torch.long),
        "groups": torch.tensor(df.select(**CALIB_GROUPS).to_numpy(), dtype=torch.bool),
        "group_names": list(CALIB_GROUPS),
    }


def _fixed_val_split(df, val_genes_file):
    """Val = the genes listed in `val_genes_file`, train = every other surviving gene.

    The rank-based split moves whenever the set of surviving genes changes (e.g. with
    `gene_pval_threshold`), so validation scores across data-prep settings are only
    comparable on a pinned val set. Every listed gene has to survive the filters:
    silently validating on a subset would defeat the point.
    """
    val_genes = Path(val_genes_file).read_text().split()
    present = set(df.get_column("gene_id").unique().to_list())
    missing = [g for g in val_genes if g not in present]
    if missing:
        raise ValueError(
            f"{len(missing)} of {len(val_genes)} genes from {val_genes_file} do not "
            f"survive the filters, e.g. {missing[:5]}"
        )
    val_set = set(val_genes)
    return {
        "train": sorted(present - val_set),
        "val": val_genes,
    }


def prepare_data_sumstats(config, anno_cols, seed_gene_val_frac=0.3, sanity_check=False):
    """Build the train/val batches over the full annotation superset.

    Returns ``(batch_dict, betas, standardize_dict, variant_df, scales)``; as in the WES
    runner, trials slice annotation columns out of the cached batches, so every trial of
    a sweep sees exactly the same variants and genes.
    """
    df, scales = load_sumstats_table(config, anno_cols, sanity_check=sanity_check)
    gene_dict = split_train_val_genes(df, config, seed_gene_val_frac)
    batch_dict, betas, standardize_dict = make_batches_sumstats(
        df, gene_dict, config, anno_cols
    )
    return batch_dict, betas, standardize_dict, df, scales


def _pairs_per_mask(candidates, best, kw):
    """`sumstats.traits_per_gene: per_mask`: per gene the most significant trait of each mask in
    `sumstats.masks` (the gene-trait association table `sumstats.mask_pairs_file`: region,
    phenocode, annotation, Pvalue_Burden; burden P <= `gene_pval_threshold`), so a gene can enter
    once with the trait its pLoF burden found and once with the one its missense burden found.
    A gene significant for none of the masks keeps its one most significant trait (`best`)."""
    masks = (
        pl.scan_parquet(kw["mask_pairs_file"])
        .filter(pl.col("annotation").is_in(kw["masks"]))
        .group_by("region", "phenocode", "annotation")
        .agg(pl.col("Pvalue_Burden").min().alias("mask_p"))
        .filter(pl.col("mask_p") <= kw["gene_pval_threshold"])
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
    return pl.concat([per_mask, rest]).unique(["gene_id", "phenotype"]).sort("gene_id", "phenotype")


def _pairs_all(candidates):
    """`sumstats.traits_per_gene: all`: every trait of a gene that passes the gene threshold
    (a cap or other selection of the pairs goes through `sumstats.units_to_exclude`)."""
    return candidates.select("gene_id", "phenotype", "Pvalue").sort("gene_id", "phenotype")


def load_sumstats_table(config, anno_cols, sanity_check=False, extended=False):
    """The filtered per-variant training table, one trait per gene, with targets,
    weights and the calibration anchor. Returns ``(df, scales)``.

    This is everything `prepare_data_sumstats` does before the train/val split, so a
    different split (e.g. the cross-fitting folds) sees exactly the same variants.

    `extended` (with `sumstats.train_variant_threshold` > `variant_threshold`): the same
    genes, traits, target scale and anchors, plus their rows up to that allele count and
    a column `is_reference` (the row is within `variant_threshold`). The cross-fitting
    trains the train genes on all of them; folds, val rows, anchors and scoring keep the
    table without them.
    """
    kw = config["sumstats"]
    train_threshold = kw.get("train_variant_threshold")
    if train_threshold is not None and kw.get("train_variant_range") is not None:
        raise ValueError("train_variant_threshold cannot be combined with train_variant_range")
    extended = extended and train_threshold is not None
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

    # Allele-count window, on the rounded `variant_threshold_col`. The reference window
    # (<= variant_threshold) defines the val rows and the pLoF anchor. With
    # `train_variant_range: [lo, hi]` the train genes are trained on the rows in
    # [lo, hi] instead, so the val set and the anchors stay those of the reference.
    ac = pl.col(kw["variant_threshold_col"]).round()
    train_range = kw.get("train_variant_range")
    max_ac = kw["variant_threshold"]
    if train_range is not None:
        if not kw.get("val_genes_file"):
            raise ValueError(
                "train_variant_range needs a pinned val set (val_genes_file): the "
                "rank-based split would move with the training rows"
            )
        lo, hi = train_range
        max_ac = max(max_ac, hi)
    if extended:
        max_ac = max(max_ac, train_threshold)

    pval = pl.col(kw["gene_pval_col"])
    gene_filter = pval <= kw["gene_pval_threshold"]
    if kw.get("val_genes_file"):
        # A pinned val set is exempt from the gene threshold, which then only selects
        # training genes: otherwise a threshold stricter than the one the val genes were
        # drawn at would drop some of them. Only a val gene's most significant trait is
        # let through, the one the gene-trait pairing below picks anyway, so thresholds
        # at least as loose as the reference see exactly the rows they saw before.
        val_genes = Path(kw["val_genes_file"]).read_text().split()
        gene_filter = gene_filter | (
            pl.col("region").is_in(val_genes) & (pval == pval.min().over("region"))
        )

    df = (
        sumstats
        .join(annotations, on = ['id', 'region'], how = 'inner')
        .select(keep)
        .filter(
            # (~pl.col("is_cross_gene_beta"))
            gene_filter
            & (ac <= max_ac)
            # & (pl.col("AF") < kw["max_af"])
            & (pl.col(kw["se_col"]) > 0)
            & pl.col(kw["target_col"]).is_not_null()
            & pl.col(kw["target_col"]).is_finite()
        )
        .with_columns(is_reference=ac <= kw["variant_threshold"])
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
    # (extended: scale and pairs from the reference rows, as without the extra rows)
    ref_rows = df.filter(pl.col("is_reference")) if extended else df
    scales = _trait_scale(ref_rows, kw["standardize_targets_per_trait"])

    candidates = (
        ref_rows.select("gene_id", "phenotype", "Pvalue")
        .unique(maintain_order=True)
        .filter(~pl.col("gene_id").is_in(list(excluded)) if excluded else pl.lit(True))
    )
    pairs = candidates.sort("Pvalue", "phenotype").unique(
        subset=["gene_id"], keep="first", maintain_order=True
    )
    traits_per_gene = kw.get("traits_per_gene", "one")
    if traits_per_gene not in ("one", "per_mask", "all"):
        raise ValueError(f"sumstats.traits_per_gene: {traits_per_gene!r} (one, per_mask or all)")
    per_mask = traits_per_gene != "one"  # gene-trait units
    if traits_per_gene == "per_mask":
        pairs = _pairs_per_mask(candidates, pairs, kw)
    elif traits_per_gene == "all":
        pairs = _pairs_all(candidates)
    df = df.join(pairs.select("gene_id", "phenotype"), on=["gene_id", "phenotype"], how="semi")
    if per_mask:
        # the training unit is the gene-trait pair: its own anchor, filters and gene-level
        # parameters; `base_gene` keeps the gene for the folds, the val split and scoring
        df = df.with_columns(
            base_gene=pl.col("gene_id"),
            gene_id=pl.col("gene_id") + "|" + pl.col("phenotype").cast(pl.String),
        )
        units_excluded = set(kw.get("units_to_exclude", []))
        if units_excluded:
            df = df.filter(~pl.col("gene_id").is_in(list(units_excluded)))
    logger.info(
        "Gene-trait pairs: %d pairs of %d genes over %d traits",
        pairs.height,
        pairs["gene_id"].n_unique(),
        pairs["phenotype"].n_unique(),
    )

    # --- per-trait standardisation, then the inverse-variance weights ----------
    df = df.join(scales, on="phenotype", how="left").with_columns(
        beta=pl.col("beta") / pl.col("trait_sd"),
        SE=pl.col("SE") / pl.col("trait_sd"),
    )
    df = df.with_columns(w=1.0 / pl.col("SE") ** 2)
    # --- calibration anchor beta_{1,j} over high-confidence pLoF variants ------
    # always from the reference window: a train AC range changes the targets only,
    # not what "a pLoF effect" means for a gene
    anchor = (
        df.filter((pl.col(kw["plof_col"]) == 1) & pl.col("is_reference"))
        .group_by("gene_id")
        .agg(
            ((pl.col("w") * pl.col("beta")).sum() / pl.col("w").sum()).alias("beta1"),
            # the sampling variance of beta1, an inverse-variance weighted mean
            (1.0 / pl.col("w").sum()).alias("beta1_var"),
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

    if train_range is not None:
        val_genes = Path(kw["val_genes_file"]).read_text().split()
        df = df.filter(
            pl.when(pl.col("gene_id").is_in(val_genes))
            .then(pl.col("is_reference"))
            .otherwise((ac >= lo) & (ac <= hi))
        )
        logger.info(
            "Train rows from %s in [%d, %d], val rows from %s <= %s",
            kw["variant_threshold_col"], lo, hi,
            kw["variant_threshold_col"], kw["variant_threshold"],
        )
    # the anchor rows: the variants beta1 is the mean of
    df = df.with_columns(anchor_row=(pl.col(kw["plof_col"]) == 1) & pl.col("is_reference"))
    if not extended:
        df = df.drop("is_reference")

    # --- genes with too few variants carry no within-gene signal ---------------
    big_enough = (
        (df.filter(pl.col("is_reference")) if extended else df).group_by("gene_id")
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
    return df, scales


def split_train_val_genes(df, config, seed_gene_val_frac=0.3):
    """Train/val split on genes (imported from the WES data loader)."""
    kw = config["sumstats"]
    if kw.get("val_genes_file"):
        gene_dict = _fixed_val_split(df, kw["val_genes_file"])
    elif "base_gene" in df.columns:
        # gene-trait units: split the genes (by their most significant unit), so the traits
        # of a gene are never on both sides
        units = df.select("gene_id", "phenotype", "Pvalue", "base_gene").unique()
        seed_df = (
            units.sort("Pvalue", "phenotype", "gene_id")
            .unique("base_gene", keep="first", maintain_order=True)
            .select(pl.col("base_gene").alias("gene_id"), "phenotype", "Pvalue")
            .sort("phenotype", "Pvalue", "gene_id")
        )
        split = _split_seed_genes(seed_df, seed_gene_val_frac)
        gene_dict = {
            role: units.filter(pl.col("base_gene").is_in(genes)).sort("gene_id")["gene_id"].to_list()
            for role, genes in split.items()
        }
    else:
        # `_split_seed_genes` splits along the p-value rank within each trait, so the
        # sort has to be total -- `gene_id` breaks ties in pval_fdr.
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
    return gene_dict


def make_batches_sumstats(df, gene_dict, config, anno_cols):
    """Train/val batches for a given gene split, annotations scaled with factors fitted
    on the train batch. Returns ``(batch_dict, betas, standardize_dict)``."""
    batch_dict = {
        split: make_batch_sumstats(
            # the w_k are all the same (~1) for MAC =1. 
            # but the weighting also normalizes for gene length (--> w_k / W_j) 
            # where W_j = sum_k w_k over the gene's variants so if w_k = 1 for all variants, 
            # then W_j = n_variants for that gene.
            df, genes, anno_cols, weighted_mask= (split == "train"),
            normalize_per_gene=config["sumstats"].get("normalize_per_gene", True),
            # sumstats.anchor_variance_correction: the train loss is corrected for the
            # sampling variance of beta1 (off by default)
            anchor_variance=(split == "train")
            and config["sumstats"].get("anchor_variance_correction", False),
        )
        for split, genes in gene_dict.items()
    }

    standardize_dict = None
    if config.get("standardize_annotations", False):
        # standardize_ignore_na_fill: the fill values of missing annotations are left out
        # of the fit (a model that masks them, e.g. gated_mono's mask_missing_scores)
        batch_dict, standardize_dict = standardize_batches(
            batch_dict, anno_cols,
            na_suffix="_is_na" if config.get("standardize_ignore_na_fill", False) else None,
        )

    betas = batch_dict["train"]["beta1"].clone()
    return batch_dict, betas, standardize_dict


def assign_gene_folds(df, n_folds):
    """Deal the genes into `n_folds` cross-fitting folds.

    The K-fold version of `_split_seed_genes`: within each trait, genes are ranked by
    p-value and gene k of the ranking goes to fold k mod n_folds, so every fold spans the
    whole significance range of every trait. Deterministic -- `gene_id` breaks ties.

    With gene-trait units (`base_gene`, traits_per_gene: per_mask) the genes are dealt, by
    their most significant unit, and every unit gets its gene's fold: a gene is held out
    with all of its traits.
    """
    if "base_gene" in df.columns:
        units = df.select("gene_id", "phenotype", "Pvalue", "base_gene").unique()
        genes = (
            units.sort("Pvalue", "phenotype", "gene_id")
            .unique("base_gene", keep="first", maintain_order=True)
            .select(pl.col("base_gene").alias("gene_id"), "phenotype", "Pvalue")
        )
        fold = assign_gene_folds(genes, n_folds).select(pl.col("gene_id").alias("base_gene"), "fold")
        return (
            units.join(fold, on="base_gene", how="left", validate="m:1")
            .select("gene_id", "phenotype", "fold", "base_gene")
            .sort("gene_id")
        )
    return (
        df.select("gene_id", "phenotype", "Pvalue")
        .unique()
        .sort("phenotype", "Pvalue", "gene_id")
        .with_columns(
            fold=(pl.int_range(pl.len()).over("phenotype") % n_folds).cast(pl.Int32)
        )
        .select("gene_id", "phenotype", "fold")
    )


def drop_heldout(df, heldout_genes):
    """The table without the held-out genes, and without any row that shares a variant
    id with them: a variant in two overlapping genes would otherwise be trained on
    through the gene that is not held out."""
    heldout_ids = df.filter(pl.col("gene_id").is_in(heldout_genes)).get_column("id")
    rest = df.filter(~pl.col("gene_id").is_in(heldout_genes))
    shared = rest.filter(pl.col("id").is_in(heldout_ids.implode()))
    if shared.height:
        logger.info(
            "Dropping %d rows of %d genes that share a variant id with a held-out gene",
            shared.height,
            shared["gene_id"].n_unique(),
        )
    return rest.filter(~pl.col("id").is_in(heldout_ids.implode()))
