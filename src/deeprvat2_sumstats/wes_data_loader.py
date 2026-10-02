"""Data preparation for the DeepRVAT 1.5 (local WES) hyperopt.

This is a module version of cells 4-23 and 45 of ``wes_training/train_wes.ipynb``,
with the adaptations ``train_wes copy.ipynb`` makes for the ``2607_reannotation``
dataset (no region->gene join, ``gene_file`` from the config, the sc_cohort_1
genotypes): same MAC filter, same seed-gene train/val split, same single-batch
layout produced by ``make_batch``, and no annotation standardization.

The only deliberate change is that the batch is built over the *superset* of
annotations, so a sweep trial can select its feature subset by slicing the
annotation columns of the cached batch -- the same idiom the notebook uses for
its ``am_plof_idx`` baseline model.
"""

import copy
import logging
import pickle
from pathlib import Path

import numpy as np
import polars as pl
import torch

logger = logging.getLogger(__name__)

# The seed gene table carries the un-corrected phenotype names (notebook cell 15)
DEFAULT_SEED_GENE_PHENOTYPE_RENAMES = {
    "ldl_direct": "ldl_direct_statin_corrected",
    "cholesterol": "cholesterol_statin_corrected",
}


def _annotation_path(config):
    return Path(config["anngeno_file"]) / config.get(
        "annotation_file", "annotations.parquet"
    )


def available_annotation_columns(config):
    """Column names of the annotation parquet (schema only, no data is read)."""
    return pl.scan_parquet(_annotation_path(config)).collect_schema().names()


def load_annotations(config):
    """Lazy annotation frame whose ``region`` column holds the gene id (cells 7-9).

    On ``2607_reannotation`` the annotations already carry a gene-level ``region``, so
    ``map_regions_to_genes`` is off and this is just the null filter -- exactly what
    ``train_wes copy.ipynb`` does, where the join is commented out.
    """
    annotations = pl.scan_parquet(_annotation_path(config))
    if not config.get("map_regions_to_genes", False):
        return annotations.filter(pl.col("region").is_not_null())

    gene_df = pl.read_parquet(config["gene_file"])
    gene_df = gene_df.rename({"id": "region"})
    gene_df = gene_df.with_columns(gene=pl.col("gene").str.split(".").list.first())
    annotations = (
        annotations.join(gene_df.select("region", "gene").lazy(), on="region")
        .drop("region")
        .rename({"gene": "region"})
    )
    return annotations.filter(pl.col("region").is_not_null())


def make_batch(
    input_df, phenotypes_df, combis_to_use, this_samples, this_genes, anno_cols
):
    """Verbatim from train_wes.ipynb (cell 21), with anno_cols passed explicitly."""
    # --- 1) Filter input_df to only include variants in this_samples and this_genes ---
    df = input_df.filter(
        pl.col("sample").is_in(this_samples) & pl.col("region").is_in(this_genes)
    ).sort(["region", "sample"])
    combis_to_use = combis_to_use.filter(pl.col("gene_id").is_in(this_genes)).sort(
        "gene_id"
    )
    this_genes = combis_to_use.get_column("gene_id").to_list()
    sample_to_idx = {s: i for i, s in enumerate(this_samples)}
    gene_to_idx = {g: i for i, g in enumerate(this_genes)}
    df = df.with_columns(
        [
            pl.col("sample")
            .replace(sample_to_idx)
            .cast(pl.Int32)
            .alias("sample_idx"),
            pl.col("region").replace(gene_to_idx).cast(pl.Int32).alias("gene_idx"),
        ]
    )

    variant_sample_idx = torch.tensor(df["sample_idx"].to_numpy(), dtype=torch.long)
    variant_gene_idx = torch.tensor(df["gene_idx"].to_numpy(), dtype=torch.long)

    batch_annos = torch.tensor(df.select(anno_cols).to_numpy(), dtype=torch.float32)

    ## Build phenotype data frame

    # --- 1) Extract phenotype column names (in correct gene order) ---
    pheno_cols = combis_to_use.get_column("phenotype").to_list()
    num_pheno_cols = len(pheno_cols)
    num_samples = len(this_samples)

    df_samples = phenotypes_df["sample"].to_numpy()  # sample IDs
    pheno_values = np.stack(
        [phenotypes_df[col].to_numpy() for col in pheno_cols], axis=1
    )

    # --- 3) Build sample -> row index mapping ---
    sample_to_row = {s: i for i, s in enumerate(df_samples)}

    row_index = np.array([sample_to_row.get(s, -1) for s in this_samples])
    valid_mask = row_index != -1

    # --- 4) Reorder rows (fully vectorized NumPy) ---
    reordered = np.full((num_samples, num_pheno_cols), np.nan, dtype=np.float32)
    reordered[valid_mask] = pheno_values[row_index[valid_mask]]

    # --- 5) Convert to torch ---
    phenotypes = torch.from_numpy(reordered)

    phenotype_mask = ~torch.isnan(phenotypes)
    phenotypes = torch.nan_to_num(phenotypes, nan=0.0)

    batch = {}
    batch["variant_sample_idx"] = variant_sample_idx
    batch["variant_gene_idx"] = variant_gene_idx
    batch["annotations"] = batch_annos
    batch["phenotype_cols"] = pheno_cols
    batch["phenotypes"] = phenotypes
    batch["phenotype_mask"] = phenotype_mask
    batch["samples"] = this_samples
    batch["genes"] = this_genes
    batch["input_df"] = df
    batch["n_samples"] = len(this_samples)
    batch["combis_to_use"] = combis_to_use

    assert np.all(
        pl.DataFrame({"gene_id": batch["genes"], "phenotype": batch["phenotype_cols"]})
        == batch["combis_to_use"].select("gene_id", "phenotype")
    )

    return batch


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


def _load_sample_set(sample_file):
    """Notebook cell 11."""
    logger.info("Using samples listed in %s", sample_file)
    with open(sample_file, "rb") as f:
        sample_set = pickle.load(f)
    sample_set = [str(s) for s in sample_set]
    return [int(s) for s in sample_set if "-" not in s]


def _load_seed_genes(config):
    """Notebook cell 15."""
    kwargs = config["training"]["config"]
    phenos_to_keep = config["phenotypes"]
    genes_to_exclude = set(kwargs.get("genes_to_exclude", []))

    renamer = {
        **DEFAULT_SEED_GENE_PHENOTYPE_RENAMES,
        **config.get("seed_gene_phenotype_renames", {}),
    }
    seed_gene_df = pl.read_parquet(kwargs["seed_gene_file"])
    seed_gene_df = seed_gene_df.with_columns(
        pl.col("phenotype").replace(renamer).alias("phenotype")
    )
    seed_gene_df = (
        seed_gene_df.filter(pl.col("phenotype").is_in(list(phenos_to_keep)))
        .sort("Pvalue")
        .unique(subset=["gene_id"], keep="first", maintain_order=True)
    )
    return seed_gene_df.filter(~pl.col("gene_id").is_in(genes_to_exclude))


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


def prepare_data_wes(config, anno_cols, seed_gene_val_frac=0.3):
    """Build the train/val batches over the full annotation superset.

    Returns ``(batch_dict, betas, standardize_dict)``; trials slice annotation columns
    out of the batches, so every trial of a sweep sees exactly the same variants and
    genes, and (with ``standardize_annotations``) the same scaling.
    """
    ag_file = Path(config["anngeno_file"])
    kwargs = config["training"]["config"]
    pheno_suffix = config.get("pheno_suffix", "")
    mac_threshold = kwargs.get("mac_threshold", 1)

    # --- phenotypes (cell 6) ---
    phenotypes_df = pl.scan_parquet(ag_file / "phenotypes.parquet").collect()
    phenotypes_df.columns = [i.lower() for i in phenotypes_df.columns]
    phenotypes_df = phenotypes_df.with_columns(sample=pl.col("sample").cast(pl.Int64))

    # --- annotations (cells 7-8) ---
    annotations = load_annotations(config)

    # --- long genotypes (cell 10) ---
    gt_long = pl.scan_parquet(ag_file / config["gt_long_file"])
    gt_long = gt_long.with_columns(pl.col("sample").cast(pl.Int64))

    vars_to_remove_file = kwargs.get("vars_to_remove_file")
    if vars_to_remove_file:
        with open(vars_to_remove_file, "rb") as f:
            vars_to_remove = list(pickle.load(f))
        logger.info(
            "Removing %d variants listed in %s", len(vars_to_remove), vars_to_remove_file
        )
        id_dtype = gt_long.collect_schema()["id"]
        remove_df = pl.DataFrame({"id": pl.Series(vars_to_remove).cast(id_dtype)})
        gt_long = gt_long.join(remove_df.lazy(), on="id", how="anti")

    sample_set = _load_sample_set(kwargs["sample_file"])
    logger.info("Using %d samples", len(sample_set))

    # --- seed genes and the train/val gene split (cells 15-18) ---
    seed_gene_df = _load_seed_genes(config)
    present_regions = list(
        set(seed_gene_df.select("gene_id").to_series().to_list())
        & set(annotations.select("region").unique().collect().to_series().to_list())
    )
    logger.info(
        "%d of %d seed genes present in the annotations",
        len(present_regions),
        seed_gene_df["gene_id"].n_unique(),
    )
    present_seed_df = seed_gene_df.filter(
        pl.col("gene_id").is_in(present_regions)
    ).sort("phenotype", "Pvalue")
    gene_dict = _split_seed_genes(present_seed_df, seed_gene_val_frac)
    logger.info(
        "Split into %d train genes and %d val genes",
        len(gene_dict["train"]),
        len(gene_dict["val"]),
    )

    # --- variant table (cell 19) ---
    input_df = gt_long.filter(pl.col("sample").is_in(sample_set)).join(
        annotations.select("id", "region", *anno_cols), on="id"
    )
    input_df = input_df.filter(pl.col("region").is_in(present_regions))
    input_df = input_df.collect()
    logger.info("Variants before MAC filter: %d", input_df["id"].n_unique())
    var_counts = (
        input_df.select("id", "sample").unique().group_by("id").agg(pl.len().alias("n"))
    )
    vars_to_keep = var_counts.filter(pl.col("n") <= mac_threshold).select("id")
    input_df = input_df.join(vars_to_keep, on="id", how="semi")
    logger.info("Variants after MAC<=%s filter: %d", mac_threshold, input_df["id"].n_unique())

    # ###### DELTE AGAIN ONLY FOR TESTING !!! ####

    # filter_cols = [
    # "consequence_stop_gained",
    # "consequence_frameshift_variant",
    # "consequence_stop_lost",
    # "consequence_start_lost",
    # "consequence_splice_acceptor_variant",
    # "consequence_splice_donor_variant",
    # 'consequence_missense_variant', 
    # 'consequence_synonymous_variant'
    # ]
    # var_to_keeep_new = annotations.select('id', 'region', *filter_cols)\
    #     .with_columns(is_var_to_keep = pl.sum_horizontal(*filter_cols) > 0).filter(pl.col('is_var_to_keep')).drop('is_var_to_keep').collect()
    # input_df = input_df.join(var_to_keeep_new, on=['id', 'region'], how='semi')
    # logger.info("Variants after consequence filter: %d", input_df["id"].n_unique())


    #### CONTINUE HERE #####
    input_df = input_df.sort(["region", "sample"])

    # --- gene/phenotype pairs (cell 22) ---
    combis_to_use = seed_gene_df.select("gene_id", "phenotype")
    combis_to_use = combis_to_use.with_columns(
        phenotype=(pl.col("phenotype") + pheno_suffix)
    )
    combis_to_use = combis_to_use.unique().sort("gene_id")
    
    # --- the two batches (cell 23) ---
    batch_dict = {}
    for split in ["train", "val"]:
        batch_dict[split] = make_batch(
            input_df,
            phenotypes_df,
            combis_to_use,
            sample_set,
            gene_dict[split],
            anno_cols,
        )

    # Not in the notebook: fitted once on the superset, so every trial of a sweep
    # shares the scaling and feature subsets stay comparable.
    standardize_dict = None
    if config.get("standardize_annotations", False):
        batch_dict, standardize_dict = standardize_batches(batch_dict, anno_cols)

    # --- betas (cell 45) ---
    beta_df = batch_dict["train"]["combis_to_use"].join(
        seed_gene_df.select("phenotype", "gene_id", "phenotype_beta").with_columns(
            phenotype=pl.col("phenotype") + pheno_suffix
        ),
        on=["phenotype", "gene_id"],
        how="left",
        maintain_order="left",
    )
    assert np.all(
        beta_df.select("gene_id", "phenotype")
        == batch_dict["train"]["combis_to_use"]
    )
    if beta_df["phenotype_beta"].is_null().any():
        raise ValueError("Missing phenotype_beta values after joining seed gene data.")
    betas = torch.tensor(
        beta_df["phenotype_beta"].to_numpy().squeeze(),
        dtype=batch_dict["train"]["annotations"].dtype,
        device=batch_dict["train"]["annotations"].device,
    )

    return batch_dict, betas, standardize_dict


def strip_batch_for_cache(batch_dict):
    """Drop the polars frames before pickling the batches to disk."""
    stripped = copy.copy(batch_dict)
    for split, batch in stripped.items():
        batch = dict(batch)
        batch.pop("input_df", None)
        stripped[split] = batch
    return stripped
