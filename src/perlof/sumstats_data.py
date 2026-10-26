"""The training data: the training table, the gene splits, annotation scaling and the batches.

The training table (scripts/build_training_table.py) has one row per (variant, gene-trait unit):
id, region (the gene), unit, phenotype, Pvalue, beta, SE, w, beta1, fold, and then the model's
annotations, raw, in the model's order. `load_training_table` reads it; per model, `drop_heldout`
removes its held-out fold, `split_train_val` splits the rest and `make_batches` lays out the
batches `SumStatModelBase` trains on. The table records the config's `data` section it was built
from (`table_recipe`); `check_training_table` compares it with a config's.
"""

import json
import logging

import numpy as np
import polars as pl
import torch

logger = logging.getLogger(__name__)

# the training table's columns that are not annotations
TABLE_COLUMNS = ("id", "region", "unit", "phenotype", "Pvalue", "beta", "SE", "w", "beta1", "fold")
# the suffix of an annotation's missing-value flag
NA_SUFFIX = "_is_na"
# the parquet metadata key of the `data` section a training table was built from (JSON)
RECIPE_KEY = "perlof_data"


def annotation_columns(training_table) -> list:
    """The model's annotations: the training table's columns after `TABLE_COLUMNS`, in order."""
    columns = pl.read_parquet_schema(training_table)
    missing = [c for c in TABLE_COLUMNS if c not in columns]
    if missing:
        raise ValueError(f"{training_table} lacks the columns {missing}")
    return [c for c in columns if c not in TABLE_COLUMNS]


def table_recipe(training_table):
    """The `data` section the training table was built from (build_training_table.py stores it in
    the parquet metadata), or None for a table built before it did."""
    recipe = pl.read_parquet_metadata(training_table).get(RECIPE_KEY)
    return None if recipe is None else json.loads(recipe)


def check_training_table(config):
    """Raise if `config["training_table"]` was built from another `data` section than the config's.
    A table without a recorded recipe can't be checked: a warning."""
    if "data" not in config:
        return
    recipe = table_recipe(config["training_table"])
    if recipe is None:
        logger.warning("%s records no recipe: can't check it against the config's `data`", config["training_table"])
    elif recipe != config["data"]:
        changed = sorted(k for k in set(recipe) | set(config["data"]) if recipe.get(k) != config["data"].get(k))
        raise ValueError(
            f"{config['training_table']} was built from another `data` section (differs in {changed}): "
            "rebuild it (scripts/build_training_table.py) or point training_table at a new path"
        )


def load_training_table(training_table):
    """`(df, annotations)`: the training table and its annotation columns."""
    df = pl.read_parquet(training_table)
    annotations = annotation_columns(training_table)
    logger.info(
        "%s: %d rows, %d units of %d genes, %d annotations",
        training_table, df.height, df["unit"].n_unique(), df["region"].n_unique(), len(annotations),
    )
    return df, annotations


# --------------------------------------------------------------------------
# annotation scaling
# --------------------------------------------------------------------------
def smart_standardize(annos_np, anno_cols, standardize_dict=None):
    """Standardize only continuous features, leave binary/categorical alone.

    Binary columns (values in {0, 1}) keep their meaning; everything else is scaled by median and
    IQR, which are robust to the spiky, heavy-tailed annotation distributions. Pass the dict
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


def standardize_batches(batch_dict, anno_cols):
    """Fit smart_standardize on the train batch, apply it to train and val.

    A value whose flag `<column>_is_na` is set is a fill value, not a measurement, and is left
    out of the fit (it is still transformed, the model masks it).
    """
    train_np = batch_dict["train"]["annotations"].numpy()
    _, standardize_dict = smart_standardize(_nan_where_flagged(train_np, anno_cols, NA_SUFFIX), anno_cols)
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


# --------------------------------------------------------------------------
# held-out fold and train/val split
# --------------------------------------------------------------------------
def drop_heldout(df, heldout_regions):
    """The table without the held-out genes, and without any row that shares a variant
    id with them: a variant in two overlapping genes would otherwise be trained on
    through the gene that is not held out."""
    heldout = pl.col("region").is_in(list(heldout_regions))
    heldout_ids = df.filter(heldout).get_column("id")
    rest = df.filter(~heldout)
    shared = rest.filter(pl.col("id").is_in(heldout_ids.implode()))
    if shared.height:
        logger.info(
            "Dropping %d rows of %d genes that share a variant id with a held-out gene",
            shared.height,
            shared["region"].n_unique(),
        )
    return rest.filter(~pl.col("id").is_in(heldout_ids.implode()))


def _split_seed_genes(present_seed_df, seed_gene_val_frac):
    """Even split along the p-value rank, per phenotype: within each trait, the genes at
    evenly spaced ranks go to val."""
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
        val_genes.extend(sub_df.filter(boolean_vector)["region"].to_list())
        train_genes.extend(sub_df.filter(~boolean_vector)["region"].to_list())
    return {"train": train_genes, "val": val_genes}


def split_train_val(df, val_frac=0.3) -> dict:
    """{"train": units, "val": units}, split by gene: the genes are ranked by the burden P of
    their most significant unit within its trait, and `_split_seed_genes` sends evenly spaced
    ranks to val, so both sides span the whole significance range of every trait. All units of
    a gene are on the same side."""
    units = df.select("unit", "phenotype", "Pvalue", "region").unique()
    seed_df = (
        units.sort("Pvalue", "phenotype", "unit")
        .unique("region", keep="first", maintain_order=True)
        .select("region", "phenotype", "Pvalue")
        .sort("phenotype", "Pvalue", "region")
    )
    split = _split_seed_genes(seed_df, val_frac)
    units_by_role = {
        role: units.filter(pl.col("region").is_in(genes)).sort("unit")["unit"].to_list()
        for role, genes in split.items()
    }
    logger.info(
        "Split into %d train and %d val units", len(units_by_role["train"]), len(units_by_role["val"])
    )
    return units_by_role


# --------------------------------------------------------------------------
# batches
# --------------------------------------------------------------------------
def train_mask(weight, unit_idx, n_units):
    """[V, U] float mask of the train batch, one non-zero per variant: `w_k / W_j`, W_j the sum
    of the unit's w_k. `SumStatModelBase.training_step` computes `sum(mask * err^2) / sum(mask)`,
    and `mask.sum()` is n_units, so every unit counts equally, whatever its number of variants."""
    n_variants = weight.shape[0]
    rows = torch.arange(n_variants, dtype=torch.long)
    total_w = torch.zeros(n_units, dtype=torch.float32).index_add_(0, unit_idx, weight)
    mask = torch.zeros(n_variants, n_units, dtype=torch.float32)
    mask[rows, unit_idx] = weight / total_w[unit_idx]
    return mask


def make_batch(df, units, anno_cols, weighted_mask):
    """One full batch of the units `units`, in the layout `SumStatModelBase` trains on: one row
    per variant.

    `phenotypes` [V, U] holds each variant's effect β̂_k in its unit's column, `phenotype_mask`
    [V, U] marks it: the weights `w_k / W_j` in the train batch (`weighted_mask`, see
    `train_mask`), a bool mask in the val batch, which `on_validation_epoch_end` indexes with.
    `beta1` [U] are the units' pLoF anchors; `target` and `weight` [V] are compact copies of the
    effects and their weights for the metrics.
    """
    sub = df.filter(pl.col("unit").is_in(units)).sort("unit", "id")
    units = sub.get_column("unit").unique(maintain_order=True).to_list()
    unit_to_idx = {u: i for i, u in enumerate(units)}
    unit_tbl = sub.select("unit", "beta1").unique(subset=["unit"], keep="first", maintain_order=True)
    assert unit_tbl["unit"].to_list() == units

    n_variants = sub.height
    unit_idx = torch.tensor(
        sub.get_column("unit").replace_strict(unit_to_idx, return_dtype=pl.Int64).to_numpy(),
        dtype=torch.long,
    )
    n_units = len(units)
    target = torch.tensor(sub["beta"].to_numpy(), dtype=torch.float32)
    weight = torch.tensor(sub["w"].to_numpy(), dtype=torch.float32)
    rows = torch.arange(n_variants, dtype=torch.long)

    phenotypes = torch.zeros(n_variants, n_units, dtype=torch.float32)
    phenotypes[rows, unit_idx] = target
    if weighted_mask:
        phenotype_mask = train_mask(weight, unit_idx, n_units)
    else:
        phenotype_mask = torch.zeros(n_variants, n_units, dtype=torch.bool)
        phenotype_mask[rows, unit_idx] = True

    return {
        "annotations": torch.tensor(sub.select(anno_cols).to_numpy(), dtype=torch.float32),
        "variant_sample_idx": rows,
        "variant_gene_idx": unit_idx,
        "phenotypes": phenotypes,
        "phenotype_mask": phenotype_mask,
        "genes": units,
        "n_genes": n_units,
        # one "sample" is one variant
        "n_samples": n_variants,
        "target": target,
        "weight": weight,
        "beta1": torch.tensor(unit_tbl["beta1"].to_numpy(), dtype=torch.float32),
    }


def make_batches(df, units_by_role, anno_cols):
    """`(batch_dict, betas, standardize_dict)`: the train and val batches of `units_by_role`
    ({"train": units, "val": units}), annotations scaled with factors fitted on the train batch,
    and the train units' anchors."""
    batch_dict = {
        role: make_batch(df, units_by_role[role], anno_cols, weighted_mask=(role == "train"))
        for role in ("train", "val")
    }
    batch_dict, standardize_dict = standardize_batches(batch_dict, anno_cols)
    betas = batch_dict["train"]["beta1"].clone()
    return batch_dict, betas, standardize_dict


class OneBatchDataset(torch.utils.data.Dataset):
    """A dataset of one item, the full batch."""

    def __init__(self, batch):
        self.batch = batch

    def __len__(self):
        return 1  # only one batch

    def __getitem__(self, idx):
        return self.batch  # always return the same batch


def make_single_batch_dataloader(batch):
    # batch_size None: the dataset returns the batch dict itself
    return torch.utils.data.DataLoader(OneBatchDataset(batch), batch_size=None, shuffle=False)


# the per-variant entries of a batch (one row per variant); the rest are per unit or
# per batch
PER_VARIANT_KEYS = (
    "annotations",
    "variant_gene_idx",
    "phenotypes",
    "phenotype_mask",
    "target",
    "weight",
)


class GeneBatches(torch.utils.data.IterableDataset):
    """Mini-batches of units from a full batch of `make_batch`: each epoch the units are
    shuffled (with torch's global RNG, so seeded runs repeat) and dealt into batches of
    `genes_per_batch`, each holding all variants of its units.

    A mini-batch has the full batch's layout: the unit axis of `phenotypes` /
    `phenotype_mask`, `beta1` and `genes` stay whole, only the rows are subset. The
    train mask holds w_k / W_j, so the training loss of a mini-batch is the mean of
    its units' IVW terms, an unbiased estimate of the full-batch loss.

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
        sub.update(variant_sample_idx=torch.arange(n, device=rows.device), n_samples=n)
        return sub

    def __iter__(self):
        perm = torch.randperm(self.batch["n_genes"])
        for genes in perm.split(self.genes_per_batch):
            yield self.subset(self.rows(genes))


def make_gene_batch_dataloader(batch: dict, genes_per_batch: int, device=None):
    return torch.utils.data.DataLoader(
        GeneBatches(batch, genes_per_batch, device), batch_size=None
    )
