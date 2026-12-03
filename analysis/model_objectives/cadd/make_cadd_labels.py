"""Build the CADD-objective training table: CADD v1.7's training variants with CADD's labels, PERLoF's
features and the splits of the three arms.

Inputs:
- --labels: cadd_labels.parquet of cadd_variants.py (one row per CADD training line: id, label 1
  simulated / 0 human-derived, CADD's gene and consequence);
- --annotations: the CADD variants processed by utils/annotation (cadd_annotation_config.yaml; one
  row per variant and gene, fill_na).

Steps:
1. The annotation columns: PERLoF's 58 features and, for arm A, every other consequence_* column (the
   non-coding VEP terms). A consequence column that is null is set to 0: the partitioned pipeline
   leaves a consequence that does not occur in a part as null there. Any other null feature is an
   error.
2. One annotation row per variant and arm, as CADD trains on one line per variant. The rule: the row
   of CADD's own gene (GeneID of its chosen line) where there is one, else the most severe
   consequence (VEP order, as make_avi_labels.py), ties broken by gene id.
   - arm_a_row: the rule over all of the variant's rows (arm A). Variants without a gene
     (intergenic) have one row.
   - is_coding: the rule over the variant's coding rows only (a coding consequence or a LOFTEE call,
     `perlof.release.is_coding`, PERLoF's coding definition; as make_avi_labels.py); arms B and C.
     A variant without a coding row has none.
   Usually both pick the same row. Where they differ (arm A's row is not coding, e.g. CADD's gene
   is one where the variant is intronic), the variant has two rows, one per flag.
   The label rows keep their duplicates: the 79,186 variants in both CADD classes enter twice, once
   per label, as in CADD's training matrix.
3. in_perlof_genes: the row's gene is one of PERLoF's 246 training genes.
4. Validation: 10% of the genes outside PERLoF's 246 (seed 0), and for variants without a gene 10% of
   the 1-Mb blocks (seed 0), both drawn from arm A's rows (so arm A's splits do not depend on the
   coding rows); a row is in validation if its gene / block is. A coding row whose gene has no arm A
   row is never in validation. PERLoF's genes are never in validation, so arm C trains on all their
   coding variants and is validated on the same set as arm B (as the AVI arms).
   - train_all / val_all: arm A (arm_a_row);
   - train_coding / val_coding: arm B (is_coding); arm C validates on val_coding too;
   - train_genes246: arm C (train_coding and in_perlof_genes).

Writes --out (parquet) and prints the counts per arm, split, label and consequence class.

    python analysis/model_objectives/cadd/make_cadd_labels.py \\
        --labels ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd/annotation/cadd_labels.parquet \\
        --annotations ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd/annotation/vep_annotations_processed_cadd_fill_na.parquet \\
        --out ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd/cadd_training.parquet
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

from perlof.release import CODING_COLUMNS, is_coding
from perlof.sumstats_data import annotation_columns

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avi.make_avi_labels import CLASSES, SEVERITY  # noqa: E402

CHROMS = [f"chr{c}" for c in [*range(1, 23), "X", "Y"]]
VAL_FRACTION = 0.1
BLOCK = 1_000_000
ANNOTATION_DIR = "${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd/annotation"


def extra_consequences(schema, features):
    """The consequence_* columns of the annotations that are not PERLoF features (arm A)."""
    return sorted(c for c in schema if c.startswith("consequence_") and c not in features)


def sample(values, fraction, seed):
    """A random `fraction` of the unique `values` (sorted first, so the draw is reproducible)."""
    values = np.sort(np.asarray(values))
    rng = np.random.default_rng(seed)
    return set(values[rng.random(len(values)) < fraction].tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", default=f"{ANNOTATION_DIR}/cadd_labels.parquet")
    p.add_argument("--annotations", default=f"{ANNOTATION_DIR}/vep_annotations_processed_cadd_fill_na.parquet")
    p.add_argument("--out", required=True, help="output parquet")
    p.add_argument(
        "--perlof-genes",
        default="${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/perlof_search/p29_permask_balanced_hcz3_r0/crossfit/gene_folds.parquet",
    )
    p.add_argument(
        "--feature-table",
        default="${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/perlof_final/training_table.parquet",
        help="a PERLoF training table: its annotation columns are the features written (default: PERLoF p29's 58, a superset of perlof_leakyt's 47)",
    )
    args = p.parse_args()

    features = annotation_columns(args.feature_table)
    perlof_genes = set(pl.read_parquet(args.perlof_genes)["base_gene"].unique())
    schema = pl.scan_parquet(args.annotations).collect_schema()
    missing = [c for c in features if c not in schema]
    if missing:
        raise ValueError(f"PERLoF features missing in {args.annotations}: {missing}")
    extra = extra_consequences(schema, features)
    severity = [c for c in SEVERITY if c in schema]
    meta = ["id", "chrom", "pos", "ref", "alt", "region", "cadd_raw", "cadd_phred"]
    coding_cols = [c for c in CODING_COLUMNS if c in schema]
    columns = list(dict.fromkeys(meta + features + extra + severity + coding_cols))
    print(f"{len(features)} PERLoF features + {len(extra)} extra consequence columns (arm A): {extra}", flush=True)

    # 1. annotations, consequence nulls -> 0
    consequence = [c for c in columns if c.startswith("consequence_")]
    ann = pl.scan_parquet(args.annotations).select(columns).with_columns(
        [pl.col(c).fill_null(0) for c in consequence]
    ).collect()
    nulls = {c: n for c, n in ann.select(pl.col(features + extra).null_count()).row(0, named=True).items() if n}
    if nulls:
        raise ValueError(f"null features after filling the consequence columns: {nulls}")
    print(f"annotations: {ann.height:,} rows, {ann['id'].n_unique():,} variants", flush=True)

    # 2. one row per variant and arm: CADD's gene, else the most severe consequence, then gene id;
    #    over all rows (arm A) and over the coding rows (arms B, C)
    labels = pl.read_parquet(args.labels)
    cadd_gene = labels.group_by("id").agg(pl.col("cadd_gene_id").drop_nulls().min())
    rank = pl.lit(len(severity))
    for i, c in reversed(list(enumerate(severity))):
        rank = pl.when(pl.col(c).cast(pl.Int8) == 1).then(i).otherwise(rank)
    ann = (
        ann.with_columns(is_coding(ann.columns).alias("_coding_row"))
        .with_row_index("_row")
        .join(cadd_gene, on="id", how="left")
        .with_columns(
            (pl.col("region") == pl.col("cadd_gene_id")).fill_null(False).alias("_cadd_gene"),
            rank.alias("_sev"),
        )
        .sort("id", pl.col("_cadd_gene").not_(), "_sev", "region", nulls_last=True)
    )
    pick_a = ann.unique("id", keep="first", maintain_order=True)
    pick_coding = ann.filter(pl.col("_coding_row")).unique("id", keep="first", maintain_order=True)
    ann = ann.with_columns(
        pl.col("_row").is_in(pick_a["_row"].implode()).alias("arm_a_row"),
        pl.col("_row").is_in(pick_coding["_row"].implode()).alias("is_coding"),
    ).filter(pl.col("arm_a_row") | pl.col("is_coding"))
    print(
        f"one row per variant: {pick_a.height:,} (arm A), on CADD's gene {pick_a['_cadd_gene'].sum():,}; "
        f"variants with a coding row {pick_coding.height:,}, of which on CADD's gene {pick_coding['_cadd_gene'].sum():,} "
        f"and not arm A's row {(~ann['arm_a_row']).sum():,}",
        flush=True,
    )
    ann = ann.drop("cadd_gene_id", "_cadd_gene", "_sev", "_row", "_coding_row")

    d = labels.select("id", "label", "kind", "cadd_consequence", "cadd_gene_id").join(ann, on="id", how="inner")
    n_a = d["arm_a_row"].sum()
    if n_a != labels.height:
        raise ValueError(f"{labels.height - n_a:,} label rows without annotation")

    # 3. PERLoF genes
    d = d.with_columns(
        pl.col("region").is_in(list(perlof_genes)).fill_null(False).alias("in_perlof_genes"),
        (pl.col("chrom") + ":" + (pl.col("pos") // BLOCK).cast(pl.String)).alias("_block"),
    )

    # 4. splits, drawn from arm A's rows
    a = d.filter(pl.col("arm_a_row"))
    genes = a.filter(pl.col("region").is_not_null() & ~pl.col("in_perlof_genes"))["region"].unique()
    val_genes = sample(genes.to_numpy(), VAL_FRACTION, 0)
    blocks = a.filter(pl.col("region").is_null())["_block"].unique()
    val_blocks = sample(blocks.to_numpy(), VAL_FRACTION, 0)
    val = pl.col("region").is_in(list(val_genes)).fill_null(False) | (
        pl.col("region").is_null() & pl.col("_block").is_in(list(val_blocks))
    )
    d = d.with_columns(val.alias("_val")).with_columns(
        (pl.col("_val") & pl.col("arm_a_row")).alias("val_all"),
        (~pl.col("_val") & pl.col("arm_a_row")).alias("train_all"),
        (pl.col("_val") & pl.col("is_coding")).alias("val_coding"),
        (~pl.col("_val") & pl.col("is_coding")).alias("train_coding"),
        (~pl.col("_val") & pl.col("is_coding") & pl.col("in_perlof_genes")).alias("train_genes246"),
    )
    if d.filter(pl.col("in_perlof_genes") & pl.col("_val")).height:
        raise AssertionError("a PERLoF training gene is in validation")
    d = d.drop("_block", "_val")
    print(f"val genes {len(val_genes):,} of {genes.len():,} (outside PERLoF's 246); val blocks {len(val_blocks):,} of {blocks.len():,}")

    order = {c: i for i, c in enumerate(CHROMS)}
    d = d.with_columns(pl.col("chrom").replace_strict(order, default=99).alias("_c")).sort(
        "_c", "pos", "ref", "alt", "label", "region", nulls_last=True
    ).drop("_c")
    front = [
        "id", "chrom", "pos", "ref", "alt", "region", "label", "kind", "cadd_consequence", "cadd_gene_id",
        "cadd_raw", "cadd_phred", "arm_a_row", "is_coding", "in_perlof_genes",
        "train_all", "val_all", "train_coding", "val_coding", "train_genes246",
    ]
    d = d.select(front + features + extra)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    d.write_parquet(args.out)
    print(f"wrote {d.height:,} rows x {d.width} columns to {args.out}")

    cls = pl.when(pl.col("loftee_hc") == 1).then(pl.lit("pLoF (HC)"))
    for name, c in list(CLASSES.items())[1:]:
        cls = cls.when(pl.col(c) == 1).then(pl.lit(name))
    cls = cls.otherwise(pl.lit("other")).alias("class")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        rows = []
        for arm, col in [
            ("A train", "train_all"), ("A val", "val_all"), ("B train", "train_coding"),
            ("B/C val", "val_coding"), ("C train", "train_genes246"),
        ]:
            rows.append(d.filter(pl.col(col)).with_columns(cls).group_by("class", "label").len().with_columns(pl.lit(arm).alias("set")))
        print("rows by set, class and label:")
        print(pl.concat(rows).pivot(on="label", index=["set", "class"], values="len").sort("set", "class"))
        print("rows by set and kind:")
        print(pl.DataFrame([
            {"set": col, "SNV": int(d.filter(pl.col(col) & (pl.col("kind") == "SNV")).height),
             "InDel": int(d.filter(pl.col(col) & (pl.col("kind") == "InDel")).height),
             "genes": int(d.filter(pl.col(col))["region"].n_unique())}
            for col in ["train_all", "val_all", "train_coding", "val_coding", "train_genes246"]
        ]))


if __name__ == "__main__":
    main()
