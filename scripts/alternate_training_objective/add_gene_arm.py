#!/usr/bin/env python3
"""Add the arm "coding variants of a PERLoF model's training genes" to an AVI or CADD training table,
for another gene set than the one the table was built with (PERLoF p29's 246 genes), and write the
table with the new columns to --out.

The genes are those of the units of --genes-from (a PERLoF training table, `unit` = gene|phenocode).
The new columns follow the rules of the table's builder exactly, only with these genes:
- in_<name>_genes: the variant's gene (`region`) is one of them;
- AVI (make_avi_labels.py): <name>_d{k} (k = 0..9), as b_d{k}: the training chromosomes' variants of
  the genes, balanced within every stratum with dataset seed k;
- CADD (make_cadd_labels.py): train_<name>_genes, as train_genes246: the coding variants of the genes
  outside validation (refused if any of the genes is in validation).
The table's row order is kept, which the resamples depend on; as a check, b_d{k} / train_genes246 are
rebuilt from in_perlof_genes the same way and must equal the stored columns.

    python scripts/alternate_training_objective/add_gene_arm.py avi \\
        --table .../avi/avi_training.parquet --out .../avi/avi_training_leakyt.parquet \\
        --genes-from .../experiments/perlof_leakyt/training_table.parquet --name leakyt
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from avi.make_avi_labels import N_DATASETS, balanced  # noqa: E402


def avi_columns(d, genes_col, name):
    stratum, label = d["stratum"].to_numpy(), d["label"].to_numpy()
    train = (d["split"] == "train").to_numpy()
    for k in range(N_DATASETS):
        check = balanced(stratum, label, train & d["in_perlof_genes"].to_numpy(), k)
        if not np.array_equal(check, d[f"b_d{k}"].to_numpy()):
            raise RuntimeError(f"b_d{k} does not rebuild from in_perlof_genes: the row order or the rules changed")
    genes = d[genes_col].to_numpy()
    return [pl.Series(f"{name}_d{k}", balanced(stratum, label, train & genes, k)) for k in range(N_DATASETS)]


def cadd_columns(d, genes_col, name):
    # train_coding, not ~val_all: a coding row that is not arm A's row has val_all false even in a validation gene
    check = d["train_coding"] & d["in_perlof_genes"]
    if not check.equals(d["train_genes246"]):
        raise RuntimeError("train_genes246 does not rebuild from in_perlof_genes")
    n_val = (d[genes_col] & (d["val_all"] | d["val_coding"])).sum()
    if n_val:
        raise ValueError(f"{n_val} variants of the genes are in validation: the arm would not be validated on unseen genes")
    return [(d["train_coding"] & d[genes_col]).alias(f"train_{name}_genes")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("objective", choices=["avi", "cadd"])
    p.add_argument("--table", required=True, help="the training table of make_avi_labels.py / make_cadd_labels.py")
    p.add_argument("--genes-from", required=True, help="a PERLoF training table: its units' genes")
    p.add_argument("--name", required=True, help="names the new columns, e.g. leakyt")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    units = pl.read_parquet(args.genes_from, columns=["unit"])["unit"].unique()
    genes = sorted({u.split("|")[0] for u in units})
    d = pl.read_parquet(args.table)
    genes_col = f"in_{args.name}_genes"
    d = d.with_columns(pl.col("region").is_in(genes).fill_null(False).alias(genes_col))
    new = (avi_columns if args.objective == "avi" else cadd_columns)(d, genes_col, args.name)
    d = d.with_columns(new)
    if Path(args.out).resolve() == Path(args.table).resolve():
        raise ValueError("--out must be a new file")
    d.write_parquet(args.out)

    print(f"{len(genes)} genes of {args.genes_from}; {d.filter(pl.col(genes_col))['region'].n_unique()} of them in the table")
    for s in new:
        col = s.name
        sel = d.filter(pl.col(col))
        print(f"{col}: {sel.height:,} variants, {sel['label'].mean():.3f} label 1, {sel['region'].n_unique()} genes")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
