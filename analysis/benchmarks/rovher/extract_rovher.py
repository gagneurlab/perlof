"""Streams RovHer's released scores (All_RovHer_Scores.txt.gz, Zenodo 10.5281/zenodo.21908110;
Pang et al., Nat Genet 58:2502, 2026) into a parquet keyed like our benchmark tables.

The file is ~80M rows, so it is read in chunks: on a laptop (3 GB RAM) only the rows of the
ids in `--ids` are kept; on the cluster `--all` keeps everything. Per-gene moments (n, sum, sum
of squares over every row of the file) are accumulated in the same pass, for the between- vs
within-gene variance split of `rovher_vs_perlof.py`.

Output columns: id (chr-prefixed chr:pos:ref:alt), rovher_gene, rovher (as released; the
direction is checked downstream, see `rovher_vs_perlof.py`), plus any extra columns of the
file (e.g. AF) lower-cased.

    python analysis/benchmarks/rovher/extract_rovher.py \
        --scores benchmarks/rovher/All_RovHer_Scores.txt.gz \
        --ids analysis/paper_figures/data/all_scored_variants.parquet \
        --out benchmarks/rovher/rovher_subset.parquet
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def find_col(cols, pattern):
    hits = [c for c in cols if re.search(pattern, c, re.I)]
    if len(hits) != 1:
        raise ValueError(f"expected one column matching {pattern!r}, got {hits} of {list(cols)}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--ids", nargs="*", default=[], help="parquet files with an `id` column (chr-prefixed or not)")
    ap.add_argument("--all", action="store_true", help="keep every row (cluster)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunksize", type=int, default=2_000_000)
    a = ap.parse_args()
    if not a.all and not a.ids:
        ap.error("give --ids or --all")

    keep = set()
    for f in a.ids:
        ids = pd.read_parquet(f, columns=["id"])["id"].astype(str)
        keep |= set(ids.str.replace(r"^chr", "", regex=True))
    print(f"{len(keep):,} ids to keep" if keep else "keeping all rows")

    parts, moments, n_rows = [], {}, 0
    reader = pd.read_csv(a.scores, sep="\t", chunksize=a.chunksize, low_memory=False)
    for i, chunk in enumerate(reader):
        if i == 0:
            id_col = find_col(chunk.columns, r"snp|^id$|variant")
            score_col = find_col(chunk.columns, r"rovher")
            gene_col = find_col(chunk.columns, r"^gene($|[._])(?!af)")
            print("columns:", list(chunk.columns), "->", id_col, score_col, gene_col)
        n_rows += len(chunk)
        s = pd.to_numeric(chunk[score_col], errors="coerce")
        g = chunk[gene_col].astype(str)
        agg = pd.DataFrame({"g": g, "s": s, "s2": s * s}).dropna().groupby("g").agg(n=("s", "size"), sum=("s", "sum"), sum2=("s2", "sum"))
        for gene, r in agg.iterrows():
            m = moments.setdefault(gene, np.zeros(3))
            m += r.values
        raw_id = chunk[id_col].astype(str).str.replace(r"^chr", "", regex=True).str.replace("_", ":")
        sel = chunk if a.all else chunk[raw_id.isin(keep).values]
        if len(sel):
            out = sel.rename(columns={score_col: "rovher", gene_col: "rovher_gene"}).copy()
            out["id"] = "chr" + raw_id[sel.index]
            out = out.drop(columns=[id_col])
            out.columns = [c.lower().replace(".", "_") for c in out.columns]
            parts.append(out)
        print(f"chunk {i}: {n_rows:,} rows read, {sum(len(p) for p in parts):,} kept", flush=True)

    res = pd.concat(parts, ignore_index=True)
    res["rovher"] = pd.to_numeric(res["rovher"], errors="coerce")
    res.to_parquet(a.out, index=False)
    mom = pd.DataFrame.from_dict(moments, orient="index", columns=["n", "sum", "sum2"]).rename_axis("rovher_gene").reset_index()
    mom.to_parquet(Path(a.out).with_name(Path(a.out).stem + "_gene_moments.parquet"), index=False)
    print(f"done: {n_rows:,} rows in the file, {len(res):,} written to {a.out}; {len(mom):,} genes in the moments")


if __name__ == "__main__":
    main()
