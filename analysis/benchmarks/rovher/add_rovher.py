"""Adds RovHer (Pang et al., Nat Genet 58:2502, 2026) to the benchmark annotation files of
configs/deeprvat_benchmarks.yaml (benchmarks.SCORE_FILES), as add_revel_popeve.py does for REVEL
and popEVE, so the existing suite (perlof_benchmarks_data.ipynb) compares it everywhere.

* Input: the full parquet of extract_rovher.py --all (id, rovher_gene, rovher), on the cluster.
* Orientation: the released file holds the raw MARS output (predicted FDR, median ~0.9; the paper's
  'true positive' scale is 1 - FDR, mean 0.103). `rovher` is written as 1 - FDR when the median
  is > 0.5, so higher = more functional, as every score of the suite.
* Joined on the variant id only (RovHer is per variant; the authors dropped variants in > 1 gene).
* A variant without a value (indels, synonymous, non-coding: RovHer scores SNVs of dbNSFP)
  gets the least functional value (the minimum) and rovher_is_na = 1, as in the *_fill_na
  annotation; the suite then penalises it instead of dropping it. For a shared-variant comparison,
  filter rovher_is_na == 0 (rovher_vs_perlof.py does).

Each file is rewritten in place; the original is kept as <name>_before_rovher.parquet. Run from
the repo root on the cluster:

    python analysis/benchmarks/rovher/extract_rovher.py --all \
        --scores ${PERLOF_DATA}/project/g2p_shared_data_not_protected/annotation_data/rovher/All_RovHer_Scores_final_80M.txt \
        --out ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/benchmark_data/rovher/rovher_all.parquet
    python analysis/benchmarks/rovher/add_rovher.py \
        --rovher ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/benchmark_data/rovher/rovher_all.parquet
"""

import argparse
import os
from pathlib import Path

import polars as pl
import yaml

REPO = Path(__file__).resolve().parents[3]
CONFIG = REPO / "configs" / "deeprvat_benchmarks.yaml"
FILES = ("genebass_master", "proteingym", "clinvar", "gpn_star_anno", "cosmic_anno")
COL = "rovher"


def _key_id(key):
    """The `chr`-prefixed id of a file's rows (ProteinGym ids have no prefix)."""
    return pl.concat_str(pl.lit("chr"), pl.col("id")) if key == "proteingym" else pl.col("id")


def load_rovher(path):
    rv = pl.read_parquet(path, columns=["id", "rovher"]).drop_nulls("rovher")
    med = rv["rovher"].median()
    if med > 0.5:
        print(f"RovHer median {med:.4f}: raw FDR scale, writing 1 - score")
        rv = rv.with_columns(rovher=1 - pl.col("rovher"))
    rv = rv.group_by("id").agg(pl.col("rovher").max())
    return rv, rv["rovher"].min()


def merge(key, path, rv, fill):
    path = Path(path)
    lf = pl.scan_parquet(path)
    n_rows = lf.select(pl.len()).collect().item()
    tmp = path.with_name(f"{path.stem}.tmp_rovher.parquet")
    (
        lf.with_columns(_key_id=_key_id(key))
        .join(rv.lazy().rename({"id": "_key_id"}), on="_key_id", how="left", maintain_order="left")
        .drop("_key_id")
        .with_columns(pl.col(COL).is_null().cast(pl.Int8).alias(f"{COL}_is_na"))
        .with_columns(pl.col(COL).fill_null(fill).cast(pl.Float32))
        .sink_parquet(tmp)
    )
    written = pl.scan_parquet(tmp)
    assert written.select(pl.len()).collect().item() == n_rows, f"{tmp}: row count changed"
    rated = written.select((pl.col(f"{COL}_is_na") == 0).sum()).collect().item()
    os.replace(path, path.with_name(f"{path.stem}_before_rovher.parquet"))
    os.replace(tmp, path)
    print(f"{key}: {path} ({n_rows} rows), {rated} rated by RovHer")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--rovher", required=True)
    a = ap.parse_args()
    paths = yaml.safe_load(open(a.config))["paths"]
    todo = [k for k in FILES if COL not in pl.scan_parquet(paths[k]).collect_schema().names()]
    print("have RovHer already:", [k for k in FILES if k not in todo])
    if not todo:
        return
    rv, fill = load_rovher(a.rovher)
    print(f"{rv.height:,} RovHer variants; fill value {fill:.5f}")
    for k in todo:
        merge(k, paths[k], rv, fill)


if __name__ == "__main__":
    main()
