#!/usr/bin/env python3
"""Positive control: how well each score does AVI's own task, rare vs common, on the AVI
validation variants (balanced, validation chromosomes), overall and per consequence class.

    python positive_control.py --val-scores avi_coding=A/val_scores.parquet avi_genes246=B/val_scores.parquet \\
        --training-table avi_training.parquet --perlof-scores PERLOF_DIR/exonic_snvs_gencode47_scores.parquet \\
        --out control.parquet

`--val-scores`: `select_ensemble.py score` on the val_balanced rows of the training table. The raw AVI
score (alphagenome_avi) and PERLoF's scores come from the coding SNV table, so the comparison is on the
validation SNVs that have both (indels and the intron flanks are not in it). Writes per class and score:
n, fraction rare, AUROC, AUPRC.
"""

import argparse
import sys
from pathlib import Path

import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binary_objective import auroc, average_precision  # noqa: E402

CODING = "${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/annotation/exonic_snvs_gencode47/coding_vep_annotations_processed_cadd_fill_na.parquet"
CLASS_COLS = ["loftee_hc", "consequence_missense_variant", "consequence_synonymous_variant"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--val-scores", nargs="+", required=True, metavar="NAME=PARQUET")
    p.add_argument("--training-table", required=True)
    p.add_argument("--perlof-scores", required=True, help="(id, region, score) of PERLoF on the coding SNVs")
    p.add_argument("--coding", default=CODING, help="the coding SNV annotation with alphagenome_avi")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    v = (
        pl.scan_parquet(args.training_table).filter(pl.col("val_balanced"))
        .select("id", "region", "label", *CLASS_COLS).collect()
    )
    names = []
    for item in args.val_scores:
        name, path = item.split("=", 1)
        v = v.join(pl.read_parquet(path).select("id", "region", pl.col(name)), on=["id", "region"], how="left")
        names.append(name)
    keys = v.lazy().select("id", "region")
    raw = (
        pl.scan_parquet(args.coding).filter(pl.col("alphagenome_avi_is_na") == 0)
        .select("id", "region", "alphagenome_avi").join(keys, on=["id", "region"], how="semi").collect()
    )
    perlof = (
        pl.scan_parquet(args.perlof_scores).select("id", "region", pl.col("score").alias("perlof"))
        .join(keys, on=["id", "region"], how="semi").collect()
    )
    scores = [*names, "alphagenome_avi", "perlof"]
    d = v.join(raw, on=["id", "region"], how="inner").join(perlof, on=["id", "region"], how="inner").drop_nulls(scores)
    cls = (
        pl.when(pl.col("loftee_hc") == 1).then(pl.lit("LOFTEE HC"))
        .when(pl.col("consequence_missense_variant") == 1).then(pl.lit("Missense"))
        .when(pl.col("consequence_synonymous_variant") == 1).then(pl.lit("Synonymous"))
        .otherwise(pl.lit("Other"))
    )
    d = d.with_columns(cls.alias("class"))
    rows = []
    for name, sub in [("All", d), *[(c, d.filter(pl.col("class") == c)) for c in ["LOFTEE HC", "Missense", "Synonymous"]]]:
        y = torch.tensor(sub["label"].to_numpy())
        for s in scores:
            x = torch.tensor(sub[s].to_numpy()).double()
            rows.append({"class": name, "score": s, "n": sub.height, "frac_rare": float(y.float().mean()),
                         "auroc": float(auroc(x, y)), "auprc": float(average_precision(x, y))})
    out = pl.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(args.out)
    with pl.Config(tbl_rows=-1, float_precision=4):
        print(out)


if __name__ == "__main__":
    main()
