"""The shared table of PERLoF on all coding SNVs: per (SNV, gene) the cross-fitted score and every model input.

Joins the coding annotation rows (coding_snvs.py) with their scores (score_perlof.py) and writes
one parquet per chromosome, with a manifest and md5 checksums:

    chrom, pos, ref, alt, id, region,
    perlof        the cross-fitted score: training genes scored by the fold model that held them
                  out, all other genes by the full model (what every paper figure uses, and what
                  `perlof-predict` gives with the released bundle of all 24 models)
    model, is_training_row, in_training_gene, id_in_training_data
    <model inputs> exactly as the models read them: the annotation pipeline's filled values and
                  their `_is_na` flags; a consequence column the annotation lacks is 0, nulls are 0

    python utils/precompute_coding_SNVs/build_release_table.py \\
        --exp-dir EXP_DIR --annotations CODING_ANNOTATION.parquet --scores SCORES.parquet \\
        --output perlof_coding_snvs_<model>_gencode47
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import polars as pl

REPO_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_DIR / "scripts"))

KEY = ["id", "region"]
VARIANT = ["chrom", "pos", "ref", "alt"]
SCORE_COLS = {"score": "perlof"}
FLAG_COLS = ["model", "is_training_row", "in_training_gene", "id_in_training_data"]


def model_inputs(exp_dir, name="crossfit"):
    """The annotation columns the ensemble's models read, in their order."""
    import sumstats_crossfit as sc  # needs torch: only here

    config = sc.load_config(Path(exp_dir) / "config.yaml")
    members = config.get("ensemble_of") or [exp_dir]
    return sc.model_annotations(Path(members[0]) / name)


def release_frame(annotations: pl.LazyFrame, scores: pl.LazyFrame, inputs) -> pl.LazyFrame:
    """The release rows: annotation rows joined 1:1 with their scores on (id, region)."""
    present = set(annotations.collect_schema().names())
    missing = [c for c in inputs if c not in present and not c.startswith("consequence_")]
    if missing:
        raise ValueError(f"model inputs missing from the annotations: {missing}")
    feats = [
        (pl.col(c).fill_null(0) if c in present else pl.lit(0, dtype=pl.Float32)).alias(c) for c in inputs
    ]
    return (
        annotations.select(*VARIANT, *KEY, *feats)
        .join(
            scores.select(*KEY, *SCORE_COLS, *FLAG_COLS).rename(SCORE_COLS),
            on=KEY, how="left", validate="1:1", nulls_equal=True, maintain_order="left",
        )
        .select(*VARIANT, *KEY, *SCORE_COLS.values(), *FLAG_COLS, *inputs)
    )


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def write_release(frame: pl.LazyFrame, output: Path, meta: dict, row_group_size=250_000):
    """One parquet per chromosome, `MANIFEST.json` (meta, columns, rows per file) and `md5sums.txt`."""
    output.mkdir(parents=True, exist_ok=False)
    chroms = frame.select(pl.col("chrom").unique(maintain_order=True)).collect()["chrom"].to_list()
    files = {}
    for chrom in chroms:
        path = output / f"perlof_coding_snvs_{chrom}.parquet"
        frame.filter(pl.col("chrom") == chrom).sink_parquet(path, row_group_size=row_group_size)
        n = pl.scan_parquet(path).select(pl.len(), pl.col("perlof").null_count()).collect().row(0)
        if n[1]:
            raise ValueError(f"{path.name}: {n[1]} rows without a score")
        files[path.name] = n[0]
    schema = pl.scan_parquet(next(iter(output.glob("*.parquet")))).collect_schema() if files else {}
    manifest = {**meta, "columns": {c: str(t) for c, t in schema.items()}, "rows": files,
                "total_rows": sum(files.values())}
    (output / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "md5sums.txt").write_text("".join(f"{_md5(output / f)}  {f}\n" for f in sorted(files)))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--exp-dir", type=Path, required=True, help="the ensemble experiment dir score_perlof.py used")
    p.add_argument("--name", default="crossfit")
    p.add_argument("--annotations", type=Path, required=True, help="coding annotation rows (coding_snvs.py)")
    p.add_argument("--scores", type=Path, required=True, help="score_perlof.py output for those rows")
    p.add_argument("--output", type=Path, required=True, help="directory to write (must not exist)")
    p.add_argument("--model-label", default="perlof_leakyt")
    p.add_argument("--annotation-version", default="VEP 113, GENCODE 47, GRCh38")
    args = p.parse_args()
    inputs = model_inputs(args.exp_dir, args.name)
    frame = release_frame(pl.scan_parquet(args.annotations), pl.scan_parquet(args.scores), inputs)
    meta = {"model": args.model_label, "experiment": str(args.exp_dir), "annotation": args.annotation_version,
            "model_inputs": inputs}
    manifest = write_release(frame, args.output, meta)
    print(f"Wrote {args.output}: {manifest['total_rows']:,} rows in {len(manifest['rows'])} files")


if __name__ == "__main__":
    main()
