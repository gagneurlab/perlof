"""Adds REVEL and popEVE to the benchmark annotation files of configs/deeprvat_benchmarks.yaml
that lack them (ProteinGym, ClinVar, the songlab sets, COSMIC; the Genebass master table has
them from ukbbgym), so they are among the scores every benchmark compares
(benchmarks.SCORE_FILES).

As the master table holds them (ukbbgym's utils/annotations/add_more_annotations.py,
step1b_revel and step1e_popeve, and fill_null_defaults.yaml):

* REVEL v1.3 is per transcript: transcript -> gene (region) from the GENCODE GTF, max per
  (variant, gene). A variant whose REVEL transcripts all lack in the GTF (retired transcripts)
  gets the max over its transcripts.
* popEVE (v1.1, GRCh38 VCF) is per (chrom, pos, ref, alt).
* A variant without a value gets the least deleterious one (REVEL 0, popEVE 2.521) and
  `<score>_is_na` = 1, as in the *_fill_na annotation.

Each file is rewritten in place; the original is kept as <name>_before_revel_popeve.parquet
(as the _before_vesm copies). Files that have both scores are skipped. Run from the repo root
on the cluster (writes ${PERLOF_DATA}/project, ~5 min):

    python analysis/benchmarks/add_revel_popeve.py
"""

import argparse
import os
from pathlib import Path

import polars as pl
import yaml

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs" / "deeprvat_benchmarks.yaml"
REVEL = "${PERLOF_DATA}/project/ukbbgym/annotation_files/revel/revel_with_transcript_ids"
POPEVE = "${PERLOF_DATA}/raw/popEVE/grch38_popEVE_ukbb_20250715.vcf.gz"
GTF = "${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/annotation/reference/gencode.v47.annotation.gtf.gz"
FILES = ("proteingym", "clinvar", "gpn_star_anno", "cosmic_anno")
FILL = {"revel_score": 0.0, "popeve": 2.521}
COORDS = ["chrom", "pos", "ref", "alt"]


def _key_id(key):
    """The `chr`-prefixed id of a file's rows (ProteinGym ids have no prefix)."""
    return pl.concat_str(pl.lit("chr"), pl.col("id")) if key == "proteingym" else pl.col("id")


def benchmark_variants(paths, keys):
    """(id, region, chrom, pos, ref, alt) of every SNV in a gene in the files `keys`, ids
    `chr`-prefixed."""
    parts = pl.col("id").str.split(":")
    return (
        pl.concat(
            pl.scan_parquet(paths[k]).filter(pl.col("region").is_not_null()).select(id=_key_id(k), region="region")
            for k in keys
        )
        .unique()
        .with_columns(
            chrom=parts.list.get(0), pos=parts.list.get(1).cast(pl.Int64),
            ref=parts.list.get(2), alt=parts.list.get(3),
        )
        .filter(pl.col("ref").str.len_chars() == 1, pl.col("alt").str.len_chars() == 1)
        .collect()
    )


def transcript_genes(gtf):
    """(enst_id, region) of every transcript of the GTF, versions stripped."""
    return (
        pl.scan_csv(gtf, separator="\t", comment_prefix="#", has_header=False, quote_char=None,
                    new_columns=["seqname", "source", "feature", "start", "end", "score", "strand", "frame", "attributes"])
        .filter(pl.col("feature") == "transcript")
        .select(
            region=pl.col("attributes").str.extract(r'gene_id "([^".]+)'),
            enst_id=pl.col("attributes").str.extract(r'transcript_id "([^".]+)'),
        )
        .unique()
        .collect()
    )


def revel(variants, revel_path, gtf):
    """(id, region, revel_score) of `variants`: max over the REVEL transcripts of the gene,
    else over all transcripts of the variant."""
    rev = (
        pl.scan_csv(revel_path, null_values=["."], schema_overrides={"chr": pl.Utf8, "grch38_pos": pl.Utf8})
        .filter(pl.col("grch38_pos").is_not_null())
        .select(
            chrom=pl.concat_str(pl.lit("chr"), pl.col("chr")), pos=pl.col("grch38_pos").cast(pl.Int64),
            ref="ref", alt="alt", revel_score=pl.col("REVEL").cast(pl.Float64),
            enst_id=pl.col("Ensembl_transcriptid").str.split(";"),
        )
        .join(variants.select(COORDS).unique().lazy(), on=COORDS, how="semi")
        .explode("enst_id")
        .with_columns(pl.col("enst_id").str.split(".").list.first())
        .collect()
    )
    per_gene = (
        rev.join(transcript_genes(gtf), on="enst_id", how="inner")
        .group_by(*COORDS, "region")
        .agg(pl.col("revel_score").max())
    )
    any_gene = rev.group_by(COORDS).agg(revel_any=pl.col("revel_score").max())
    return (
        variants.join(per_gene, on=[*COORDS, "region"], how="left")
        .join(any_gene, on=COORDS, how="left")
        .select("id", "region", revel_score=pl.coalesce("revel_score", "revel_any"))
    )


def popeve(variants, popeve_path):
    """(id, region, popeve) of `variants`, by (chrom, pos, ref, alt)."""
    vcf = (
        pl.scan_csv(popeve_path, separator="\t", comment_prefix="##", schema_overrides={"#CHROM": pl.Utf8, "POS": pl.Int64})
        .select(
            chrom=pl.concat_str(pl.lit("chr"), pl.col("#CHROM").str.replace(r"^chr", "")), pos="POS", ref="REF", alt="ALT",
            popeve=pl.col("INFO").str.extract(r"(?:^|;)popEVE=([^;]+)").cast(pl.Float64),
        )
        .join(variants.select(COORDS).unique().lazy(), on=COORDS, how="semi")
        .unique(COORDS, keep="first")
        .collect()
    )
    return variants.join(vcf, on=COORDS, how="left").select("id", "region", "popeve")


def merge(key, path, scores):
    """Rewrites `path` with the FILL scores it lacks (Float32, filled) and their `_is_na`
    flags (Int8), joined from `scores` on (id, region); the original is renamed to
    <name>_before_revel_popeve.parquet."""
    path = Path(path)
    lf = pl.scan_parquet(path)
    names = lf.collect_schema().names()
    new = [a for a in FILL if a not in names]
    n_rows = lf.select(pl.len()).collect().item()
    tmp = path.with_name(f"{path.stem}.tmp_revel_popeve.parquet")
    (
        lf.with_columns(_key_id=_key_id(key))
        .join(scores.lazy().select(pl.col("id").alias("_key_id"), "region", *new),
              on=["_key_id", "region"], how="left", maintain_order="left")
        .drop("_key_id")
        .with_columns(
            *[pl.col(a).is_null().cast(pl.Int8).alias(f"{a}_is_na") for a in new],
            *[pl.col(a).fill_null(FILL[a]).cast(pl.Float32) for a in new],
        )
        .sink_parquet(tmp)
    )
    written = pl.scan_parquet(tmp)
    assert written.select(pl.len()).collect().item() == n_rows, f"{tmp}: row count changed"
    rated = written.select(*[(pl.col(f"{a}_is_na") == 0).sum().alias(a) for a in new]).collect().row(0, named=True)
    os.replace(path, path.with_name(f"{path.stem}_before_revel_popeve.parquet"))
    os.replace(tmp, path)
    print(f"{key}: {path} ({n_rows} rows), rated: {rated}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default=CONFIG)
    args = parser.parse_args()
    paths = yaml.safe_load(open(args.config))["paths"]

    todo = [k for k in FILES if not set(FILL) <= set(pl.scan_parquet(paths[k]).collect_schema().names())]
    print("have REVEL and popEVE already:", [k for k in FILES if k not in todo])
    if not todo:
        return
    variants = benchmark_variants(paths, todo)
    print(f"{variants.height} (id, region) SNVs in genes, {variants.select(COORDS).n_unique()} variants")
    scores = revel(variants, REVEL, GTF).join(popeve(variants, POPEVE), on=["id", "region"], how="full", coalesce=True)
    assert not scores.select(pl.struct("id", "region").is_duplicated().any()).item(), "duplicate (id, region)"
    for k in todo:
        merge(k, paths[k], scores)


if __name__ == "__main__":
    main()
