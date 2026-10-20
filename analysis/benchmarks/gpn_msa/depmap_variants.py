"""Every possible SNV of the DepMap-labelled genes (Fig. 2h) as input for the annotation
pipeline.

Genes: the paper's set (gnomAD v2 genes in songlab's GPN-MSA gene-score file, not
overlapping another gene), labelled essential (> 1000 dependent cell lines) or
non-essential (none), on chr1-22. For each gene's canonical transcript (gnomAD v2), all
3 alternate alleles at each position of `depmap.region` (see the config), in two
groups: `exon_splice` (exons +/- 2 bp) and `intron` (the rest).

    <depmap.annotation_dir>/genes.parquet             gene table, with split and n_snvs
    <depmap.annotation_dir>/variant_metadata.parquet  id, chrom, pos, ref, alt
    <depmap.annotation_dir>/variant_groups.parquet    id, gene, group
    <depmap.annotation_dir>/annotation_config.yaml    run config, restricted to these genes

Then run the annotation pipeline from <depmap.annotation_dir> as in prepare_variants.py.
`--dry-run` only counts the SNVs of each region mode (needs just the GTF).

    python depmap_variants.py [--config ../../../configs/gpn_msa_benchmarks.yaml] [--dry-run]
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from deeprvat2_sumstats.vep_benchmarks import (
    depmap_gene_table,
    depmap_n_dependent,
    enumerate_snvs,
    interval_mask,
    read_constraint,
    read_gtf,
    variant_id,
)
from prepare_variants import write_run_config

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

REPO = Path(__file__).parents[3]
REGIONS = ["all", "exon_splice", "cds_splice"]


def load_genes(data_dir):
    data_dir = Path(data_dir)
    genes = depmap_gene_table(
        pl.read_parquet(
            data_dir / "gpn-msa-hg38-gene-essentiality-scores" / "test.parquet"
        ),
        read_constraint(data_dir / "gnomad.v2.1.1.lof_metrics.by_gene.txt.bgz"),
        depmap_n_dependent(pl.read_csv(data_dir / "CRISPRGeneDependency.csv")),
    )
    genes = genes.filter(
        ~pl.col("is_overlapped"),
        pl.col("essential").is_not_null(),
        pl.col("split").is_not_null(),
    )
    logger.info(
        "Labelled genes: %s",
        dict(
            genes.group_by("split", "essential")
            .len()
            .sort("split", "essential")
            .select(pl.format("{} {}", "split", "essential"), "len")
            .iter_rows()
        ),
    )
    return genes


def transcript_masks(features, region):
    """Per transcript: (chrom, start, end, exon_mask, keep_mask); keep is None for
    `all`."""
    for (tx,), f in features.group_by("transcript"):
        span = f.filter(feature="transcript")
        if span.height != 1:
            logger.warning("%s: %d transcript lines, skipped", tx, span.height)
            continue
        chrom, start, end = span.select("chrom", "start", "end").row(0)
        intervals = {
            feat: f.filter(feature=feat).select("start", "end").rows()
            for feat in ("exon", "CDS")
        }
        exon = interval_mask(start, end, intervals["exon"])
        keep = {
            "all": None,
            "exon_splice": exon,
            "cds_splice": interval_mask(start, end, intervals["CDS"]),
        }[region]
        yield tx, chrom, start, end, exon, keep


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=REPO / "configs" / "gpn_msa_benchmarks.yaml"
    )
    parser.add_argument("--dry-run", action="store_true", help="only count the SNVs")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    dm = config["depmap"]
    if dm["region"] not in REGIONS:
        raise ValueError(
            f"depmap.region must be one of {REGIONS}, got {dm['region']!r}"
        )

    genes = load_genes(config["data_dir"])
    features = read_gtf(dm["gtf_path"], genes["transcript"])
    missing = set(genes["transcript"]) - set(features["transcript"])
    if missing:
        logger.warning(
            "%d transcripts not in the GTF, their genes are dropped", len(missing)
        )

    if args.dry_run:
        counts = {r: 0 for r in REGIONS}
        for region in REGIONS:
            for _, _, start, end, _, keep in transcript_masks(features, region):
                counts[region] += 3 * (end - start + 1 if keep is None else keep.sum())
        for region, n in counts.items():
            logger.info("%-12s %14s SNVs", region, f"{n:,}")
        return

    from pyfaidx import Fasta

    fasta = Fasta(dm["fasta_path"], as_raw=True, sequence_always_upper=True)
    tx_gene = dict(genes.select("transcript", "gene").iter_rows())
    out_dir = Path(dm["annotation_dir"])
    parts_dir = out_dir / "snv_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    for (chrom,), f in features.group_by("chrom"):
        part = parts_dir / f"{chrom}.parquet"
        if part.exists():
            logger.info("have %s", part)
            continue
        snvs = []
        for tx, chrom, start, end, exon, keep in transcript_masks(f, dm["region"]):
            snv = enumerate_snvs(fasta[chrom][start - 1 : end], start, keep)
            group = np.where(
                exon[snv["pos"].to_numpy() - start], "exon_splice", "intron"
            )
            snvs.append(
                snv.with_columns(
                    chrom=pl.lit(chrom),
                    gene=pl.lit(tx_gene[tx]),
                    group=pl.Series(group),
                )
            )
        df = pl.concat(snvs).with_columns(variant_id(config["chrom_prefix"]))
        df.select("id", "chrom", "pos", "ref", "alt", "gene", "group").write_parquet(
            part
        )
        logger.info("%s: %d SNVs of %d transcripts", chrom, df.height, len(snvs))

    parts = pl.scan_parquet(parts_dir / "*.parquet")
    parts.select("id", "chrom", "pos", "ref", "alt").sink_parquet(
        out_dir / "variant_metadata.parquet"
    )
    parts.select("id", "gene", "group").sink_parquet(out_dir / "variant_groups.parquet")
    n_snvs = parts.group_by("gene").agg(n_snvs=pl.len()).collect()
    genes = genes.join(n_snvs, on="gene", how="inner")
    genes.write_parquet(out_dir / "genes.parquet")
    logger.info(
        "Wrote %s: %d genes, %d SNVs", out_dir, genes.height, genes["n_snvs"].sum()
    )

    write_run_config(out_dir)
    run_config_path = out_dir / "annotation_config.yaml"
    run_config = yaml.safe_load(run_config_path.read_text())
    # only the (id, gene) rows of these genes are needed
    run_config.setdefault("gene_filters", {})["genes_to_keep_file"] = str(
        out_dir / "genes.parquet"
    )
    run_config_path.write_text(yaml.safe_dump(run_config, sort_keys=False))


if __name__ == "__main__":
    main()
