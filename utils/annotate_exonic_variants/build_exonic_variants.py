"""All possible SNVs in the exons of the protein-coding genes of a GENCODE release, for
precomputing PERLoF / PERLoF+ scores.

Regions (`--regions exon`, the default): every exon of every transcript of every protein-coding
gene (chr1-22, X, Y), of any transcript type (protein_coding, nonsense_mediated_decay,
retained_intron, ...), so UTRs and non-coding exons included, each exon extended by `--flank`
bp (default 100) on both sides into the introns (splice sites, splice regions), then merged.
`--regions cds` takes the CDS and stop codons instead (GENCODE's CDS excludes the stop codon,
which can lie in the next exon). Every position in the merged regions with an A/C/G/T
reference base gets its 3 alternative alleles. The coding subset (within `--flank` bp of a CDS
or stop codon) is cds_regions.bed; summary.tsv counts its variants.

`--extra-variants`: parquet files (chrom, pos, ref, alt) whose SNVs are added if not already in
the set, e.g. a cohort's variants outside the regions (deep intronic, lncRNA / pseudogene
exons); summary.tsv counts them.

`--transcripts`: all (default); mane_canonical, mane or canonical keep only the transcripts
with those tags. MANE Select, then canonical, is what VEP's `--pick_order` in utils/annotation
annotates; the variants coding only in other transcripts are annotated against it (intronic,
UTR).

Use the GTF of the GENCODE release of the VEP cache (VEP 113 = GENCODE 47, see
${PERLOF_DATA}/raw/vep/113/homo_sapiens/113_GRCh38/info.txt) so the regions match VEP's transcripts.

Outputs (in `--out-dir`):
  variant_metadata.parquet  chrom, pos (1-based), ref, alt, id = chrom:pos:ref:alt; sorted
                            by chromosome and position; the input of utils/annotation
                            (its `annotation_dir` is this directory)
  regions.bed               the merged regions (0-based, half-open)
  cds_regions.bed           the merged CDS / stop codon regions +- flank (the coding subset)
  summary.tsv               per chromosome: regions, bp, variants, variants in the
                            CDS regions, extra variants

Usage:
  python build_exonic_variants.py --gtf gencode.v47.annotation.gtf.gz \
      --fasta GRCh38.primary_assembly.genome.fa --out-dir OUT [--flank 100] [--regions exon|cds] \
      [--transcripts all|mane_canonical|mane|canonical] [--chroms chr22 ...] \
      [--extra-variants variant_metadata.parquet ...]
"""

import argparse
import gzip
import logging
import sys
from pathlib import Path

import numpy as np
import polars as pl

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s: %(message)s", stream=sys.stdout, level=logging.INFO
)
logger = logging.getLogger(__name__)

CHROMS = [f"chr{c}" for c in [*range(1, 23), "X", "Y"]]
BASES = np.frombuffer(b"ACGT", dtype=np.uint8)
GTF_COLS = ["chrom", "source", "feature", "start", "end", "score", "strand", "frame", "attr"]
FEATURES = {"exon": ["exon", "CDS", "stop_codon"], "cds": ["CDS", "stop_codon"]}
TRANSCRIPT_TAGS = {
    "mane_canonical": ["MANE_Select", "Ensembl_canonical"],
    "mane": ["MANE_Select"],
    "canonical": ["Ensembl_canonical"],
}


def read_features(gtf_path, transcripts="all", chroms=CHROMS):
    """Exon, CDS and stop codon segments (feature, chrom, start, end; 1-based, inclusive) of
    the transcripts of protein-coding genes on `chroms`, of any transcript type.
    `transcripts`: all of them, or those with one of the tags of TRANSCRIPT_TAGS[transcripts]."""
    gtf = pl.read_csv(
        gtf_path,
        separator="\t",
        comment_prefix="#",
        has_header=False,
        new_columns=GTF_COLS,
        quote_char=None,
        infer_schema_length=0,  # all columns as strings
    )
    attr = pl.col("attr")
    feats = gtf.filter(
        pl.col("feature").is_in(FEATURES["exon"])
        & pl.col("chrom").is_in(list(chroms))
        & attr.str.contains('gene_type "protein_coding"', literal=True)
    )
    if transcripts != "all":
        feats = feats.filter(
            pl.any_horizontal(
                [attr.str.contains(f'tag "{t}"', literal=True) for t in TRANSCRIPT_TAGS[transcripts]]
            )
        )
    feats = feats.select(
        "feature",
        "chrom",
        pl.col("start").cast(pl.Int64),
        pl.col("end").cast(pl.Int64),
        attr.str.extract(r'gene_id "([^"]+)"').alias("gene_id"),
        attr.str.extract(r'transcript_id "([^"]+)"').alias("transcript_id"),
    )
    logger.info(
        "%d exon / CDS / stop codon segments of %d transcripts in %d genes (transcripts: %s)",
        feats.height, feats["transcript_id"].n_unique(), feats["gene_id"].n_unique(), transcripts,
    )
    return feats


def merge_intervals(starts, ends):
    """Union of closed intervals [start, end], as sorted, disjoint, non-adjacent intervals."""
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]
    run_end = np.maximum.accumulate(ends)
    # a new interval begins where the start is past everything before it (+1: adjacent merge)
    new = np.ones(len(starts), dtype=bool)
    new[1:] = starts[1:] > run_end[:-1] + 1
    idx = np.flatnonzero(new)
    merged_ends = np.append(run_end[idx[1:] - 1], run_end[-1])
    return starts[idx], merged_ends


def merged_regions(features, kinds, flank):
    """{chrom: (starts, ends)}: the features of `kinds`, +- flank, merged."""
    sub = features.filter(pl.col("feature").is_in(kinds))
    regions = {}
    for chrom in sub["chrom"].unique().to_list():
        c = sub.filter(pl.col("chrom") == chrom)
        starts, ends = merge_intervals(c["start"].to_numpy() - flank, c["end"].to_numpy() + flank)
        regions[chrom] = (np.maximum(starts, 1), ends)
    return regions


def in_intervals(pos, starts, ends):
    """Whether each (sorted or not) position lies in one of the disjoint sorted intervals."""
    i = np.searchsorted(starts, pos, side="right") - 1
    return (i >= 0) & (pos <= ends[np.maximum(i, 0)])


def read_fasta(fasta_path, keep):
    """Yield (chrom, sequence as uint8 array, upper case) for the chromosomes in `keep`."""
    opener = gzip.open if str(fasta_path).endswith(".gz") else open
    remaining = set(keep)
    name, chunks = None, []
    with opener(fasta_path, "rb") as fh:
        for line in fh:
            if line.startswith(b">"):
                if name in keep:
                    yield name, np.frombuffer(b"".join(chunks).upper(), dtype=np.uint8)
                    remaining.discard(name)
                if not remaining:
                    return
                name, chunks = line[1:].split()[0].decode(), []
            elif name in keep:
                chunks.append(line.rstrip())
    if name in keep:
        yield name, np.frombuffer(b"".join(chunks).upper(), dtype=np.uint8)


def chrom_variants(chrom, seq, starts, ends, cds_starts, cds_ends):
    """All SNVs at positions [starts, ends] (1-based, inclusive) with an ACGT reference;
    `in_cds`: the position is in [cds_starts, cds_ends]."""
    lengths = ends - starts + 1
    pos = np.repeat(starts - np.cumsum(np.r_[0, lengths[:-1]]), lengths) + np.arange(lengths.sum())
    ref = seq[pos - 1]
    ref_idx = np.searchsorted(BASES, ref)
    ok = (ref_idx < 4) & (BASES[np.minimum(ref_idx, 3)] == ref)
    n_skipped = int((~ok).sum())
    pos, ref_idx = pos[ok], ref_idx[ok]
    # 3 alternative alleles per position, in A < C < G < T order
    alt_idx = (ref_idx[:, None] + np.arange(1, 4)[None, :]) % 4
    alt_idx.sort(axis=1)
    letters = np.array(["A", "C", "G", "T"])
    df = pl.DataFrame(
        {
            "pos": np.repeat(pos, 3).astype(np.int64),
            "ref": letters[np.repeat(ref_idx, 3)],
            "alt": letters[alt_idx.ravel()],
            "in_cds": np.repeat(in_intervals(pos, cds_starts, cds_ends), 3),
        }
    ).select(
        pl.lit(chrom).alias("chrom"),
        "pos",
        "ref",
        "alt",
        pl.concat_str(
            [pl.lit(chrom), pl.col("pos").cast(pl.String), "ref", "alt"], separator=":"
        ).alias("id"),
        "in_cds",
    )
    return df, n_skipped


def read_extra_variants(paths, chroms):
    """The SNVs (chrom, pos, ref, alt) of the parquet files `paths` on `chroms`, unique."""
    acgt = ["A", "C", "G", "T"]
    extra = (
        pl.concat([pl.scan_parquet(p).select("chrom", "pos", "ref", "alt") for p in paths])
        .with_columns(pl.col("pos").cast(pl.Int64))
        .filter(
            pl.col("chrom").is_in(list(chroms))
            & pl.col("ref").is_in(acgt)
            & pl.col("alt").is_in(acgt)
            & (pl.col("ref") != pl.col("alt"))
        )
        .unique()
        .collect()
    )
    logger.info("%d extra SNVs from %s", extra.height, ", ".join(map(str, paths)))
    return extra


def add_extra(df, extra, chrom, seq, cds_starts, cds_ends):
    """`df` plus the SNVs of `extra` on `chrom` that are not in it (`is_extra`), by position."""
    new = extra.filter(pl.col("chrom") == chrom).join(df, on=["pos", "ref", "alt"], how="anti")
    pos = new["pos"].to_numpy()
    n_mismatch = int(
        (np.frombuffer("".join(new["ref"].to_list()).encode(), np.uint8) != seq[pos - 1]).sum()
    ) if new.height else 0
    if n_mismatch:
        logger.warning("%s: %d extra SNVs whose ref differs from the FASTA (kept)", chrom, n_mismatch)
    new = new.select(
        "chrom",
        "pos",
        "ref",
        "alt",
        pl.concat_str(["chrom", pl.col("pos").cast(pl.String), "ref", "alt"], separator=":").alias("id"),
        pl.Series("in_cds", in_intervals(pos, cds_starts, cds_ends)),
        pl.lit(True).alias("is_extra"),
    )
    df = pl.concat([df.with_columns(is_extra=pl.lit(False)), new]).sort("pos", "ref", "alt")
    return df, new.height


# the columns utils/annotation reads; in_cds / is_extra are only counted in summary.tsv
OUT_COLS = ["chrom", "pos", "ref", "alt", "id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--gtf", required=True, help="GENCODE GTF (.gtf or .gtf.gz)")
    parser.add_argument("--fasta", required=True, help="GRCh38 FASTA with chr1..chrY names")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--flank", type=int, default=100, help="bp added on each side of an exon / CDS segment")
    parser.add_argument(
        "--regions", choices=list(FEATURES), default="exon",
        help="exon (default): all exons incl. UTRs and non-coding exons; cds: CDS and stop codons",
    )
    parser.add_argument(
        "--transcripts", choices=["all", *TRANSCRIPT_TAGS], default="all",
        help="all (default): every transcript; the others keep only the transcripts "
        "with those tags",
    )
    parser.add_argument(
        "--chroms", nargs="+", choices=CHROMS, default=CHROMS,
        help="chromosomes to build (default: chr1-22, X, Y), e.g. --chroms chr22 for a test",
    )
    parser.add_argument(
        "--extra-variants", nargs="*", default=[],
        help="parquet files with chrom, pos, ref, alt: their SNVs are added (is_extra) if missing",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    parts_dir = out_dir / "parts"
    parts_dir.mkdir(parents=True, exist_ok=True)

    features = read_features(args.gtf, args.transcripts, args.chroms)
    regions = merged_regions(features, FEATURES[args.regions], args.flank)
    cds_regions = merged_regions(features, FEATURES["cds"], args.flank)
    empty = (np.zeros(0, np.int64), np.zeros(0, np.int64))
    extra = read_extra_variants(args.extra_variants, args.chroms) if args.extra_variants else None
    chroms = set(regions) | (set(extra["chrom"]) if extra is not None else set())

    summary, bed, cds_bed = [], [], []
    for chrom, seq in read_fasta(args.fasta, chroms):
        starts, ends = regions.get(chrom, empty)
        ends = np.minimum(ends, len(seq))
        cds_starts, cds_ends = cds_regions.get(chrom, empty)
        cds_ends = np.minimum(cds_ends, len(seq))
        df, n_skipped = chrom_variants(chrom, seq, starts, ends, cds_starts, cds_ends)
        n_extra = 0
        if extra is not None:
            df, n_extra = add_extra(df, extra, chrom, seq, cds_starts, cds_ends)
        df.select(OUT_COLS).write_parquet(parts_dir / f"{chrom}.parquet")
        bp = int((ends - starts + 1).sum())
        summary.append(
            {"chrom": chrom, "regions": len(starts), "bp": bp,
             "non_acgt_bp": n_skipped, "variants": df.height,
             "variants_in_cds": int(df["in_cds"].sum()), "extra_variants": n_extra}
        )
        bed.append(pl.DataFrame({"chrom": chrom, "start": starts - 1, "end": ends}))
        cds_bed.append(pl.DataFrame({"chrom": chrom, "start": cds_starts - 1, "end": cds_ends}))
        logger.info(
            "%s: %d regions, %d bp, %d variants (%d in_cds, %d extra)",
            chrom, len(starts), bp, df.height, summary[-1]["variants_in_cds"], n_extra,
        )

    missing = chroms - {s["chrom"] for s in summary}
    if missing:
        raise ValueError(f"chromosomes with variants but not in the FASTA: {sorted(missing)}")

    parts = [parts_dir / f"{c}.parquet" for c in CHROMS if c in chroms]
    pl.scan_parquet(parts).sink_parquet(out_dir / "variant_metadata.parquet")
    for name, b in [("regions.bed", bed), ("cds_regions.bed", cds_bed)]:
        pl.concat(b).write_csv(out_dir / name, separator="\t", include_header=False)
    summary = pl.DataFrame(sorted(summary, key=lambda s: CHROMS.index(s["chrom"])))
    summary.write_csv(out_dir / "summary.tsv", separator="\t")
    for p in parts:
        p.unlink()
    parts_dir.rmdir()
    logger.info(
        "Total: %d bp, %d variants (%d in_cds, %d extra) -> %s",
        summary["bp"].sum(), summary["variants"].sum(), summary["variants_in_cds"].sum(),
        summary["extra_variants"].sum(), out_dir / "variant_metadata.parquet",
    )


if __name__ == "__main__":
    main()
