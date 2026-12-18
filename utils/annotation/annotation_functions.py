"""
annotation_functions.py
-----------------------
All helper functions for the variant annotation pipeline (adapted from DeepRVAT WGS).

Pipeline steps implemented here:
  chunk_variant_metadata – split variant_metadata.parquet into per-chunk VCF files
  consolidate_vep        – merge VEP chunk txt outputs into annotations_vep.parquet
  process_vep           – VEP + LOFTEE + MAF + CDS-pos + start-lost ATG
                          + SpliceAI + BLOSUM62 + 5'UTR dummies + indel flags + dist-to-TSS
  merge_absplice2       – AbSplice2 gene-level score join
  merge_gpn_msa         – GPN-MSA chromosome-level score join
  merge_abexp           – AbExp v1.1 tissue score join + pivot + abs-max
  prepare_protein_domains – MobiDB disorder / TED / low-complexity domain ranges
  merge_cpt1            – CPT-1 (per-protein CSV files) score join
  prepare_esmc          – ESM-C LLR lookup (per transcript + substitution)
  extract_alphafold_plddt – per-residue pLDDT from the AlphaFold human-proteome tar
  prepare_plddt         – AlphaFold pLDDT + plddt_ordered (pLDDT > 70) lookup
  merge_all_pre_cadd    – join AbSplice2 / GPN-MSA / AbExp / PromoterAI /
                          PrimateAI3D / protein domains / CPT-1 / ESM-C /
                          pLDDT / ENCODE
  finalize_annotations  – optional CADD join + lowercase names + float32 cast + write
  fill_nulls            – fill missing values, add _is_na indicators, select final columns
"""

import functools
import gc
import io
import logging
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import polars as pl
import pyranges as pr
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ── BLOSUM62 substitution matrix ───────────────────────────────────────────
# curl -s "https://ftp.ncbi.nlm.nih.gov/repository/blocks/unix/blosum/BLOSUM/blosum62.sij"
def _load_blosum62_sij(path: str) -> pl.DataFrame:
    """Parse an NCBI .sij lower-triangle matrix file into a symmetrised Polars DataFrame."""
    aa_order = []
    rows = []
    with open(path) as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            tokens = line.split()
            if not tokens:
                continue
            # Header line: all tokens are single uppercase letters
            if all(len(t) == 1 and t.isupper() for t in tokens):
                aa_order = tokens
            else:
                rows.append([float(v) for v in tokens])
    n = len(aa_order)
    assert len(rows) == n, f"Expected {n} data rows, got {len(rows)}"
    pairs_ref, pairs_alt, scores = [], [], []
    for i, aa1 in enumerate(aa_order):
        for j, aa2 in enumerate(aa_order):
            val = rows[max(i, j)][min(i, j)]
            pairs_ref.append(aa1)
            pairs_alt.append(aa2)
            scores.append(val)
    return pl.DataFrame(
        {"ref_aa": pairs_ref, "alt_aa": pairs_alt, "blosum62": scores},
        schema={"ref_aa": pl.Utf8, "alt_aa": pl.Utf8, "blosum62": pl.Float32},
    )


# ── Low-level helpers ──────────────────────────────────────────────────────


def get_regions_positive_strand(variant_df, fasta_path):
    seqs_df = variant_df.query("strand == '1'").copy()
    if seqs_df.empty:
        for col, dtype in [("Start", np.int64), ("End", np.int64), ("index", np.int64)]:
            seqs_df[col] = pd.Series(dtype=dtype)
        seqs_df["Strand"] = pd.Series(dtype=object)
        seqs_df["seq"] = pd.Series(dtype=object)
        return seqs_df
    seqs_df["Start"] = seqs_df["pos"] - seqs_df["variant_pos_cds"]
    seqs_df["End"] = seqs_df["pos"] + 100
    seqs_df["Strand"] = seqs_df["strand"].replace({1: "+", -1: "-"})
    seqs_df["index"] = np.arange(len(seqs_df))
    seqs_pr = pr.PyRanges(seqs_df)
    seqs_pr.seq = pr.get_sequence(seqs_pr, path=fasta_path)
    return seqs_pr.df.copy()


def get_regions_negative_strand(variant_df, fasta_path):
    seqs_df = variant_df.query("strand == '-1'").copy()
    if seqs_df.empty:
        for col, dtype in [("End", np.int64), ("Start", np.int64), ("index", np.int64)]:
            seqs_df[col] = pd.Series(dtype=dtype)
        seqs_df["Strand"] = pd.Series(dtype=object)
        seqs_df["seq"] = pd.Series(dtype=object)
        return seqs_df
    seqs_df["End"] = seqs_df["pos"] + seqs_df["variant_pos_cds"] - 1
    seqs_df["Start"] = seqs_df["End"] - seqs_df["cds_length"]
    seqs_df["Strand"] = seqs_df["strand"].replace({1: "+", -1: "-"})
    seqs_df["index"] = np.arange(len(seqs_df))
    seqs_pr = pr.PyRanges(seqs_df)
    seqs_pr.seq = pr.get_sequence(seqs_pr, path=fasta_path)
    return seqs_pr.df.copy()


def next_inframe_start_codon_distance(seq, search_init=0):
    """Distance to the next in-frame ATG, or -1 if none found."""
    pos = seq.find("ATG", search_init)
    if pos == -1:
        return -1
    rel = pos - search_init
    if rel % 3 == 0:
        return pos
    next_init = pos + (3 - rel % 3)
    if next_init >= len(seq):
        return -1
    return next_inframe_start_codon_distance(seq, next_init)


def convert_to_int_and_get_max(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        if value is None:
            return None
        parts = str(value).split("-")
        ints = [int(v) for v in parts if v.isdigit()]
        return max(ints) if ints else None


# ── Step 0: VEP chunking and consolidation ─────────────────────────────────


def chunk_variant_metadata(
    variant_metadata_path, vcf_output_dir, lines_per_chunk=500_000
):
    """
    Split variant_metadata.parquet into per-chunk VCF files for parallel VEP annotation.

    Writes files named variant_metadata_chunk_1.vcf, variant_metadata_chunk_2.vcf, …
    into vcf_output_dir.  Each file has a minimal VCF header and one data row per variant.
    """
    logger.info(f"Loading variant metadata from {variant_metadata_path}")
    Path(vcf_output_dir).mkdir(parents=True, exist_ok=True)

    vm = pl.scan_parquet(variant_metadata_path)

    num_rows = vm.select(pl.len()).collect().item()
    num_chunks = (num_rows + lines_per_chunk - 1) // lines_per_chunk
    logger.info(
        f"Splitting {num_rows:,} variants into {num_chunks} chunks of {lines_per_chunk:,}"
    )

    vcf_header = "##fileformat=VCFv4.0\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"

    for i in range(num_chunks):
        chunk_df = vm.slice(i * lines_per_chunk, lines_per_chunk).collect()
        chrom_stripped = pl.col("chrom").str.replace("chr", "").str.to_uppercase()
        chunk_df = chunk_df.with_columns(
            chrom_sort_key=pl.when(chrom_stripped == "X")
            .then(pl.lit(23))
            .when(chrom_stripped == "Y")
            .then(pl.lit(24))
            .otherwise(chrom_stripped.cast(pl.Int64, strict=False))
        ).sort(["chrom_sort_key", "pos"])
        out_path = Path(vcf_output_dir) / f"variant_metadata_chunk_{i + 1}.vcf"
        with open(out_path, "w") as f:
            f.write(vcf_header)
            for row in chunk_df.iter_rows(named=True):
                f.write(
                    f"{row['chrom']}\t{row['pos']}\t{row['id']}\t"
                    f"{row['ref']}\t{row['alt']}\t.\t.\t.\n"
                )
        logger.info(f"Wrote chunk {i + 1}/{num_chunks}: {out_path}")

    logger.info(f"Chunking complete: {num_chunks} VCF files in {vcf_output_dir}")


def _parse_vep_extra(df: pl.DataFrame) -> pl.DataFrame:
    """
    Expand the VEP Extra column (KEY=VALUE;KEY2=VALUE2 format) into individual columns.
    Discovers all keys present in the data, then extracts each with a regex.
    Drops the original Extra column.
    """
    if "Extra" not in df.columns:
        return df

    all_keys: set = set()
    for val in df["Extra"].drop_nulls().to_list():
        if val and val != ".":
            for pair in str(val).split(";"):
                if "=" in pair:
                    all_keys.add(pair.split("=", 1)[0])

    extra_exprs = [
        pl.col("Extra")
        .str.extract(rf"(?:^|;){re.escape(key)}=([^;]*)", group_index=1)
        .alias(key)
        for key in sorted(all_keys)
    ]
    return df.with_columns(extra_exprs).drop("Extra")


def consolidate_vep(vcf_dir, annotated_dir, output_path, file_pattern_vm="variant_metadata_chunk_", 
                    file_pattern_anno="variant_annotated_chunk_"):
    """
    Consolidate VEP chunk outputs (annotated txt files) into a single parquet.

    For each chunk:
      - Reads the VCF chunk (provides CHROM/POS/ID/REF/ALT columns)
      - Reads the corresponding VEP annotated txt file
      - Joins on variant ID
      - Expands the VEP Extra column into individual key=value columns

    Writes all chunks concatenated to output_path.
    Column names are kept in their original case; process_vep() lowercases them.

    Streams: each chunk is written to <output_path>.parts/chunk_<n>.parquet (kept and reused
    on a rerun while newer than its VEP file), then the parts are aligned to one schema
    (columns missing in a chunk = null; a column typed differently across chunks = String)
    and sunk to output_path, so memory stays at about one chunk.
    """
    vcf_paths = sorted(
        Path(vcf_dir).glob(file_pattern_vm + "*.vcf"),
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    logger.info(f"Found {len(vcf_paths)} VCF chunks to consolidate")

    parts_dir = Path(f"{output_path}.parts")
    parts_dir.mkdir(parents=True, exist_ok=True)
    parts = []
    for vcf_path in tqdm(vcf_paths):
        chunk_num = vcf_path.stem.split("_")[-1]
        anno_path = Path(annotated_dir) / f"{file_pattern_anno}{chunk_num}.txt"
        if not anno_path.exists():
            logger.warning(f"Missing annotated file: {anno_path}, skipping")
            continue
        part = parts_dir / f"chunk_{chunk_num}.parquet"
        if part.exists() and part.stat().st_mtime > anno_path.stat().st_mtime:
            parts.append(part)
            continue

        meta = pl.read_csv(
            vcf_path,
            separator="\t",
            comment_prefix="##",
            null_values="-",
            infer_schema_length=500_000,
            schema_overrides={"#CHROM": pl.String, "POS": pl.Int64},
        ).rename({"#CHROM": "CHROM"})

        anno = pl.read_csv(
            anno_path,
            separator="\t",
            comment_prefix="##",
            null_values="-",
            infer_schema_length=500_000,
            schema_overrides={
                "#Uploaded_variation": pl.String,
                "DISTANCE": pl.Int64,
                "STRAND": pl.Int64,
                "gnomADe_AF": pl.Float32,
                "gnomADe_AFR_AF": pl.Float32,
                "gnomADe_AMR_AF": pl.Float32,
                "gnomADe_ASJ_AF": pl.Float32,
                "gnomADe_EAS_AF": pl.Float32,
                "gnomADe_FIN_AF": pl.Float32,
                "gnomADe_MID_AF": pl.Float32,
                "gnomADe_NFE_AF": pl.Float32,
                "gnomADe_REMAINING_AF": pl.Float32,
                "gnomADe_SAS_AF": pl.Float32,
                "gnomADg_AF": pl.Float32,
                "gnomADg_AFR_AF": pl.Float32,
                "gnomADg_AMI_AF": pl.Float32,
                "gnomADg_AMR_AF": pl.Float32,
                "gnomADg_ASJ_AF": pl.Float32,
                "gnomADg_EAS_AF": pl.Float32,
                "gnomADg_FIN_AF": pl.Float32,
                "gnomADg_MID_AF": pl.Float32,
                "gnomADg_NFE_AF": pl.Float32,
                "gnomADg_REMAINING_AF": pl.Float32,
                "gnomADg_SAS_AF": pl.Float32,
                "CADD_PHRED": pl.Float32,
                "CADD_RAW": pl.Float32,
                "am_pathogenicity": pl.Float32,
                "existing_InFrame_oORFs": pl.Int64,
                "existing_OutOfFrame_oORFs": pl.Int64,
                "existing_uORFs": pl.Int64,
            },
        ).rename({"#Uploaded_variation": "ID"})

        chunk_df = meta.join(anno, on="ID")
        chunk_df = _parse_vep_extra(chunk_df)
        # write-then-rename: a killed job never leaves a part that looks complete
        tmp = part.with_suffix(".parquet.tmp")
        chunk_df.write_parquet(tmp)
        tmp.rename(part)
        parts.append(part)
        del chunk_df, meta, anno
        gc.collect()

    _concat_aligned(parts, output_path)
    shutil.rmtree(parts_dir)


def _concat_aligned(parts, output_path):
    """Concatenates parquet files into output_path without loading them: one schema over
    all parts in first-seen column order (a column missing in a part = null; a column typed
    differently across parts = String), streamed, written to a .tmp file and renamed."""
    dtypes = {}
    for part in parts:
        for col, dtype in pl.read_parquet_schema(part).items():
            dtypes.setdefault(col, set()).add(dtype)
    target = {
        col: next(iter(types)) if len(types) == 1 else pl.String
        for col, types in dtypes.items()
    }
    mixed = [col for col, types in dtypes.items() if len(types) > 1]
    if mixed:
        logger.info(f"Columns typed differently across parts, cast to String: {mixed}")

    def aligned(part):
        have = pl.read_parquet_schema(part)
        return pl.scan_parquet(part).select(
            [
                pl.col(col).cast(dtype) if col in have else pl.lit(None, dtype=dtype).alias(col)
                for col, dtype in target.items()
            ]
        )

    logger.info(f"Concatenating {len(parts)} parts ({len(target)} columns)")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tmp_out = f"{output_path}.tmp"
    pl.concat([aligned(part) for part in parts], how="vertical").sink_parquet(tmp_out)
    os.replace(tmp_out, output_path)
    n_rows = pl.scan_parquet(output_path).select(pl.len()).collect().item()
    logger.info(f"Written {output_path}: {n_rows:,} rows")


# ── Step 1: VEP processing + local annotations ─────────────────────────────

# UTRannotator's five_prime_UTR_variant_consequence values (columns
# five_prime_utr_variant_consequence_<value>, in annotation_specs lowercased)
UTR_CONSEQUENCES = ["uAUG_gained", "uAUG_lost", "uFrameShift", "uSTOP_gained", "uSTOP_lost"]


@functools.lru_cache(maxsize=2)
def _tss_table(gtf_path):
    """Protein-coding genes of the GTF: region (unversioned gene id), tss, Strand,
    gene_length. Cached, as one process may call process_vep several times."""
    gencode_pr = pr.read_gtf(gtf_path, as_df=True)
    gencode_pl = pl.from_pandas(gencode_pr).filter(
        pl.col("gene_type") == "protein_coding"
    )
    gencode_genes = gencode_pl.filter(pl.col("Feature") == "gene").with_columns(
        region=pl.col("gene_id").str.split(".").list.first()
    )
    return gencode_genes.with_columns(
        gene_length=pl.col("End") - pl.col("Start") + 1,
        tss=pl.when(pl.col("Strand") == "+")
        .then(pl.col("Start"))
        .otherwise(pl.col("End")),
    ).select(["tss", "Strand", "gene_length", "region"]).unique(subset="region")


def partition_vep(annotation_file, out_dir, max_rows=15_000_000):
    """Splits the consolidated VEP table into parts of at most ~max_rows rows,
    out_dir/part_<nnnn>.parquet, for the partitioned pipeline (config `partition_rows`).

    Parts are cut at 1 Mb position bins within a chromosome, so all rows of a variant land
    in the same part; every per-variant step (process_vep, the step-2 score lookups, the
    merge, finalize, fill_nulls) then gives the same rows as one pass over the whole
    table. A bin larger than max_rows forms its own part. Each part is written to a .tmp
    file and renamed, so a killed job leaves no part that looks complete."""
    vep = pl.scan_parquet(annotation_file)
    bins = (
        vep.group_by("CHROM", (pl.col("POS") // 1_000_000).alias("bin"))
        .agg(pl.len().alias("n"))
        .sort("CHROM", "bin")
        .collect()
    )
    windows = []
    for (chrom,), sub in bins.group_by("CHROM", maintain_order=True):
        lo, n = None, 0
        for b, nb in zip(sub["bin"], sub["n"]):
            if lo is not None and n + nb > max_rows:
                windows.append((chrom, lo, b, n))
                lo, n = None, 0
            if lo is None:
                lo = b
            n += nb
        windows.append((chrom, lo, sub["bin"].max() + 1, n))
    logger.info(f"Partitioning {annotation_file} into {len(windows)} parts of <= ~{max_rows:,} rows")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, (chrom, lo, hi, n) in enumerate(windows):
        part = out_dir / f"part_{i:04d}.parquet"
        logger.info(f"Part {i}: {chrom} [{lo}, {hi}) Mb, {n:,} rows")
        tmp = out_dir / f"part_{i:04d}.parquet.tmp"
        vep.filter(
            (pl.col("CHROM") == chrom)
            & (pl.col("POS") >= lo * 1_000_000)
            & (pl.col("POS") < hi * 1_000_000)
        ).sink_parquet(tmp)
        tmp.rename(part)


def slice_by_ids(table_path, vep_processed_path, output_path):
    """The rows of a dataset-wide score table (keyed by `id`, e.g. GPN-MSA, ENCODE) whose
    id is in one part's processed VEP table: the partitioned pipeline merges these per
    part instead of joining the whole table into every part."""
    ids = pl.scan_parquet(vep_processed_path).select("id").unique()
    tmp = f"{output_path}.tmp"
    pl.scan_parquet(table_path).join(ids, on="id", how="semi").sink_parquet(tmp)
    os.replace(tmp, output_path)


def concat_parts(parts, output_path):
    """Concatenates the per-part final annotation tables into output_path (streamed)."""
    _concat_aligned(sorted(parts), output_path)


def process_vep(
    annotation_file,
    variant_metadata_file,
    fasta_path,
    gtf_path,
    blosum_path,
    output_path,
    gene_filters=None,
    n_samples=None,
    sanity_check=False,
):
    """
    Processes VEP annotations and computes all annotations that only require
    VEP output + variant metadata (no external score files):
      - Consequence dummy variables (one-hot)
      - LOFTEE HC / LC flags
      - MAF from MAC
      - Relative CDS position
      - Start-lost next in-frame ATG distance
      - SpliceAI max delta score
      - 5' UTR variant consequence dummies
      - Variant length / is_indel / is_insertion / is_deletion flags
      - Distance to TSS (from GTF)

    Writes output to `output_path`.
    """
    logger.info(f"Loading VEP annotations from {annotation_file}")
    vep_file = pl.scan_parquet(annotation_file)

    logger.info("Standardizing column names to lowercase")
    vep_file = vep_file.rename(
        {col: col.lower() for col in vep_file.collect_schema().names()}
    )

    # ── Gene / biotype filters ─────────────────────────────────────────────
    if gene_filters is not None:
        genes_to_keep_file = gene_filters.get("genes_to_keep_file", None)
        if genes_to_keep_file is not None:
            logger.info(f"Filtering for genes in file: {genes_to_keep_file}")
            gdf = pl.read_parquet(genes_to_keep_file)
            gene_col = next(
                (c for c in ["gene_id", "gene", "region"] if c in gdf.columns), None
            )
            if gene_col is None:
                raise ValueError(f"No valid gene column in {genes_to_keep_file}")
            genes_to_keep = gdf[gene_col].unique()
            vep_file = vep_file.filter(pl.col("gene").is_in(genes_to_keep))

        biotypes = gene_filters.get("biotypes", None)
        if biotypes is not None:
            logger.info(f"Filtering for biotypes: {biotypes}")
            vep_file = vep_file.filter(pl.col("biotype").is_in(biotypes))

    if sanity_check:
        for col in ("chrom", "pos", "ref", "alt"):
            assert vep_file.select(pl.col(col).is_null().sum()).collect().item() == 0

    # ── Consequence dummies ────────────────────────────────────────────────
    logger.info("Creating consequence dummy variables")
    vep_file = vep_file.with_row_index("row_nr")
    dummies = (
        vep_file.select(["row_nr", "consequence"])
        .with_columns(pl.col("consequence").str.split(","))
        .explode("consequence")
        .filter(pl.col("consequence").is_not_null() & (pl.col("consequence") != ""))
        .collect()
        .to_dummies(columns="consequence")
        .group_by("row_nr")
        .max()
    )
    logger.info(f"Created {len(dummies.columns) - 1} consequence dummy columns")
    vep_file = vep_file.join(dummies.lazy(), on="row_nr", how="left").drop("row_nr")
    vep_file = vep_file.rename(
        {col: col.lower() for col in vep_file.collect_schema().names()}
    )

    dtype_update = {
        col: pl.Int8
        for col in vep_file.collect_schema().names()
        if "consequence_" in col
    }
    dtype_update["strand"] = pl.Utf8
    vep_file = vep_file.with_columns(
        [pl.col(col).cast(dtype) for col, dtype in dtype_update.items()]
    )

    # Canonical variant ID
    vep_file = vep_file.with_columns(
        pl.concat_str(
            [pl.col("chrom"), pl.col("pos"), pl.col("ref"), pl.col("alt")],
            separator=":",
        ).alias("id")
    )

    logger.info("Removing duplicate entries")
    vep_file = vep_file.unique()

    # ── Load variant metadata ──────────────────────────────────────────────
    logger.info("Loading variant metadata")
    variant_metadata = pl.scan_parquet(variant_metadata_file)

    annos = vep_file

    # ── LOFTEE ────────────────────────────────────────────────────────────
    logger.info("Processing LOFTEE annotations")
    annos = annos.with_columns(
        pl.when(pl.col("lof") == "HC")
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("loftee_hc"),
        pl.when(pl.col("lof").is_null())
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("loftee_hc_is_na"),
        pl.when(pl.col("lof") == "LC")
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("loftee_lc"),
        pl.when(pl.col("lof").is_null())
        .then(pl.lit(1, dtype=pl.Int8))
        .otherwise(pl.lit(0, dtype=pl.Int8))
        .alias("loftee_lc_is_na"),
    )

    # ── MAF ───────────────────────────────────────────────────────────────
    logger.info("Computing MAF")
    vm_schema = variant_metadata.collect_schema().names()
    if "mac_cohort" in vm_schema and n_samples is not None:
        logger.info(f"{n_samples} samples, computing MAF from MAC")
        cols_to_select = [c for c in vm_schema if "cohort" in c]
        maf_df = variant_metadata.select(["id"] + cols_to_select).with_columns(
            maf_cohort=pl.col("mac_cohort") / (2 * n_samples)
        )
        annos = annos.join(maf_df, on="id", how="left", validate="m:1")

    # ── Relative CDS position ─────────────────────────────────────────────
    logger.info("Computing relative CDS positions")
    sites = (
        annos.with_columns(cds_parts=pl.col("cds_position").str.split("/"))
        .with_columns(
            length=pl.col("cds_parts").list.get(1),
            protein_pos=pl.col("cds_parts").list.get(0),
        )
        .with_columns(
            # max of the integer parts of "123" / "123-125" / "?-125" (= convert_to_int_and_get_max)
            pl.col("protein_pos")
            .str.split("-")
            .list.eval(pl.element().cast(pl.Int64, strict=False))
            .list.max()
            .alias("protein_pos")
        )
        .filter(pl.col("protein_pos").is_not_null())
        .with_columns(pl.col("length").cast(pl.Int64))
        .with_columns(
            (pl.col("protein_pos") / pl.col("length"))
            .round(2)
            .alias("relative_cds_position")
        )
    )
    cds_merged = annos.select("id", "gene").join(
        sites.select("id", "gene", "relative_cds_position"),
        on=["id", "gene"],
        how="left",
    )
    annos = annos.join(cds_merged, on=["id", "gene"], how="left", validate="1:1")

    # ── Start-lost: next in-frame ATG ─────────────────────────────────────
    logger.info("Processing start_lost variants for next in-frame ATG")
    schema_names = annos.collect_schema().names()
    if "consequence_start_lost" in schema_names:
        vep_start_lost = (
            annos.filter(pl.col("consequence_start_lost") == 1)
            .select(
                [
                    "pos",
                    "chrom",
                    "gene",
                    "id",
                    "cds_position",
                    "codons",
                    "strand",
                    "allele",
                ]
            )
            .collect()
            .to_pandas()
        )
        vep_start_lost_snv = vep_start_lost[
            vep_start_lost["allele"].str.len() == 1
        ].copy()
        vep_start_lost_snv[["variant_pos_cds", "cds_length"]] = vep_start_lost_snv[
            "cds_position"
        ].str.split("/", expand=True)
        vep_start_lost_snv = vep_start_lost_snv[
            vep_start_lost_snv["variant_pos_cds"].str.len() == 1
        ]
        vep_start_lost_snv["variant_pos_cds"] = vep_start_lost_snv[
            "variant_pos_cds"
        ].astype(int)
        vep_start_lost_snv["cds_length"] = vep_start_lost_snv["cds_length"].astype(int)
        vep_start_lost_snv["Chromosome"] = vep_start_lost_snv["chrom"].str.replace(
            r"^(?!chr)", "chr", regex=True
        )

        logger.info(f"Processing {len(vep_start_lost_snv)} start_lost SNVs")
        strands_pos = get_regions_positive_strand(vep_start_lost_snv, fasta_path)
        strands_neg = get_regions_negative_strand(vep_start_lost_snv, fasta_path)
        start_lost_df = pd.concat([strands_pos, strands_neg])
        start_lost_df["next_in_frame"] = start_lost_df.apply(
            lambda x: next_inframe_start_codon_distance(x["seq"], search_init=3), axis=1
        )
        start_lost_df["next_in_frame_relative"] = (
            start_lost_df["next_in_frame"] / start_lost_df["cds_length"]
        )
        start_lost_df.loc[
            start_lost_df["next_in_frame_relative"] < 0, "next_in_frame_relative"
        ] = 1
        start_lost_pl = pl.DataFrame(
            start_lost_df[["gene", "id", "next_in_frame_relative"]]
        )
        annos = annos.join(
            start_lost_pl.lazy(), on=["id", "gene"], how="left", validate="1:1"
        )

    # ── SpliceAI max delta score ───────────────────────────────────────────
    logger.info("Processing SpliceAI predictions")
    if "spliceai_pred" in annos.collect_schema().names():
        annos = annos.with_columns(
            pl.col("spliceai_pred")
            .str.split("|")
            .list.slice(1, 4)
            .list.eval(pl.element().cast(pl.Float32, strict=False))
            .list.max()
            .alias("spliceai_delta_score")
        ).drop("spliceai_pred")

    # ── BLOSUM62 scores for missense substitutions ────────────────────────
    logger.info("Computing BLOSUM62 scores")
    if "amino_acids" in annos.collect_schema().names():
        _BLOSUM62_DF = _load_blosum62_sij(blosum_path)
        annos = (
            annos.with_columns(
                pl.col("amino_acids")
                .str.extract(r"^([A-Z])\/([A-Z])$", group_index=1)
                .alias("_ref_aa"),
                pl.col("amino_acids")
                .str.extract(r"^([A-Z])\/([A-Z])$", group_index=2)
                .alias("_alt_aa"),
            )
            .join(
                _BLOSUM62_DF.lazy(),
                left_on=["_ref_aa", "_alt_aa"],
                right_on=["ref_aa", "alt_aa"],
                how="left",
            )
            .drop(["_ref_aa", "_alt_aa"])
        )

    # ── 5' UTR dummies ────────────────────────────────────────────────────
    logger.info("Processing 5' UTR variant consequence annotations")
    if "five_prime_utr_variant_consequence" in annos.collect_schema().names():
        # Row-wise, one Int8 column per UTRannotator consequence: 1 if the row's
        # "&"-separated list has it, 0 if not, null without a 5' UTR annotation.
        utr = pl.col("five_prime_utr_variant_consequence")
        annos = annos.with_columns(
            [
                pl.when(utr.is_null() | (utr == ""))
                .then(None)
                .otherwise(utr.str.split("&").list.contains(cons).cast(pl.Int8))
                .alias(f"five_prime_utr_variant_consequence_{cons}")
                for cons in UTR_CONSEQUENCES
            ]
        )

    # ── Variant length / indel flags ──────────────────────────────────────
    logger.info("Computing variant lengths and indel flags")
    annos = annos.with_columns(
        pl.max_horizontal(
            [pl.col("ref").str.len_chars(), pl.col("alt").str.len_chars()]
        ).alias("variant_length")
    ).with_columns(
        is_indel=(pl.col("variant_length") > 1).cast(pl.Int8),
        is_insertion=(
            pl.col("ref").str.len_chars() < pl.col("alt").str.len_chars()
        ).cast(pl.Int8),
        is_deletion=(
            pl.col("ref").str.len_chars() > pl.col("alt").str.len_chars()
        ).cast(pl.Int8),
    )

    # ── Set region = gene (required for TSS and downstream joins) ─────────
    annos = annos.with_columns(region=pl.col("gene"))

    # ── Distance to TSS ───────────────────────────────────────────────────
    logger.info("Calculating distance to TSS")
    tss_df = _tss_table(gtf_path)

    logger.info("Joining distance to TSS")
    anno_tss = (
        annos.select(["id", "pos", "region"])
        .join(tss_df.lazy(), on="region", how="left")
        .with_columns(
            dist_to_tss=pl.when(pl.col("Strand") == "+")
            .then(pl.col("pos") - pl.col("tss"))
            .otherwise(pl.col("tss") - pl.col("pos"))
        )
        # .collect(engine="streaming")
    )
    anno_tss = anno_tss.rename({col: col.lower() for col in anno_tss.columns})
    annos = annos.join(anno_tss.lazy(), on=["id", "pos", "region"], how="left")

    logger.info(f"Writing VEP-processed annotations to {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    annos.sink_parquet(output_path, engine="streaming")
    logger.info("VEP processing complete")


# ── Step 1a: AlphaMissense ─────────────────────────────────────────────────
# Replaces the VEP AlphaMissense plugin, which misses variants. Ported from
# ukbbgym utils/annotations/add_more_annotations.py (not in this repository) (_build_am_id_maps,
# step1a_alphamissense), restricted to the dataset's variants and written to a
# file so merge_all_pre_cadd can join it like the other step-2 outputs.


def _build_am_id_maps(idmap_path: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Build the two ID maps used by the AlphaMissense merge.

    Returns:
      uniprot_to_ensg : (uniprot_id, region) — FULL map, no dedup. Captures every
                        UniProt accession listed in idmapping with an Ensembl gene.
      enst_to_ensg    : (enst_id, region)    — derived via UniProt as bridge,
                        version suffix stripped.
    Both maps are needed because AM `uniprot_id`s and `transcript_id`s have
    partially overlapping coverage of the human proteome.
    """
    df = pl.read_csv(
        idmap_path,
        separator="\t",
        has_header=False,
        new_columns=["uniprot_id", "id_type", "value"],
        schema_overrides={"uniprot_id": pl.Utf8, "id_type": pl.Utf8, "value": pl.Utf8},
    )
    uniprot_to_ensg = (
        df.filter(pl.col("id_type") == "Ensembl")
        .select(["uniprot_id", "value"])
        .with_columns(region=pl.col("value").str.split(".").list.first())
        .select(["uniprot_id", "region"])
        .unique()
    )
    enst_uid = (
        df.filter(pl.col("id_type") == "Ensembl_TRS")
        .select(["uniprot_id", "value"])
        .with_columns(enst_id=pl.col("value").str.split(".").list.first())
        .select(["uniprot_id", "enst_id"])
    )
    enst_to_ensg = (
        enst_uid.join(uniprot_to_ensg, on="uniprot_id", how="inner")
        .select(["enst_id", "region"]).unique()
    )
    return uniprot_to_ensg, enst_to_ensg


def prepare_alphamissense(vep_processed_path, am_tsv_path, idmap_path, output_path):
    """Add AlphaMissense pathogenicity scores.

    Joins on (chrom, pos, ref, alt, region) where region is the Ensembl gene ID.
    Resolves AM rows to ENSG via TWO independent maps and coalesces:
      1. Primary  : AM `uniprot_id`     → ENSG (full uniprot→ENSG, no dedup)
      2. Fallback : AM `transcript_id`  → ENSG (via Ensembl_TRS bridge)
    The full uniprot map captures more genes than the deduped version used
    elsewhere; the transcript map fills any gaps where AM's uniprot_id is
    missing from idmapping (e.g., deprecated accessions).

    Writes (id, gene, am_pathogenicity) for the dataset's (id, gene) pairs that
    have a score; merge_all_pre_cadd left-joins it on (id, gene).
    """
    logger.info("Step 1a: Preparing AlphaMissense scores")
    uniprot_to_ensg, enst_to_ensg = _build_am_id_maps(idmap_path)

    base = (
        pl.scan_csv(
            am_tsv_path, separator="\t", skip_rows=3,
            schema_overrides={
                "#CHROM": pl.Utf8, "POS": pl.Int64, "am_pathogenicity": pl.Float32,
            },
        )
        .rename({"#CHROM": "chrom", "POS": "pos", "REF": "ref", "ALT": "alt"})
        # the pipeline's variant key, as built in process_vep
        .with_columns(
            id=pl.concat_str(
                [pl.col("chrom"), pl.col("pos").cast(pl.Utf8), pl.col("ref"), pl.col("alt")],
                separator=":",
            )
        )
    )

    am_via_uniprot = (
        base.select(["id", "uniprot_id", "am_pathogenicity"])
        .join(uniprot_to_ensg.lazy(), on="uniprot_id", how="left")
        .filter(pl.col("region").is_not_null())
        .group_by(["id", "region"])
        .agg(pl.col("am_pathogenicity").max().alias("am_uniprot"))
    )
    am_via_transcript = (
        base.select(["id", "transcript_id", "am_pathogenicity"])
        .with_columns(enst_id=pl.col("transcript_id").str.split(".").list.first())
        .join(enst_to_ensg.lazy(), on="enst_id", how="left")
        .filter(pl.col("region").is_not_null())
        .group_by(["id", "region"])
        .agg(pl.col("am_pathogenicity").max().alias("am_transcript"))
    )

    dataset_pairs = (
        pl.scan_parquet(vep_processed_path)
        .select(["id", pl.col("gene").alias("region")])
        .unique()
    )
    am = (
        dataset_pairs
        .join(am_via_uniprot,    on=["id", "region"], how="left")
        .join(am_via_transcript, on=["id", "region"], how="left")
        .with_columns(am_pathogenicity=pl.coalesce(["am_uniprot", "am_transcript"]))
        .filter(pl.col("am_pathogenicity").is_not_null())
        .select(["id", pl.col("region").alias("gene"), "am_pathogenicity"])
        .collect()
    )
    logger.info(f"AlphaMissense scores for {am.height:,} (variant, gene) pairs")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    am.write_parquet(output_path)
    logger.info(f"AlphaMissense scores written to {output_path}")


# ── Step 1b: VESM++ ────────────────────────────────────────────────────────
# hg38_VESM++_scores.parquet: one row per (variant, transcript), score column
# "VESM++" (log-likelihood ratio; lower = more damaging). The VESM_3B and VESM3
# files of the same release (ntranoslab/vesm_scores) have the same layout.

VESM_KEY_COLUMNS = [
    "CHROM", "POS", "REF", "ALT", "genome", "uniprot_id", "transcript_id", "protein_variant",
]


def prepare_vesm(vep_processed_path, vesm_path, output_path, idmap_path=None, out_col="vesm"):
    """Add VESM scores (VESM++, VESM_3B or VESM3) per (variant, gene) as out_col.

    The score column is the file's one column outside VESM_KEY_COLUMNS.

    VESM rows are mapped to genes through their transcript (version stripped)
    via the dataset's own (feature, gene) pairs and, when idmap_path is given,
    also via the UniProt idmapping (uniprot_id -> gene and transcript -> gene,
    as for AlphaMissense; VESM often uses older transcripts). Within a gene the
    minimum (most damaging) score is kept.
    Writes (id, gene, out_col); merge_all_pre_cadd left-joins it on (id, gene).
    """
    score_cols = [
        c for c in pl.scan_parquet(vesm_path).collect_schema().names()
        if c not in VESM_KEY_COLUMNS
    ]
    if len(score_cols) != 1:
        raise ValueError(f"Expected one score column in {vesm_path}, got {score_cols}")
    logger.info(f"Step 1b: Preparing {score_cols[0]} scores as {out_col}")
    annos = pl.scan_parquet(vep_processed_path)
    dataset_pairs = annos.select(["id", "gene"]).unique()
    enst_to_gene = (
        annos.select(
            enst_id=pl.col("feature").str.split(".").list.first(), gene=pl.col("gene")
        )
        .filter(pl.col("enst_id").str.starts_with("ENST"))
        .unique()
    )
    uniprot_to_gene = None
    if idmap_path is not None:
        idmap_uniprot, idmap_enst = _build_am_id_maps(idmap_path)
        enst_to_gene = pl.concat(
            [enst_to_gene, idmap_enst.lazy().rename({"region": "gene"})]
        ).unique()
        uniprot_to_gene = idmap_uniprot.lazy().rename({"region": "gene"})

    vesm = (
        pl.scan_parquet(vesm_path)
        .select(
            id=pl.concat_str(
                [pl.col("CHROM"), pl.col("POS").cast(pl.Utf8), pl.col("REF"), pl.col("ALT")],
                separator=":",
            ),
            enst_id=pl.col("transcript_id").str.split(".").list.first(),
            uniprot_id=pl.col("uniprot_id"),
            vesm=pl.col(score_cols[0]).cast(pl.Float32),
        )
        .join(dataset_pairs.select("id").unique(), on="id", how="semi")
        .collect()
        .lazy()
    )
    mapped = [vesm.join(enst_to_gene, on="enst_id", how="inner")]
    if uniprot_to_gene is not None:
        mapped.append(vesm.join(uniprot_to_gene, on="uniprot_id", how="inner"))
    vesm = (
        pl.concat([m.select(["id", "gene", "vesm"]) for m in mapped])
        .group_by(["id", "gene"])
        .agg(pl.col("vesm").min())
        # only the dataset's own (variant, gene) pairs
        .join(dataset_pairs, on=["id", "gene"], how="semi")
        .collect()
    )
    vesm = vesm.rename({"vesm": out_col})
    logger.info(f"{out_col}: scores for {vesm.height:,} (variant, gene) pairs")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    vesm.write_parquet(output_path)


# ── Step 2a: AbSplice2 ─────────────────────────────────────────────────────


def _absplice2_gene(path, gene_vars, cols):
    """AbSplice2 scores of one gene's variants (left join on chrom, pos, ref, alt, gene)."""
    scores = (
        pl.read_parquet(path, columns=["chrom", "end", "ref", "alt", "gene_id"] + cols)
        .rename({"end": "pos", "gene_id": "gene"})
        .with_columns(
            pl.col("chrom").cast(pl.Utf8),
            pl.col("pos").cast(gene_vars.schema["pos"]),
            pl.col("ref").cast(pl.Utf8),
            pl.col("alt").cast(pl.Utf8),
            pl.col("gene").cast(pl.Utf8),
        )
    )
    keys = ["chrom", "pos", "ref", "alt", "gene"]
    return gene_vars.join(scores, on=keys, how="left").select(keys + cols)


def merge_absplice2(vep_processed_path, absp_dir, output_path, n_workers=16):
    """Merge AbSplice2 per-gene parquet files (one job, all genes).

    The dataset's variants are split by gene once, and the per-gene files are
    read n_workers at a time (only the needed columns).
    """
    logger.info("Loading VEP-processed annotations for AbSplice2")
    vars_df = (
        pl.scan_parquet(vep_processed_path)
        .select(["chrom", "pos", "ref", "alt", "gene"])
        .collect()
    )
    by_gene = vars_df.partition_by("gene", as_dict=True)
    logger.info(f"Processing AbSplice2 for {len(by_gene)} genes ({n_workers} workers)")

    ab_splice_cols = [
        "pangolin_score",
        "delta_score",
        "AbSplice_DNA_max",
        "AbSplice2_max",
    ]
    absp_list, skip_list = [], []
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futures = {}
        for (gene_id,), gene_vars in by_gene.items():
            path = f"{absp_dir}/{gene_id}_max_preds.parquet"
            if not os.path.exists(path):
                logger.warning(f"AbSplice2 file not found for gene: {gene_id}")
                skip_list.append(gene_id)
                continue
            futures[pool.submit(_absplice2_gene, path, gene_vars, ab_splice_cols)] = gene_id
        for idx, fut in enumerate(as_completed(futures), 1):
            absp_list.append(fut.result())
            if idx % 500 == 0:
                logger.info(f"Processed {idx}/{len(futures)} genes")

    logger.info(
        f"Concatenating {len(absp_list)} gene results (skipped {len(skip_list)})"
    )
    all_scores = pl.concat(absp_list)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    all_scores.write_parquet(output_path)
    logger.info(f"AbSplice2 scores written to {output_path}")


# ── Step 2b: GPN-MSA ──────────────────────────────────────────────────────


def merge_gpn_msa(variant_metadata_path, scores_gpn_msa_file, output_path):
    """Merge GPN-MSA scores for all chromosomes (one job)."""
    logger.info("Loading variant metadata for GPN-MSA")
    vm = pl.read_parquet(variant_metadata_path)
    sampled = vm.select(["id", "chrom"])
    scores_lazy = pl.scan_parquet(scores_gpn_msa_file)
    unique_chroms = sampled["chrom"].unique().to_list()
    logger.info(f"Processing GPN-MSA for {len(unique_chroms)} chromosomes")

    all_scores = []
    for chrom in unique_chroms:
        gpn_chrom = chrom.lstrip("chr")
        scores_chr = (
            scores_lazy.filter(pl.col("chrom") == gpn_chrom)
            .with_columns(pl.lit(f"chr{gpn_chrom}").alias("chrom"))
            .with_columns(
                pl.concat_str(
                    [
                        pl.col("chrom"),
                        pl.col("pos").cast(pl.Utf8),
                        pl.col("ref"),
                        pl.col("alt"),
                    ],
                    separator=":",
                ).alias("id")
            )
            .select("id", "gpn_score")
        )
        sampled_chrom = sampled.filter(pl.col("chrom") == chrom).select("id").lazy()
        merged = sampled_chrom.join(scores_chr, on="id", how="left").collect()
        all_scores.append(merged)
        logger.info(f"  GPN-MSA done for {chrom}")

    all_scores_df = pl.concat(all_scores)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    all_scores_df.write_parquet(output_path)
    logger.info(f"GPN-MSA scores written to {output_path}")


# ── Step 2g/2h: AlphaGenome AVI, GPN-Star ──────────────────────────────────
# From annotate_AGavi_GPNstar.ipynb (not in this repository). The tabix helpers are
# ported from ukbbgym utils/annotations/add_more_annotations.py (not in this repository)
# (_find_tabix, _tabix_bin, _tabix_fetch_scores). Changes: the directory for
# the temporary position files is a parameter instead of the module-level
# WORK_DIR; the tabix binary can be passed in; tabix reads merged regions
# around the dataset's positions instead of streaming whole chromosomes under
# a 600s timeout; and fetch failures raise instead of returning no rows (which
# silently made whole chromosomes NA).


def _find_tabix() -> str:
    found = shutil.which("tabix")
    if found:
        return found
    raise FileNotFoundError(
        "tabix not found on PATH. "
        "Install via: pip install pysam  (provides tabix) "
        "or conda install -c bioconda htslib"
    )


_TABIX: str | None = None


def _tabix_bin() -> str:
    global _TABIX
    if _TABIX is None:
        _TABIX = _find_tabix()
        logger.info(f"Using tabix: {_TABIX}")
    return _TABIX


def _tabix_fetch_scores(
    url: str,
    variants: pl.DataFrame,
    score_col_hint: str,
    out_col: str,
    chrom_prefix: str = "",
    work_dir: str = "/tmp",
) -> pl.DataFrame:
    """
    Fetch scores for a set of variants from a remote tabix-indexed TSV/VCF.
    Groups variants by chromosome to minimise the number of tabix calls.
    Returns a DataFrame with columns: chrom, pos, ref, alt, {out_col}.

    chrom_prefix: prefix expected by the tabix index (e.g. "chr" for files that
    use "chr1", or "" for CADD-style "1"). Output chrom is always normalised
    back to "chr1" form regardless.
    """
    results = []
    # Resolve schema once from a tiny known region on chrom 1
    header: list[str] | None = None
    col_lower: list[str] | None = None
    probe_region = f"{chrom_prefix}1:925000-926000"
    try:
        proc0 = subprocess.run(
            [_tabix_bin(), "-h", url, probe_region],
            capture_output=True, text=True, check=True, timeout=60,
        )
        raw0 = proc0.stdout.splitlines()
        header_line = next((l for l in reversed(raw0) if l.startswith("#")), None)
        if header_line:
            header = header_line.lstrip("#").strip().split("\t")
            col_lower = [c.lower() for c in header]
    except Exception as e:
        # An empty frame here would silently make every variant NA downstream.
        raise RuntimeError(f"{out_col}: failed to fetch header from {url}") from e

    # Fallback for headerless tabix files (CADD, GPN-MSA): standard VCF-like format
    if col_lower is None:
        col_lower = ["chrom", "pos", "ref", "alt", "score"]

    chroms = variants["chrom"].unique().to_list()
    n_chroms = len(chroms)
    t0 = time.time()

    def _fetch_one(chrom_val: str, group: pl.DataFrame) -> pl.DataFrame | None:
        chrom_bare = str(chrom_val).lstrip("chr")
        chrom_query = f"{chrom_prefix}{chrom_bare}"
        positions = sorted(set(group["pos"].to_list()))

        # Write positions to a temp file for awk to use as a lookup set.
        pos_path = os.path.join(
            work_dir, f"_tabix_pos_{chrom_bare}_{os.getpid()}.txt"
        )
        with open(pos_path, "w") as f:
            for p in positions:
                f.write(f"{p}\n")

        # Merge positions into intervals (gap <= merge_gap) and let tabix read
        # only those: a few thousand sequential reads instead of either one
        # BGZF seek per position (catastrophically slow on network filesystems)
        # or streaming the full chromosome (a whole-genome file took >600s for
        # large chromosomes, which then silently came back all-NA).
        # Regions file: CHR BEG END, 1-based inclusive, non-overlapping so no
        # record is emitted twice.
        merge_gap = 100_000
        regions_path = os.path.join(
            work_dir, f"_tabix_regions_{chrom_bare}_{os.getpid()}.txt"
        )
        n_regions = 0
        with open(regions_path, "w") as f:
            start = end = positions[0]
            for p in positions[1:]:
                if p - end > merge_gap:
                    f.write(f"{chrom_query}\t{start}\t{end}\n")
                    n_regions += 1
                    start = p
                end = p
            f.write(f"{chrom_query}\t{start}\t{end}\n")
            n_regions += 1

        logger.info(
            f"  {out_col}: {chrom_val} — {len(positions):,} positions in "
            f"{n_regions:,} regions"
        )
        t_chrom = time.time()
        tabix_proc = awk_proc = None
        try:
            # tabix reads the merged regions; awk keeps only matching positions
            tabix_proc = subprocess.Popen(
                [_tabix_bin(), "-R", regions_path, url],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            awk_script = (
                f'BEGIN{{while((getline<"{pos_path}")>0)p[$0]=1}}'
                f'($2 in p)'
            )
            awk_proc = subprocess.Popen(
                ["awk", "-F", "\t", awk_script],
                stdin=tabix_proc.stdout,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            tabix_proc.stdout.close()  # let tabix get SIGPIPE if awk exits early
            # No timeout: a slow read must not turn a chromosome into NAs.
            out_bytes, awk_err = awk_proc.communicate()
            tabix_proc.wait()

            if tabix_proc.returncode != 0:
                err = tabix_proc.stderr.read().decode(errors="replace").strip()
                raise RuntimeError(
                    f"tabix failed for {chrom_val} (exit {tabix_proc.returncode}): {err[:300]}"
                )
            if awk_proc.returncode != 0:
                raise RuntimeError(
                    f"awk failed for {chrom_val} (exit {awk_proc.returncode}): "
                    f"{awk_err.decode(errors='replace').strip()[:300]}"
                )

            t_io = time.time() - t_chrom
            if not out_bytes:
                logger.info(f"  {out_col}: {chrom_val} — 0 hits ({t_io:.0f}s I/O)")
                return None
            # Use Polars CSV reader (C-speed) instead of Python decode+splitlines+split
            df = pl.read_csv(
                io.BytesIO(out_bytes),
                separator="\t",
                has_header=False,
                new_columns=col_lower,
                infer_schema_length=0,
            )
            if df.is_empty():
                logger.info(f"  {out_col}: {chrom_val} — 0 hits ({t_io:.0f}s I/O)")
                return None
            for alias, targets in [
                ("chrom", ("chr", "#chrom", "chromosome")),
                ("ref", ("#ref",)),
                ("alt", ("#alt",)),
            ]:
                for t in targets:
                    if t in df.columns and alias not in df.columns:
                        df = df.rename({t: alias})
                        break
            df = df.with_columns(
                pl.when(pl.col("chrom").str.starts_with("chr"))
                .then(pl.col("chrom"))
                .otherwise(pl.lit("chr") + pl.col("chrom"))
                .alias("chrom")
            )
            key_cols = {"chrom", "pos", "ref", "alt"}
            score_col = next(
                (c for c in df.columns if score_col_hint in c),
                next((c for c in reversed(df.columns) if c not in key_cols), None),
            )
            if score_col is None:
                raise RuntimeError(f"{out_col}: no score column in {df.columns}")
            df = (
                df.with_columns(
                    pl.col("pos").cast(pl.Int64),
                    pl.col(score_col).cast(pl.Float32).alias(out_col),
                )
                .select(["chrom", "pos", "ref", "alt", out_col])
                .join(group.select(["chrom", "pos", "ref", "alt"]), on=["chrom", "pos", "ref", "alt"], how="semi")
            )
            t_total = time.time() - t_chrom
            logger.info(
                f"  {out_col}: {chrom_val} done ({len(df):,} hits, {t_io:.0f}s I/O + {t_total-t_io:.0f}s parse, {t_total:.0f}s total)"
            )
            return df
        finally:
            # Failures propagate (fut.result() re-raises) so the rule fails
            # instead of writing a score file with whole chromosomes missing.
            for proc in (tabix_proc, awk_proc):
                if proc is not None and proc.poll() is None:
                    proc.kill()
            for path in (pos_path, regions_path):
                try:
                    os.unlink(path)
                except OSError:
                    pass

    groups = [(str(cv), g) for (cv,), g in variants.group_by(["chrom"])]
    logger.info(f"  {out_col}: dispatching {len(groups)} chromosomes in parallel ...")
    with ThreadPoolExecutor(max_workers=min(8, len(groups))) as ex:
        futs = {ex.submit(_fetch_one, cv, g): cv for cv, g in groups}
        completed = 0
        for fut in as_completed(futs):
            completed += 1
            df = fut.result()
            if df is not None:
                results.append(df)
            logger.info(
                f"  {out_col}: progress {completed}/{n_chroms} chroms, "
                f"{time.time()-t0:.0f}s total"
            )

    if not results:
        return pl.DataFrame(schema={"chrom": pl.Utf8, "pos": pl.Int64, "ref": pl.Utf8, "alt": pl.Utf8, out_col: pl.Float32})
    return pl.concat(results, how="diagonal")


def _dataset_variants(vep_processed_path) -> pl.DataFrame:
    """Unique (chrom, pos, ref, alt) of the dataset, chrom in "chr1" form."""
    return (
        pl.scan_parquet(vep_processed_path)
        .select(["chrom", "pos", "ref", "alt"])
        .unique()
        .with_columns(
            pl.when(pl.col("chrom").cast(pl.Utf8).str.starts_with("chr"))
            .then(pl.col("chrom").cast(pl.Utf8))
            .otherwise(pl.lit("chr") + pl.col("chrom").cast(pl.Utf8))
            .alias("chrom"),
            pl.col("pos").cast(pl.Int64),
        )
        .collect()
    )


def _with_variant_id(df):
    """Add the pipeline's variant key id = chrom:pos:ref:alt."""
    return df.with_columns(
        id=pl.concat_str(
            [pl.col("chrom"), pl.col("pos").cast(pl.Utf8), pl.col("ref"), pl.col("alt")],
            separator=":",
        )
    )


def _prepare_tabix_score(
    vep_processed_path, score_file, score_col_hint, out_col, output_path,
    tabix_bin=None, work_dir=None,
):
    """One score from a tabix-indexed chr-prefixed TSV for the dataset's variants.

    The score column is the first header column containing score_col_hint, or
    else the last non-key column (see _tabix_fetch_scores). Writes (id, out_col).
    """
    global _TABIX
    if tabix_bin:
        _TABIX = tabix_bin
    work_dir = work_dir or str(Path(output_path).parent)
    Path(work_dir).mkdir(parents=True, exist_ok=True)

    variants = _dataset_variants(vep_processed_path)
    logger.info(f"{out_col}: fetching scores for {variants.height:,} variants")
    scores = _tabix_fetch_scores(
        score_file, variants, score_col_hint, out_col,
        chrom_prefix="chr", work_dir=work_dir,
    )
    scores = (
        _with_variant_id(scores)
        .unique(subset=["id"], keep="first")
        .select(["id", out_col])
    )
    logger.info(f"{out_col}: scores for {scores.height:,} variants")
    scores.write_parquet(output_path)


def prepare_alphagenome_avi(
    vep_processed_path, avi_file, output_path, tabix_bin=None, work_dir=None
):
    """AlphaGenome variant impact score (SNVs) for the dataset's variants.

    Tabix lookup as in annotate_AGavi_GPNstar.ipynb: score column "raw_score",
    renamed to alphagenome_avi. Writes (id, alphagenome_avi).
    """
    _prepare_tabix_score(
        vep_processed_path, avi_file, "raw_score", "alphagenome_avi", output_path,
        tabix_bin=tabix_bin, work_dir=work_dir,
    )


def prepare_alphagenome_splicing(
    vep_processed_path, splicing_file, output_path, tabix_bin=None, work_dir=None
):
    """AlphaGenome splicing score (SNVs) for the dataset's variants.

    Tabix lookup in combined_alphagenome_splicing_snvs.tsv.gz
    (#CHROM POS REF ALT <score>). Writes (id, alphagenome_splicing).
    """
    _prepare_tabix_score(
        vep_processed_path, splicing_file, "splicing", "alphagenome_splicing",
        output_path, tabix_bin=tabix_bin, work_dir=work_dir,
    )


# ── Step 2k: conservation (bigWig) ────────────────────────────────────────
# Per-position scores from UCSC bigWigs: Zoonomia Cactus 241-way phyloP
# (cactus241way.phyloP.bw) and phastCons 470-way (hg38.phastCons470way.bw).
# Lookups are seek-bound on network storage (~30 ms per isolated position),
# so nearby positions are read as one window, one subprocess per chromosome.


def _bigwig_chrom_values(path, chrom, positions, merge_gap, max_span):
    """Values of a bigWig at 1-based `positions` (sorted int64 array) of one chromosome.

    Positions closer than merge_gap are read as one window of at most max_span
    bp. Positions outside the file's chromosomes or coverage give NaN.
    """
    import pyBigWig

    out = np.full(len(positions), np.nan, dtype=np.float32)
    bw = pyBigWig.open(path)
    if chrom not in bw.chroms():
        bw.close()
        return out
    i, n = 0, len(positions)
    while i < n:
        j = i + 1
        while (
            j < n
            and positions[j] - positions[j - 1] <= merge_gap
            and positions[j] - positions[i] < max_span
        ):
            j += 1
        start, end = int(positions[i]) - 1, int(positions[j - 1])
        vals = bw.values(chrom, start, end, numpy=True)
        out[i:j] = vals[positions[i:j] - 1 - start]
        i = j
    bw.close()
    return out


def _bigwig_worker(path, chrom, positions_npy, out_npy, merge_gap, max_span):
    """Subprocess entry point: positions from positions_npy, values to out_npy."""
    positions = np.load(positions_npy)
    np.save(out_npy, _bigwig_chrom_values(path, chrom, positions, merge_gap, max_span))


def prepare_bigwig_score(
    vep_processed_path, bigwig_file, out_col, output_path, work_dir=None,
    n_workers=8, merge_gap=10_000, max_span=5_000_000,
):
    """One per-position bigWig score for the dataset's variants. Writes (id, out_col).

    pyBigWig holds the GIL, so each chromosome runs in its own Python
    subprocess (n_workers at a time); positions and values pass through .npy
    files in work_dir.
    """
    work_dir = Path(work_dir or Path(output_path).parent / f"{out_col}_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    variants = _dataset_variants(vep_processed_path)
    positions = (
        variants.select(["chrom", "pos"]).unique().sort(["chrom", "pos"])
        .partition_by("chrom", as_dict=True)
    )
    logger.info(f"{out_col}: {variants.height:,} variants on {len(positions)} chromosomes")

    def run(chrom, df):
        pos_npy, out_npy = work_dir / f"{chrom}_pos.npy", work_dir / f"{chrom}_val.npy"
        np.save(pos_npy, df["pos"].to_numpy())
        code = (
            f"import sys; sys.path.insert(0, {str(Path(__file__).parent)!r}); "
            "from annotation_functions import _bigwig_worker; "
            f"_bigwig_worker({str(bigwig_file)!r}, {chrom!r}, {str(pos_npy)!r}, "
            f"{str(out_npy)!r}, {merge_gap}, {max_span})"
        )
        subprocess.run([sys.executable, "-c", code], check=True)
        values = np.load(out_npy)
        pos_npy.unlink(); out_npy.unlink()
        return df.with_columns(pl.Series(out_col, values).fill_nan(None))

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        parts = list(pool.map(lambda kv: run(kv[0][0], kv[1]), positions.items()))
    scores = (
        _with_variant_id(variants.join(pl.concat(parts), on=["chrom", "pos"], how="left"))
        .select(["id", out_col])
        .unique(subset=["id"], keep="first")
    )
    logger.info(f"{out_col}: {scores[out_col].is_not_null().sum():,} variants scored")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    scores.write_parquet(output_path)


GPN_STAR_MODELS = [
    "gpn-star-hg38-v100-200m",
    "gpn-star-hg38-p243-200m",
    "gpn-star-hg38-m447-200m",
]


def prepare_gpn_star(vep_processed_path, gpn_star_dir, output_path, models=None):
    """GPN-Star calibrated LLRs for the dataset's variants.

    As in annotate_AGavi_GPNstar.ipynb: for each model, reads
    <gpn_star_dir>/<model>/*.parquet (chrom without "chr"), keeps the dataset's
    variants, and renames llr_calibrated -> <model> and
    abs_llr_calibrated -> abs_<model>. Writes (id, <model>, abs_<model>, ...).
    """
    models = models or GPN_STAR_MODELS
    variants = _dataset_variants(vep_processed_path).lazy()
    out = _with_variant_id(variants).select("id")
    for model in models:
        logger.info(f"GPN-Star: {model}")
        scores = (
            pl.scan_parquet(f"{gpn_star_dir}/{model}/*.parquet")
            .with_columns(
                chrom=pl.lit("chr") + pl.col("chrom").cast(pl.Utf8),
                pos=pl.col("pos").cast(pl.Int64),
            )
            .rename({"llr_calibrated": model, "abs_llr_calibrated": f"abs_{model}"})
            .join(variants, on=["chrom", "pos", "ref", "alt"], how="semi")
            .pipe(_with_variant_id)
            .select(["id", model, f"abs_{model}"])
            .unique(subset=["id"], keep="first")
        )
        out = out.join(scores, on="id", how="left")
    out = out.collect(engine="streaming")
    logger.info(f"GPN-Star scores for {out.height:,} variants")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(output_path)


# ── Step 2j: NMDetective ───────────────────────────────────────────────────
# Precomputed NMD efficiency predictions for every stop-gain SNV along the
# longest transcript of each gene (github.com/Vejni/NMDetectiveAI,
# manuscript/predictions, hg38). Higher = stronger NMD: single-exon genes and
# last-exon PTCs score negative.

_COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}


def _read_nmdetective_bed(bed_path, out_col, tx2gene):
    """Stop-gain SNVs from an NMDetective prediction BED.

    Each row is a codon (chromStart/chromEnd span its 3 bases) with refCodon ->
    mutCodon differing in exactly one base, written in transcript orientation.
    Converts it to a genomic SNV (1-based pos, + strand ref/alt), maps the
    transcript to its unversioned Ensembl gene id, and takes the max over
    transcripts of the same gene (a few genes carry several).
    Returns (chrom, pos, ref, alt, gene, out_col), chrom in "chr1" form.
    """
    bed = pl.read_csv(
        bed_path,
        separator="\t",
        columns=[
            "#chrom", "chromStart", "chromEnd", "strand",
            "prediction", "transcriptId", "refCodon", "mutCodon",
        ],
    ).rename({"#chrom": "chrom"})

    # Offset of the mutated base within the codon (transcript orientation)
    minus = pl.col("strand") == "-"

    def codon_base(codon):
        base = (
            pl.when(pl.col("k") == 0).then(pl.col(codon).str.slice(0, 1))
            .when(pl.col("k") == 1).then(pl.col(codon).str.slice(1, 1))
            .otherwise(pl.col(codon).str.slice(2, 1))
        )
        return pl.when(minus).then(base.replace(_COMPLEMENT)).otherwise(base)

    snvs = (
        bed.with_columns(
            k=pl.when(pl.col("refCodon").str.slice(0, 1) != pl.col("mutCodon").str.slice(0, 1))
            .then(0)
            .when(pl.col("refCodon").str.slice(1, 1) != pl.col("mutCodon").str.slice(1, 1))
            .then(1)
            .otherwise(2))
        .with_columns(
            # + strand: codon base k sits at chromStart + k (0-based);
            # - strand: the codon is reversed, base k sits at chromEnd - 1 - k
            pos=pl.when(minus)
            .then(pl.col("chromEnd") - pl.col("k"))
            .otherwise(pl.col("chromStart") + pl.col("k") + 1)
            .cast(pl.Int64),
            ref=codon_base("refCodon"),
            alt=codon_base("mutCodon"),
            transcript_id=pl.col("transcriptId").str.split(".").list.first(),
        )
        .join(tx2gene, on="transcript_id", how="left")
    )
    n_unmapped = snvs.filter(pl.col("gene").is_null()).height
    if n_unmapped:
        logger.warning(
            f"{out_col}: {n_unmapped:,} of {snvs.height:,} predictions have a "
            "transcript absent from the GTF, dropped"
        )
    return (
        snvs.drop_nulls("gene")
        .group_by(["chrom", "pos", "ref", "alt", "gene"])
        .agg(pl.col("prediction").max().alias(out_col))
    )


def prepare_nmdetective(vep_processed_path, gtf_path, bed_files, output_path):
    """NMDetective predictions for the dataset's stop-gain SNVs, per gene.

    bed_files: {output column: prediction BED}, e.g. nmdetective_ai ->
    NMDetectiveAI_stopgain_predictions.bed.gz. Transcripts are mapped to genes
    through the GTF; predictions attach to (id, gene) of the VEP output, so a
    variant in overlapping genes only gets the score of the matching gene.
    Writes (id, gene, <col>, ...) for variants with at least one score.
    """
    logger.info(f"NMDetective: mapping transcripts to genes from {gtf_path}")
    tx2gene = _gtf_transcript_genes(gtf_path)
    variants = _dataset_snvs(vep_processed_path)

    out = None
    for out_col, bed_path in bed_files.items():
        logger.info(f"NMDetective: {out_col} from {bed_path}")
        scores = (
            variants.join(
                _read_nmdetective_bed(bed_path, out_col, tx2gene).lazy(),
                on=["chrom", "pos", "ref", "alt", "gene"],
                how="inner",
            )
            .select(["id", "gene", out_col])
            .collect(engine="streaming")
        )
        logger.info(f"{out_col}: scores for {scores.height:,} variant-gene pairs")
        out = scores if out is None else out.join(
            scores, on=["id", "gene"], how="full", coalesce=True
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(output_path)


def _gtf_transcript_genes(gtf_path):
    """(transcript_id, gene) of every transcript of the GTF, versions stripped."""
    return (
        pl.from_pandas(pr.read_gtf(gtf_path, as_df=True))
        .filter(pl.col("Feature") == "transcript")
        .select(
            transcript_id=pl.col("transcript_id").str.split(".").list.first(),
            gene=pl.col("gene_id").str.split(".").list.first(),
        )
        .unique(subset="transcript_id")
    )


def _dataset_snvs(vep_processed_path):
    """The dataset's SNVs per gene: lazy (id, gene, chrom, pos, ref, alt), one row per
    (id, gene), chrom in "chr1" form."""
    chrom = pl.col("chrom").cast(pl.Utf8)
    return (
        pl.scan_parquet(vep_processed_path)
        .select(["id", "gene", "chrom", "pos", "ref", "alt"])
        .filter((pl.col("ref").str.len_chars() == 1) & (pl.col("alt").str.len_chars() == 1))
        .unique(subset=["id", "gene"])
        .with_columns(
            pl.when(chrom.str.starts_with("chr")).then(chrom)
            .otherwise(pl.lit("chr") + chrom)
            .alias("chrom"),
            pl.col("pos").cast(pl.Int64),
        )
    )


def _chr(col):
    """`col` as a "chr1"-form chromosome (with or without the prefix in the file)."""
    return pl.concat_str(pl.lit("chr"), pl.col(col).cast(pl.Utf8).str.replace(r"^chr", ""))


_SNV_KEY = ["chrom", "pos", "ref", "alt"]


# ── Step 2k: REVEL, popEVE, MisFit, RovHer ─────────────────────────────────
# Benchmark comparators, not PERLoF inputs. Each writes only the variants it rates;
# fill_nulls gives the others the least deleterious value and <col>_is_na = 1
# (annotation_specs). Formerly patch scripts that rewrote the finished benchmark
# tables (analysis/benchmarks/add_revel_popeve.py, add_misfit.py, rovher/add_rovher.py; in the git history),
# with the same joins and orientation.


def prepare_revel(vep_processed_path, revel_path, gtf_path, output_path):
    """REVEL v1.3 per (variant, gene) as revel_score.

    REVEL is per transcript: its transcripts are mapped to genes through the GTF and the
    max is taken per (variant, gene). A variant none of whose REVEL transcripts maps to
    the gene (retired transcripts) gets the max over all its transcripts, as ukbbgym's
    master table (add_more_annotations.py, step1b_revel; not in this repository) does.
    Writes (id, gene, revel_score); merge_all_pre_cadd left-joins it on (id, gene).
    """
    snvs = _dataset_snvs(vep_processed_path).collect()
    rev = (
        pl.scan_csv(revel_path, null_values=["."], schema_overrides={"chr": pl.Utf8, "grch38_pos": pl.Utf8})
        .filter(pl.col("grch38_pos").is_not_null())
        .select(
            chrom=_chr("chr"), pos=pl.col("grch38_pos").cast(pl.Int64), ref="ref", alt="alt",
            revel_score=pl.col("REVEL").cast(pl.Float64),
            transcript_id=pl.col("Ensembl_transcriptid").str.split(";"),
        )
        .join(snvs.select(_SNV_KEY).unique().lazy(), on=_SNV_KEY, how="semi")
        .explode("transcript_id")
        .with_columns(pl.col("transcript_id").str.split(".").list.first())
        .collect()
    )
    per_gene = (
        rev.join(_gtf_transcript_genes(gtf_path), on="transcript_id", how="inner")
        .group_by(*_SNV_KEY, "gene")
        .agg(pl.col("revel_score").max())
    )
    any_gene = rev.group_by(_SNV_KEY).agg(revel_any=pl.col("revel_score").max())
    out = (
        snvs.join(per_gene, on=[*_SNV_KEY, "gene"], how="left")
        .join(any_gene, on=_SNV_KEY, how="left")
        .select("id", "gene", revel_score=pl.coalesce("revel_score", "revel_any").cast(pl.Float32))
        .drop_nulls("revel_score")
    )
    logger.info(f"REVEL: scores for {out.height:,} of {snvs.height:,} (SNV, gene) pairs")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(output_path)


def prepare_popeve(vep_processed_path, popeve_path, output_path):
    """popEVE (v1.1, GRCh38 VCF, INFO popEVE=) per variant as popeve.
    Writes (id, popeve); merge_all_pre_cadd left-joins it on id."""
    snvs = _dataset_snvs(vep_processed_path).select("id", *_SNV_KEY).unique().collect()
    vcf = (
        pl.scan_csv(popeve_path, separator="\t", comment_prefix="##",
                    schema_overrides={"#CHROM": pl.Utf8, "POS": pl.Int64})
        .select(
            chrom=_chr("#CHROM"), pos="POS", ref="REF", alt="ALT",
            popeve=pl.col("INFO").str.extract(r"(?:^|;)popEVE=([^;]+)").cast(pl.Float64),
        )
        .join(snvs.select(_SNV_KEY).lazy(), on=_SNV_KEY, how="semi")
        .unique(_SNV_KEY, keep="first")
        .collect()
    )
    out = (
        snvs.join(vcf, on=_SNV_KEY, how="inner")
        .select("id", pl.col("popeve").cast(pl.Float32))
        .drop_nulls("popeve")
        .unique("id")
    )
    logger.info(f"popEVE: scores for {out.height:,} of {snvs.height:,} SNVs")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(output_path)


def prepare_misfit(vep_processed_path, misfit_path, output_path):
    """MisFit_D and MisFit_S (MisFit v1.5, Zhao et al. 2025) per (variant, gene).

    MisFit_V1.5_SNV.txt.gz has one row per GRCh38 missense SNV and gene (Chrom, Pos, Ref,
    Alt, GeneID, MisFit_D, MisFit_S). Joined on the variant and its own gene only: no
    fallback to the variant's other genes (unlike REVEL), which would give variants that are
    not missense in their gene the score of an overlapping gene. Higher = more deleterious.
    Writes (id, gene, misfit_d, misfit_s); merge_all_pre_cadd left-joins it on (id, gene).
    """
    snvs = _dataset_snvs(vep_processed_path).collect()
    mf = (
        pl.scan_csv(
            misfit_path, separator="\t",
            schema_overrides={"Chrom": pl.Utf8, "Pos": pl.Int64, "MisFit_D": pl.Float64, "MisFit_S": pl.Float64},
        )
        .select(
            chrom=_chr("Chrom"), pos="Pos", ref="Ref", alt="Alt",
            gene=pl.col("GeneID").str.split(".").list.first(), misfit_d="MisFit_D", misfit_s="MisFit_S",
        )
        .join(snvs.select(*_SNV_KEY, "gene").unique().lazy(), on=[*_SNV_KEY, "gene"], how="semi")
        .group_by(*_SNV_KEY, "gene")
        .agg(pl.col("misfit_d", "misfit_s").max())  # one row per (variant, gene) in v1.5; max in case
        .collect()
    )
    out = (
        snvs.join(mf, on=[*_SNV_KEY, "gene"], how="inner")
        .select("id", "gene", pl.col("misfit_d", "misfit_s").cast(pl.Float32))
    )
    logger.info(f"MisFit: scores for {out.height:,} of {snvs.height:,} (SNV, gene) pairs")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(output_path)


def _find_column(names, pattern):
    hits = [c for c in names if re.search(pattern, c, re.I)]
    if len(hits) != 1:
        raise ValueError(f"expected one column matching {pattern!r}, got {hits} of {list(names)}")
    return hits[0]


def prepare_rovher(vep_processed_path, rovher_path, output_path):
    """RovHer (Pang et al., Nat Genet 58:2502, 2026) per variant as rovher.

    The release (All_RovHer_Scores*.txt, tab-separated, ~80M SNVs of dbNSFP) holds the raw
    MARS output, a predicted FDR (median ~0.9). When the median over the whole file is > 0.5,
    rovher is written as 1 - FDR, so that higher = more functional as for every other score.
    Joined on the variant only (RovHer is per variant; its authors dropped variants in more
    than one gene); max over duplicate rows. The id, score and gene columns are found by name,
    as their spelling varies between releases.
    Writes (id, rovher); merge_all_pre_cadd left-joins it on id.
    """
    names = pl.read_csv(rovher_path, separator="\t", n_rows=0).columns
    id_col = _find_column(names, r"snp|^id$|variant")
    score_col = _find_column(names, r"rovher")
    logger.info(f"RovHer: columns {names} -> id {id_col!r}, score {score_col!r}")
    rv = pl.scan_csv(rovher_path, separator="\t", infer_schema=False).select(
        key=pl.concat_str(
            pl.lit("chr"),
            pl.col(id_col).str.replace(r"^chr", "").str.replace_all("_", ":"),
        ),
        rovher=pl.col(score_col).cast(pl.Float64, strict=False),
    ).drop_nulls("rovher")
    median = rv.select(pl.col("rovher").median()).collect(engine="streaming").item()
    flip = median > 0.5
    logger.info(f"RovHer: median {median:.4f} over the file" + (": raw FDR scale, writing 1 - score" if flip else ""))
    if flip:
        rv = rv.with_columns(rovher=1 - pl.col("rovher"))

    snvs = _dataset_snvs(vep_processed_path).select(
        "id", key=pl.concat_str(pl.col("chrom"), pl.col("pos").cast(pl.Utf8), "ref", "alt", separator=":")
    ).unique().collect()
    out = (
        rv.join(snvs.lazy(), on="key", how="inner")
        .group_by("id")
        .agg(pl.col("rovher").max().cast(pl.Float32))
        .collect(engine="streaming")
    )
    logger.info(f"RovHer: scores for {out.height:,} of {snvs['id'].n_unique():,} SNVs")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(output_path)


# ── Step 2c: AbExp ─────────────────────────────────────────────────────────


def merge_abexp(vep_processed_path, abexp_dir, output_path):
    """AbExp v1.1 per (variant, gene): min and max |score| over the tissues.

    The AbExp table is long (one row per variant x gene x tissue; chr22 alone has
    7.9e9 rows), so it is semi-joined to the variants and aggregated while streaming,
    never materialized per tissue. Only abexp_min and abexp_abs_max are used
    downstream (the per-tissue columns were never selected).
    """
    logger.info("Loading VEP-processed annotations for AbExp")
    varm = (
        pl.scan_parquet(vep_processed_path)
        .select("chrom", pl.col("pos").cast(pl.Int64).alias("end"), "ref", "alt",
                pl.col("region").alias("gene"))
        .unique()
        .collect()
    )
    chroms = varm["chrom"].unique().sort().to_list()
    logger.info(f"Processing AbExp for {len(chroms)} chromosomes, {varm.height} keys")

    keys = ["chrom", "end", "ref", "alt", "gene"]
    chrom_dfs = []
    for chrom in tqdm(chroms):
        v = varm.filter(pl.col("chrom") == chrom)
        lo, hi = v["end"].min(), v["end"].max()
        scores_chrom = (
            pl.scan_parquet(abexp_dir + chrom)
            .select("end", "ref", "alt", "gene", "abexp_v1.1")
            # position range first: lets the scan skip row groups
            .filter(pl.col("end").is_between(lo, hi))
            .with_columns(chrom=pl.lit(chrom))
            .join(v.lazy(), on=keys, how="semi")
            .group_by(keys)
            .agg(
                abexp_min=pl.col("abexp_v1.1").min(),
                abexp_abs_max=pl.col("abexp_v1.1").abs().max(),
            )
            .collect(engine="streaming")
        )
        chrom_dfs.append(scores_chrom)
        logger.info(f"  AbExp done for {chrom}: {scores_chrom.height} (variant, gene) pairs")

    all_scores = (
        pl.concat(chrom_dfs)
        .with_columns(
            id=pl.concat_str(["chrom", pl.col("end").cast(pl.Utf8), "ref", "alt"], separator=":")
        )
        .rename({"end": "pos", "gene": "region"})
        .select("id", "chrom", "pos", "ref", "alt", "region", "abexp_min", "abexp_abs_max")
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = f"{output_path}.tmp"
    all_scores.write_parquet(tmp)
    os.replace(tmp, output_path)
    logger.info(f"AbExp scores written to {output_path}")


# ── Step 2d: Protein domains ───────────────────────────────────────────────

# Ensembl 113 (= GENCODE 47, the VEP 113 cache) BioMart; www.ensembl.org always serves the latest release
ENSEMBL_113_BIOMART = "https://oct2024.archive.ensembl.org/biomart/martservice"
# BioMart attribute -> column of ginfo_file (BioMart's header, in snake case)
BIOMART_GENE_COLUMNS = {
    "ensembl_gene_id": "gene_stable_id",
    "external_gene_name": "gene_name",
    "uniprot_gn_id": "uniprotkb_gene_name_id",
    "uniprot_gn_symbol": "uniprotkb_gene_name_symbol",
    "gene_biotype": "gene_type",
    "transcript_is_canonical": "ensembl_canonical",
}


def download_biomart_genes(output_path, url=ENSEMBL_113_BIOMART):
    """ginfo_file from Ensembl BioMart: one row per (gene, UniProtKB gene-name id) of every gene's
    Ensembl canonical transcript, with the columns BIOMART_GENE_COLUMNS (the ones
    prepare_protein_domains and merge_cpt1 read). BioMart can end a response early without an
    error, so the query asks for its completion stamp and fails without it."""
    import urllib.parse
    import urllib.request

    attributes = "".join(f'<Attribute name="{a}"/>' for a in BIOMART_GENE_COLUMNS)
    query = (
        '<?xml version="1.0" encoding="UTF-8"?><!DOCTYPE Query>'
        '<Query virtualSchemaName="default" formatter="TSV" header="0" uniqueRows="1" completionStamp="1">'
        '<Dataset name="hsapiens_gene_ensembl" interface="default">'
        f'<Filter name="transcript_is_canonical" excluded="0"/>{attributes}</Dataset></Query>'
    )
    data = urllib.parse.urlencode({"query": query}).encode()
    logger.info(f"BioMart query to {url}")
    with urllib.request.urlopen(urllib.request.Request(url, data=data), timeout=1800) as r:
        text = r.read().decode()
    lines = text.rstrip("\n").split("\n")
    if not lines or lines[-1] != "[success]":
        raise RuntimeError(f"BioMart response incomplete (no [success] stamp): {text[-300:]!r}")
    rows = [line.split("\t") for line in lines[:-1]]
    names = list(BIOMART_GENE_COLUMNS.values())
    bad = [r for r in rows if len(r) != len(names)]
    if bad:
        raise RuntimeError(f"BioMart rows with {len(bad[0])} fields, not {len(names)}: {bad[0]}")
    genes = (
        pl.DataFrame(rows, schema=names, orient="row")
        .with_columns(pl.col(pl.String).replace("", None))
        .with_columns(pl.col("ensembl_canonical").cast(pl.Int64))
        .unique()
        .sort("gene_stable_id", "uniprotkb_gene_name_id", nulls_last=True)
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    genes.write_parquet(output_path)
    logger.info(f"BioMart: {genes.height:,} rows, {genes['gene_stable_id'].n_unique():,} genes -> {output_path}")


def _read_mobidb(mobi_db_file, ginfo):
    """MobiDB disorder and LIP regions of the ginfo proteins (prepare_protein_domains)."""
    logger.info(f"Loading MobiDB from {mobi_db_file}")
    mobi_df_raw = pl.read_csv(
        mobi_db_file,
        separator="\t",
        has_header=False,
        new_columns=[
            "uniprot_id",
            "feature",
            "protein_regions",
            "disorder_content",
            "disorder_count",
            "length",
        ],
    )
    mobi_df = (
        mobi_df_raw.join(
            ginfo.select(["uniprot_id", "region"]).unique(),
            on="uniprot_id",
            how="inner",
        )
        .with_columns(pl.col("protein_regions").str.split(","))
        .explode("protein_regions")
        .with_columns(
            pl.col("protein_regions")
            .str.split_exact("..", 1)
            .struct.rename_fields(["domain_start", "domain_end"])
            .alias("protein_region_struct")
        )
        .unnest("protein_region_struct")
        .with_columns(
            [
                pl.col("domain_start").cast(pl.Int64),
                pl.col("domain_end").cast(pl.Int64),
            ]
        )
        .with_columns(
            mobi_feature_source=pl.col("feature").str.split("-").list.get(0),
            mobi_feature_type=pl.col("feature").str.split("-").list.get(1),
            mobi_feature_subtype=pl.col("feature").str.split("-").list.get(2),
        )
        .with_columns(
            mobi_full_disorder_priority=(
                (pl.col("mobi_feature_source") == "curated")
                & (pl.col("mobi_feature_type") == "disorder")
            ),
            mobi_curated_disorder_priority=(
                (pl.col("mobi_feature_source") == "curated")
                & (pl.col("mobi_feature_type") == "disorder")
                & (pl.col("mobi_feature_subtype") == "priority")
            ),
            mobi_full_lip_priority=(
                (pl.col("mobi_feature_type") == "lip")
                & (pl.col("mobi_feature_subtype") == "priority")
            ),
        )
        .filter(
            pl.col("mobi_full_disorder_priority")
            | pl.col("mobi_curated_disorder_priority")
            | pl.col("mobi_full_lip_priority")
        )
        .select(
            [
                "region",
                "uniprot_id",
                "domain_start",
                "domain_end",
                "mobi_full_disorder_priority",
                "mobi_curated_disorder_priority",
                "mobi_full_lip_priority",
            ]
        )
        .unique()
    )
    return mobi_df


MOBI_COLUMNS = ["mobi_full_disorder_priority", "mobi_curated_disorder_priority", "mobi_full_lip_priority"]


def prepare_protein_domains(ginfo_file, mobi_db_file, ted_file, lc_file, output_path):
    """
    Load and process protein domain annotations from:
      - MobiDB  (disorder regions, LIP regions; optional: not a PERLoF input. Without a file the
        mobi_* columns are all False)
      - TED     (structural domain boundaries)
      - Low-complexity domains (Cascarina 2021)

    Output parquet columns:
      region, uniprot_id, domain_start, domain_end,
      mobi_full_disorder_priority, mobi_curated_disorder_priority,
      mobi_full_lip_priority, ted_domain, low_complexity_domain
    """
    logger.info(f"Loading gene info from {ginfo_file}")
    ginfo = (
        pl.read_parquet(ginfo_file)
        .filter(pl.col("ensembl_canonical") == 1)
        .select(
            [
                "gene_stable_id",
                "gene_name",
                "uniprotkb_gene_name_id",
                "uniprotkb_gene_name_symbol",
                "gene_type",
            ]
        )
        .rename(
            {
                "gene_stable_id": "region",
                "uniprotkb_gene_name_id": "uniprot_id",
            }
        )
        .filter(pl.col("gene_type") == "protein_coding")
    )

    # ── MobiDB ────────────────────────────────────────────────────────────
    if not mobi_db_file:
        logger.info("No MobiDB file: the mobi_* columns are all False")
        mobi_df = pl.DataFrame(
            schema={"region": pl.String, "uniprot_id": pl.String, "domain_start": pl.Int64,
                    "domain_end": pl.Int64, **{c: pl.Boolean for c in MOBI_COLUMNS}}
        )
    else:
        mobi_df = _read_mobidb(mobi_db_file, ginfo)
    logger.info(f"  MobiDB: {len(mobi_df)} domain entries")

    # ── TED domains ───────────────────────────────────────────────────────
    logger.info(f"Loading TED domains from {ted_file}")
    ted_df_raw = pl.read_csv(ted_file, separator="\t", has_header=False)
    # name columns column_1..N by position: polars >= 2 numbers its default names from 0
    ted_df_raw.columns = [f"column_{i}" for i in range(1, ted_df_raw.width + 1)]
    ted_df = (
        ted_df_raw.with_columns(
            uniprot_id=pl.col("column_1").str.split("-").list.get(1),
        )
        .with_columns(pl.col("column_4").str.split("_"))
        .explode("column_4")
        .with_columns(
            pl.col("column_4")
            .str.split_exact("-", 1)
            .struct.rename_fields(["domain_start", "domain_end"])
            .alias("protein_region_struct")
        )
        .unnest("protein_region_struct")
        .with_columns(
            [
                pl.col("domain_start").cast(pl.Int64),
                pl.col("domain_end").cast(pl.Int64),
            ],
            ted_domain=pl.lit(True),
        )
        .select(["uniprot_id", "domain_start", "domain_end", "ted_domain"])
        .unique()
        .join(
            ginfo.select(["uniprot_id", "region"]).unique(),
            on="uniprot_id",
            how="inner",
        )
    )
    logger.info(f"  TED: {len(ted_df)} domain entries")

    # ── Low-complexity domains ─────────────────────────────────────────────
    logger.info(f"Loading low-complexity domains from {lc_file}")
    lc_df_raw = pl.read_csv(lc_file, separator="\t")
    lc_df = (
        lc_df_raw.filter(pl.col("Organism") == "H. sapiens")
        .rename({"Protein ID": "uniprot_id"})
        .with_columns(
            pl.col("Domain Boundaries")
            .str.strip_chars("()")
            .str.split_exact("-", 1)
            .struct.rename_fields(["domain_start", "domain_end"])
            .alias("protein_region_struct")
        )
        .unnest("protein_region_struct")
        .with_columns(
            [
                pl.col("domain_start").cast(pl.Int64),
                pl.col("domain_end").cast(pl.Int64),
            ],
            low_complexity_domain=pl.lit(True),
        )
        .select(["uniprot_id", "domain_start", "domain_end", "low_complexity_domain"])
        .unique()
        .join(
            ginfo.select(["uniprot_id", "region"]).unique(),
            on="uniprot_id",
            how="inner",
        )
    )
    logger.info(f"  Low-complexity: {len(lc_df)} domain entries")

    # ── Combine ───────────────────────────────────────────────────────────
    logger.info("Combining all domain annotations")
    all_domains = pl.concat([mobi_df, ted_df, lc_df], how="diagonal").fill_null(False)
    logger.info(f"Total domain entries: {len(all_domains)}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    all_domains.write_parquet(output_path)
    logger.info(f"Protein domain annotations written to {output_path}")


# ── Step 2e: ENCODE cCRE ──────────────────────────────────────────────────

# cCRE type → output boolean column name mapping
CCRE_COLUMN_MAP = {
    "PLS": "encode_pls",
    "pELS": "encode_pels",
    "dELS": "encode_dels",
    "CA": "encode_ca",
    "CA-CTCF": "encode_ca-ctcf",
    "CA-TF": "encode_ca-tf",
    "CA-H3K4me3": "encode_ca-h3k4me3",
    "TF": "encode_tf",
    "Not annotated in ENCODE": "not_annotated_in_encode",
}


def _covered(positions, starts, ends):
    """Whether each position lies in [start, end) of any interval (numpy arrays)."""
    hit = np.zeros(len(positions), dtype=bool)
    if len(starts) == 0:
        return hit
    order = np.argsort(starts, kind="stable")
    starts, ends = starts[order], ends[order]
    # merge overlapping / adjacent intervals so ends are increasing
    run_end = np.maximum.accumulate(ends)
    new = np.r_[True, starts[1:] > run_end[:-1]]
    m_starts = starts[new]
    m_ends = np.maximum.reduceat(ends, np.flatnonzero(new))
    idx = np.searchsorted(m_starts, positions, side="right") - 1
    ok = idx >= 0
    hit[ok] = positions[ok] < m_ends[idx[ok]]
    return hit


def prepare_encode(variant_metadata_path, encode_bed_file, output_path):
    """
    Annotate variants with ENCODE cCRE (candidate cis-Regulatory Element) types.

    Produces boolean columns for each cCRE type:
      encode_pls, encode_pels, encode_dels, encode_ca, encode_ca-ctcf,
      encode_ca-tf, encode_ca-h3k4me3, encode_tf, not_annotated_in_encode

    A variant overlaps a cCRE when Start <= pos < End (pos as given in the
    variant metadata, BED Start/End as read), as in the earlier PyRanges
    join of [pos, pos + 1). Runs one chromosome at a time with interval
    lookups in numpy, so memory stays bounded for hundreds of millions of variants.

    Input:
      variant_metadata_path – parquet with at minimum columns: id, chrom, pos
      encode_bed_file        – ENCODE cCRE BED file (e.g. ENCFF420VPZ.bed);
                               the BlockCount column must contain the cCRE type.
    Output: parquet with columns: id, encode_pls, …, not_annotated_in_encode
    """
    logger.info(f"Loading ENCODE cCRE BED from {encode_bed_file}")
    cres = pl.from_pandas(
        pr.read_bed(encode_bed_file, as_df=True)[["Chromosome", "Start", "End", "BlockCount"]]
        .astype({"Chromosome": str, "BlockCount": str})
    ).rename({"BlockCount": "Feature"})

    vm = pl.scan_parquet(variant_metadata_path).select(["id", "chrom", "pos"])
    chroms = vm.select(pl.col("chrom").cast(pl.Utf8).unique()).collect()["chrom"].to_list()
    type_cols = {f: c for f, c in CCRE_COLUMN_MAP.items() if f != "Not annotated in ENCODE"}
    encode_bool_cols = list(CCRE_COLUMN_MAP.values())

    parts_dir = Path(output_path).parent / "encode_parts"
    parts_dir.mkdir(parents=True, exist_ok=True)
    n_annotated = n_total = 0
    for chrom in sorted(chroms):
        v = (
            vm.filter(pl.col("chrom").cast(pl.Utf8) == chrom)
            .select(["id", "pos"])
            .unique(subset=["id"], keep="first")
            .collect()
        )
        pos = v["pos"].cast(pl.Int64).to_numpy()
        c = cres.filter(pl.col("Chromosome") == chrom)
        any_hit = _covered(pos, c["Start"].to_numpy(), c["End"].to_numpy())
        cols = {}
        for feature, col in type_cols.items():
            ct = c.filter(pl.col("Feature") == feature)
            cols[col] = _covered(pos, ct["Start"].to_numpy(), ct["End"].to_numpy())
        cols["not_annotated_in_encode"] = ~any_hit
        v.select("id").with_columns(
            [pl.Series(col, cols[col]) for col in encode_bool_cols]
        ).write_parquet(parts_dir / f"{chrom}.parquet")
        n_annotated += int(any_hit.sum())
        n_total += v.height
        logger.info(f"  ENCODE {chrom}: {int(any_hit.sum()):,} / {v.height:,} in a cCRE")

    logger.info(
        f"Annotated {n_annotated:,} / {n_total:,} variants with at least one ENCODE cCRE"
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    pl.scan_parquet(str(parts_dir / "*.parquet")).sink_parquet(output_path)
    shutil.rmtree(parts_dir)
    logger.info(f"ENCODE annotations written to {output_path}")


# ── Step 2f: CPT-1 ────────────────────────────────────────────────────────


def build_uniprot_entry_map(idmap_path, output_path):
    """UniProt accession -> entry name without its `_HUMAN` suffix (csv: id, gene), from the
    UniProt idmapping (HUMAN_9606_idmapping.dat.gz: accession, id type, value). CPT-1 names its
    files by entry name (`<gene>_HUMAN.csv.gz`); merge_cpt1 reads this map."""
    import gzip

    ids, genes = [], []
    opener = gzip.open if str(idmap_path).endswith(".gz") else open
    with opener(idmap_path, "rt") as fh:
        for line in fh:
            acc, kind, value = line.rstrip("\n").split("\t", 2)
            if kind == "UniProtKB-ID" and value.endswith("_HUMAN"):
                ids.append(acc)
                genes.append(value.removesuffix("_HUMAN"))
    out = pl.DataFrame({"id": ids, "gene": genes}).unique().sort("id")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(output_path)
    logger.info(f"UniProt entry names: {out.height:,} accessions written to {output_path}")


def cpt1_files(cpt1_dir) -> dict:
    """entry name (without `_HUMAN`) -> path of its CPT-1 file, for every `<ENTRY>_HUMAN.csv.gz`
    anywhere below cpt1_dir: in one folder (CPT1_all_proteins/) or in the three folders of the
    Zenodo zips."""
    files = {}
    for path in sorted(Path(cpt1_dir).rglob("*_HUMAN.csv.gz")):
        entry = path.name.removesuffix("_HUMAN.csv.gz")
        if entry in files:
            logger.warning(f"CPT-1: {entry} in {files[entry]} and {path}; using the first")
            continue
        files[entry] = path
    return files


def merge_cpt1(vep_processed_path, cpt1_dir, uniprot_map_file, ginfo_file, output_path):
    """
    Load CPT-1 per-protein CSV files and build a (region, amino_acids, prot_pos,
    cpt1_llr) table for later joining.
    Requires VEP-processed output to restrict to regions present in the dataset.
    """
    logger.info(f"Loading gene info from {ginfo_file}")
    ginfo = (
        pl.read_parquet(ginfo_file)
        .filter(pl.col("ensembl_canonical") == 1)
        .select(["gene_stable_id", "uniprotkb_gene_name_id"])
        .rename({"gene_stable_id": "region", "uniprotkb_gene_name_id": "uniprot_id"})
    )

    logger.info(f"Loading UniProt entry-name map from {uniprot_map_file}")
    uniprot_entry_map = pl.read_csv(uniprot_map_file).select(
        uniprot_id=pl.col("id"),
        entry_name=pl.col("gene"),
    )

    cpt1_entry_to_region = (
        uniprot_entry_map.join(ginfo, on="uniprot_id", how="inner")
        .select(["entry_name", "region"])
        .unique()
    )

    # Restrict to regions present in the annotation data
    logger.info("Restricting CPT-1 map to regions present in VEP output")
    present_regions = (
        pl.scan_parquet(vep_processed_path).select("region").unique().collect()
    )
    cpt1_entry_to_region = cpt1_entry_to_region.join(
        present_regions, on="region", how="semi"
    )
    needed_entries = set(cpt1_entry_to_region["entry_name"].to_list())
    files = cpt1_files(cpt1_dir)
    logger.info(f"Loading CPT-1 scores for {len(needed_entries & files.keys())} of {len(needed_entries)} "
                f"proteins ({len(files)} CPT-1 files under {cpt1_dir})")

    cpt1_dfs = []
    for entry_name in tqdm(sorted(needed_entries & files.keys())):
        path = files[entry_name]
        df = (
            pl.read_csv(path)
            .rename({"CPT1_score": "cpt1_llr"})
            .with_columns(
                ref_aa=pl.col("mutant").str.slice(0, 1),
                alt_aa=pl.col("mutant").str.slice(-1, 1),
                prot_pos=pl.col("mutant").str.slice(
                    1, pl.col("mutant").str.len_chars() - 2
                ),
            )
            .with_columns(
                amino_acids=pl.col("ref_aa") + "/" + pl.col("alt_aa"),
                entry_name=pl.lit(entry_name),
            )
            .select(["entry_name", "amino_acids", "prot_pos", "cpt1_llr"])
        )
        cpt1_dfs.append(df)

    if not cpt1_dfs:
        logger.warning("No CPT-1 files found; writing empty table")
        pl.DataFrame(
            {"region": [], "amino_acids": [], "prot_pos": [], "cpt1_llr": []}
        ).write_parquet(output_path)
        return

    cpt1_scores = (
        pl.concat(cpt1_dfs)
        .join(cpt1_entry_to_region, on="entry_name", how="inner")
        .select(["region", "amino_acids", "prot_pos", "cpt1_llr"])
    )
    logger.info(f"Total CPT-1 scores: {len(cpt1_scores):,}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cpt1_scores.write_parquet(output_path)
    logger.info(f"CPT-1 scores written to {output_path}")


# ── Step 2l: ESM-C ─────────────────────────────────────────────────────────
# Precomputed per (transcript, protein position, alt aa) by
# utils/annotation/esmc/precompute_esmc_scores.py + prepare_esmc_scores.py, for GENCODE
# v40 canonical transcripts. Joined on the transcript VEP picked for the gene
# (`feature`), the protein position and both residues: a gene-level join would
# also hit variants on a different picked isoform, whose numbering does not
# line up.


def prepare_esmc(vep_processed_path, esmc_file, output_path):
    """ESM-C 600M wild-type-marginal LLR, log p(alt) - log p(ref) (lower = worse),
    for the dataset's missense SNVs.

    Writes (id, gene, esmc_llr) for the (id, gene) pairs with a score;
    merge_all_pre_cadd left-joins it on (id, gene).
    """
    score_col = "esmc_llr"
    missense = (
        pl.scan_parquet(vep_processed_path)
        .select("id", "gene", "feature", "protein_position", "amino_acids")
        # single-residue substitutions only ("R/W"); indels, stop gained
        # ("Q/*") and frameshifts ("Q/X") have no per-substitution score
        .filter(
            pl.col("amino_acids").str.contains(r"^[A-Z]/[A-Z]$")
            & ~pl.col("amino_acids").str.ends_with("/X")
        )
        .with_columns(
            enst_id=pl.col("feature").str.split(".").list.first(),
            # "123/456" (VEP --total_length) -> 123
            protein_position=pl.col("protein_position")
            .str.split("/").list.first()
            .cast(pl.Int32, strict=False),
            ref_aa=pl.col("amino_acids").str.slice(0, 1),
            alt_aa=pl.col("amino_acids").str.slice(2, 1),
        )
        .drop_nulls("protein_position")
    )
    scores = pl.scan_parquet(esmc_file).select(
        "enst_id", "protein_position", "ref_aa", "alt_aa", score_col
    )
    out = (
        missense.join(
            scores, on=["enst_id", "protein_position", "ref_aa", "alt_aa"], how="inner"
        )
        .select("id", "gene", score_col)
        .unique(["id", "gene"])
        .collect()
    )
    n_missense = missense.select(pl.len()).collect().item()
    logger.info(
        f"{score_col}: scores for {out.height:,} of {n_missense:,} "
        f"(variant, gene) missense rows"
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(output_path)
    logger.info(f"{score_col} written to {output_path}")


# ── Step 2m: AlphaFold pLDDT ───────────────────────────────────────────────
# Adapted from ukbbgym utils/annotations/add_more_annotations.py (step3a_plddt;
# not in this repository),
# split into a dataset-independent extraction (once per AlphaFold release) and
# a per-dataset lookup. Two changes: proteins longer than 2,700 aa come as
# overlapping fragments (F1, F2, ...) whose residue numbers restart at 1, so
# they are shifted back to full-length numbering; and a residue is only
# assigned to a variant if its amino acid matches VEP's reference residue,
# which drops positions of a UniProt isoform numbered differently from the
# transcript VEP picked.

AF_FRAGMENT_STEP = 200  # residue offset between consecutive AlphaFold fragments
PLDDT_ORDERED_THRESHOLD = 70

_AA3_TO_AA1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "SEC": "U",
}


def extract_alphafold_plddt(alphafold_tar, output_path):
    """Per-residue pLDDT of all models in the AlphaFold human-proteome tar.

    Writes (uniprot_id, residue_number, aa, plddt), residue_number in
    full-length UniProt numbering. Residues covered by several fragments get
    their mean pLDDT.
    """
    import gzip
    import tarfile

    logger.info(f"Extracting AlphaFold pLDDT from {alphafold_tar}")
    uids, residues, aas, plddts = [], [], [], []
    with tarfile.open(alphafold_tar, "r") as tf:
        for member in tqdm(tf, mininterval=30):
            name = member.name  # AF-<uniprot>-F<n>-model_v6.pdb.gz
            if not (member.isfile() and name.startswith("AF-") and name.endswith(".pdb.gz")):
                continue
            _, uid, fragment, _ = name.split("-", 3)
            offset = (int(fragment[1:]) - 1) * AF_FRAGMENT_STEP
            content = gzip.decompress(tf.extractfile(member).read()).decode("ascii", "ignore")
            for line in content.splitlines():
                if line.startswith("DBREF"):
                    # "DBREF  XXXX A    1  1400  UNP    A2VEC9   SSPO_HUMAN   201   1600":
                    # model residues 1-1400 are UniProt residues 201-1600
                    fields = line.split()
                    offset = int(fields[-2]) - int(fields[3])
                elif line.startswith("ATOM") and line[12:16].strip() == "CA":
                    uids.append(uid)
                    residues.append(int(line[22:26]) + offset)
                    aas.append(_AA3_TO_AA1.get(line[17:20], "X"))
                    plddts.append(float(line[60:66]))

    plddt = (
        pl.DataFrame(
            {"uniprot_id": uids, "residue_number": residues, "aa": aas, "plddt": plddts},
            schema={"uniprot_id": pl.Utf8, "residue_number": pl.Int32,
                    "aa": pl.Utf8, "plddt": pl.Float32},
        )
        .group_by("uniprot_id", "residue_number", "aa")
        .agg(pl.col("plddt").mean())
        .sort("uniprot_id", "residue_number")
    )
    n_conflict = plddt.select(
        pl.struct("uniprot_id", "residue_number").is_duplicated().sum()
    ).item()
    if n_conflict:
        logger.warning(f"{n_conflict} residues with conflicting amino acids across fragments")
    logger.info(
        f"pLDDT for {plddt['uniprot_id'].n_unique():,} proteins, "
        f"{plddt.height:,} residues"
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plddt.write_parquet(output_path)


def prepare_plddt(vep_processed_path, plddt_residues_path, idmap_path, output_path):
    """AlphaFold pLDDT at the variant's protein position, plus
    plddt_ordered = pLDDT > 70 (structured / ordered region).

    UniProt accessions are mapped to Ensembl genes via the idmapping file
    ("Ensembl" entries). Joined on (gene, protein position), keeping a residue
    only if its amino acid equals VEP's reference residue (first residue of
    `amino_acids`; not checked for insertions, whose reference is "-"). If
    several accessions of a gene match, their pLDDT is averaged.

    Covers every variant with a protein position (missense, synonymous, stop
    gained, inframe indels, frameshifts). Writes (id, gene, plddt,
    plddt_ordered) for the (id, gene) pairs with a pLDDT.
    """
    logger.info("Step 2m: Preparing AlphaFold pLDDT")
    uniprot_to_ensg = (
        pl.read_csv(
            idmap_path, separator="\t", has_header=False,
            new_columns=["uniprot_id", "id_type", "value"],
            schema_overrides={"uniprot_id": pl.Utf8, "id_type": pl.Utf8, "value": pl.Utf8},
        )
        .filter(pl.col("id_type") == "Ensembl")
        .select("uniprot_id", gene=pl.col("value").str.split(".").list.first())
        .unique()
    )
    residues = pl.scan_parquet(plddt_residues_path).join(
        uniprot_to_ensg.lazy(), on="uniprot_id"
    )

    coding = (
        pl.scan_parquet(vep_processed_path)
        .select("id", "gene", "protein_position", "amino_acids")
        .with_columns(
            # "123/456" or "123-125/456" (VEP --total_length) -> 123
            residue_number=pl.col("protein_position")
            .str.extract(r"^(\d+)", 1)
            .cast(pl.Int32),
            ref_aa=pl.col("amino_acids").str.slice(0, 1),
        )
        .drop_nulls("residue_number")
        .unique(["id", "gene"])
    )
    out = (
        coding.join(residues, on=["gene", "residue_number"], how="inner")
        .filter((pl.col("aa") == pl.col("ref_aa")) | (pl.col("ref_aa") == "-"))
        .group_by("id", "gene")
        .agg(pl.col("plddt").mean())
        .with_columns(
            plddt_ordered=(pl.col("plddt") > PLDDT_ORDERED_THRESHOLD).cast(pl.Int8)
        )
        .collect()
    )
    n_coding = coding.select(pl.len()).collect().item()
    logger.info(
        f"pLDDT for {out.height:,} of {n_coding:,} (variant, gene) rows with a "
        f"protein position; {out['plddt_ordered'].mean():.1%} ordered (pLDDT > "
        f"{PLDDT_ORDERED_THRESHOLD})"
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(output_path)
    logger.info(f"pLDDT written to {output_path}")


# ── Step 1c: SNV rows (comparator table) ───────────────────────────────────


def snv_rows(vep_processed_path, output_path):
    """The rows of vep_processed whose variant is an SNV (one-base ref and alt): the comparator
    table is built on these only, since every benchmark it enters is SNV-only."""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    (
        pl.scan_parquet(vep_processed_path)
        .filter((pl.col("ref").str.len_chars() == 1) & (pl.col("alt").str.len_chars() == 1))
        .sink_parquet(output_path)
    )


# ── Step 3: Merge all pre-CADD ─────────────────────────────────────────────


def merge_all_pre_cadd(
    vep_processed_path,
    output_path,
    absplice2_path=None,
    gpn_msa_path=None,
    abexp_path=None,
    protein_domains_path=None,
    cpt1_path=None,
    promoter_ai_file=None,
    pai3_file=None,
    encode_path=None,
    loftee2_file=None,
    alphamissense_path=None,
    alphagenome_avi_path=None,
    gpn_star_path=None,
    alphagenome_splicing_path=None,
    esmc_path=None,
    plddt_path=None,
    nmdetective_path=None,
    genebayes_shet_file=None,
    vesm_path=None,
    vesm3b_path=None,
    vesm3_path=None,
    cactus241_path=None,
    phastcons470_path=None,
    revel_path=None,
    popeve_path=None,
    misfit_path=None,
    rovher_path=None,
):
    """
    Merge external scores (except CADD) into the main annotation table:
      AlphaMissense, AbSplice2, GPN-MSA, AbExp, PromoterAI, PrimateAI3D,
      protein domains (MobiDB/TED/LC), CPT-1, ESM-C, AlphaFold pLDDT, ENCODE,
      LOFTEE-2, NMDetective, GeneBayes s_het, VESM++ / VESM_3B / VESM3, Cactus 241-way phyloP,
      phastCons 470-way, and the benchmark comparators REVEL, popEVE, MisFit and RovHer.
    Every score is optional: a source whose path is None is skipped, and its
    columns are then absent from the output (fill_nulls warns and drops them).
    Writes to output_path (the pre-CADD intermediate).
    """
    logger.info("Loading VEP-processed annotations")
    # chrX PAR-region variants can appear twice in VEP output (only tss /
    # dist_to_tss may differ between copies).  Deduplicate eagerly so all
    # downstream 1:1 join validations pass.
    annos = (
        pl.read_parquet(vep_processed_path)
        .sort("dist_to_tss", nulls_last=True)
        .unique(subset=["id", "feature"], keep="first")
        .lazy()
    )
    # the variant keys, without the joins below (for pre-filtering the genome-wide
    # PromoterAI / PrimateAI-3D tables)
    base = annos.select("chrom", "pos", "id", "gene")

    # ── AlphaMissense (step 1a) ───────────────────────────────────────────
    if alphamissense_path is not None:
        logger.info("Merging AlphaMissense scores")
        # VEP output from a run with the AlphaMissense plugin still carries its
        # own (incomplete) am_pathogenicity: replace it rather than clash.
        if "am_pathogenicity" in annos.collect_schema().names():
            logger.info("Replacing VEP-plugin am_pathogenicity with step 1a scores")
            annos = annos.drop("am_pathogenicity")
        am = pl.scan_parquet(alphamissense_path)
        annos = annos.join(am, on=["id", "gene"], how="left", validate="m:1")
    else:
        logger.info("Skipping AlphaMissense (disabled)")

    # ── AbSplice2 ─────────────────────────────────────────────────────────
    if absplice2_path is not None:
        logger.info("Merging AbSplice2 scores")
        # AbSplice2 also has fully-identical duplicate rows for chrX PAR variants.
        absplice2 = pl.scan_parquet(absplice2_path).unique()
        annos = annos.join(
            absplice2,
            on=["chrom", "pos", "ref", "alt", "gene"],
            how="left",
            validate="1:1",
        ).rename({col: col.lower() for col in absplice2.collect_schema().names()})
    else:
        logger.info("Skipping AbSplice2 (disabled)")

    # ── GPN-MSA ───────────────────────────────────────────────────────────
    if gpn_msa_path is not None:
        logger.info("Merging GPN-MSA scores")
        gpn_msa = pl.scan_parquet(gpn_msa_path)
        annos = annos.join(gpn_msa, on="id", how="left", validate="m:1")
    else:
        logger.info("Skipping GPN-MSA (disabled)")

    # ── GPN-Star ──────────────────────────────────────────────────────────
    if gpn_star_path is not None:
        logger.info("Merging GPN-Star scores")
        gpn_star = pl.scan_parquet(gpn_star_path)
        annos = annos.join(gpn_star, on="id", how="left", validate="m:1")
    else:
        logger.info("Skipping GPN-Star (disabled)")

    # ── AlphaGenome AVI ───────────────────────────────────────────────────
    if alphagenome_avi_path is not None:
        logger.info("Merging AlphaGenome AVI scores")
        avi = pl.scan_parquet(alphagenome_avi_path)
        annos = annos.join(avi, on="id", how="left", validate="m:1")
    else:
        logger.info("Skipping AlphaGenome AVI (disabled)")

    # ── AlphaGenome splicing ──────────────────────────────────────────────
    if alphagenome_splicing_path is not None:
        logger.info("Merging AlphaGenome splicing scores")
        ag_splicing = pl.scan_parquet(alphagenome_splicing_path)
        annos = annos.join(ag_splicing, on="id", how="left", validate="m:1")
    else:
        logger.info("Skipping AlphaGenome splicing (disabled)")

    # ── VESM++ (step 1b) ──────────────────────────────────────────────────
    for name, path in [("VESM++", vesm_path), ("VESM_3B", vesm3b_path), ("VESM3", vesm3_path)]:
        if path is not None:
            logger.info(f"Merging {name} scores")
            annos = annos.join(
                pl.scan_parquet(path), on=["id", "gene"], how="left", validate="m:1"
            )
        else:
            logger.info(f"Skipping {name} (disabled)")

    # ── Conservation: Cactus 241-way phyloP, phastCons 470-way ────────────
    for name, path in [("Cactus 241-way phyloP", cactus241_path),
                       ("phastCons 470-way", phastcons470_path)]:
        if path is not None:
            logger.info(f"Merging {name} scores")
            annos = annos.join(pl.scan_parquet(path), on="id", how="left", validate="m:1")
        else:
            logger.info(f"Skipping {name} (disabled)")

    # # ── AbExp ─────────────────────────────────────────────────────────────
    if abexp_path is not None:
        logger.info("Merging AbExp scores")
        abexp = pl.scan_parquet(abexp_path).drop(["chrom", "ref", "alt", "pos"])
        annos = annos.join(abexp, on=["id", "region"], how="left", validate="1:1")
    else:
        logger.info("Skipping AbExp (disabled)")

    # ── PromoterAI ────────────────────────────────────────────────────────
    if promoter_ai_file is not None:
        logger.info("Merging PromoterAI scores")
        # The PromoterAI file is genome-wide: restrict it to the positions of these
        # variants before building ids and grouping (building ids for the whole file
        # ran out of memory even for 1M-variant parts).
        ranges = base.group_by("chrom").agg(
            lo=pl.col("pos").min().cast(pl.Int64), hi=pl.col("pos").max().cast(pl.Int64)
        ).collect()
        in_range = pl.any_horizontal(
            [
                (pl.col("chrom") == c) & pl.col("pos").cast(pl.Int64).is_between(lo, hi)
                for c, lo, hi in ranges.iter_rows()
            ]
        )
        promoter_ai = (
            pl.scan_parquet(promoter_ai_file)
            .filter(in_range)
            .with_columns(
                pl.concat_str(
                    [
                        pl.col("chrom"),
                        pl.col("pos").cast(pl.Utf8),
                        pl.col("ref"),
                        pl.col("alt"),
                    ],
                    separator=":",
                ).alias("id")
            )
            .rename(
                {"gene": "gene_name", "gene_id": "gene", "promoterAI": "promoterai"}
            )
            .with_columns(pl.col("promoterai").abs().alias("promoterai_abs"))
            .select("promoterai", "promoterai_abs", "id", "gene")
            .join(base.select("id", "gene").unique(), on=["id", "gene"], how="semi")
            # one score per (id, gene): the one with the largest |score|
            .group_by(["gene", "id"])
            .agg(
                pl.col("promoterai")
                .sort_by(pl.col("promoterai_abs"), descending=True)
                .first()
            )
            .collect()
        )
        annos = annos.join(
            promoter_ai.lazy(), how="left", on=["id", "gene"], validate="m:1"
        )
    else:
        logger.info("Skipping PromoterAI (disabled)")

    # ── PrimateAI-3D ─────────────────────────────────────────────────────
    if pai3_file is not None:
        logger.info("Merging PrimateAI-3D scores")
        paidf = (
            pl.scan_parquet(pai3_file)
            .join(base.select("id").unique(), on="id", how="semi")
            .collect()
        )
        annos = annos.join(paidf.lazy(), how="left", on=["id", "feature"], validate="1:1")
    else:
        logger.info("Skipping PrimateAI-3D (disabled)")

    # ── Protein domains ───────────────────────────────────────────────────
    schema_names = annos.collect_schema().names()
    if protein_domains_path is None:
        logger.info("Skipping protein domain annotations (disabled)")
    elif "protein_position" in schema_names:
        logger.info("Merging protein domain annotations")
        all_domains = pl.read_parquet(protein_domains_path)
        anno_coding = (
            annos.select(["id", "region", "protein_position"])
            .drop_nulls("protein_position")
            .with_columns(pos_raw=pl.col("protein_position").str.split("/").list.get(0))
            .with_columns(split_struct=pl.col("pos_raw").str.split_exact("-", 1))
            .with_columns(
                aa_start=pl.col("split_struct")
                .struct.field("field_0")
                .cast(pl.Int32, strict=False),
                aa_end=pl.col("split_struct")
                .struct.field("field_1")
                .fill_null(pl.col("split_struct").struct.field("field_0"))
                .cast(pl.Int32, strict=False),
            )
            .select(["id", "region", "aa_start", "aa_end"])
            .collect()
        )

        overlap_df = (
            anno_coding.lazy()
            .join(all_domains.lazy(), on="region", how="inner")
            .filter(
                (
                    (pl.col("aa_start") <= pl.col("domain_end"))
                    & (pl.col("aa_start") >= pl.col("domain_start"))
                )
                | (
                    (pl.col("aa_end") <= pl.col("domain_end"))
                    & (pl.col("aa_end") >= pl.col("domain_start"))
                )
            )
            .group_by(["id", "region", "aa_start", "aa_end"])
            .agg(
                pl.col("mobi_full_disorder_priority").max(),
                pl.col("mobi_curated_disorder_priority").max(),
                pl.col("mobi_full_lip_priority").max(),
                pl.col("ted_domain").max(),
                pl.col("low_complexity_domain").max(),
            )
            # Collapse to unique (id, region) pairs
            .group_by(["id", "region"])
            .agg(
                pl.col("mobi_full_disorder_priority").max(),
                pl.col("mobi_curated_disorder_priority").max(),
                pl.col("mobi_full_lip_priority").max(),
                pl.col("ted_domain").max(),
                pl.col("low_complexity_domain").max(),
            )
            .collect()
        )

        # Fill after the join: a left join never matches a null region, so filling
        # before it would leave variants outside any gene with null domain flags.
        annos = annos.join(
            overlap_df.lazy(), on=["id", "region"], how="left", validate="1:1"
        ).with_columns(
            pl.col("mobi_full_disorder_priority").fill_null(False),
            pl.col("mobi_curated_disorder_priority").fill_null(False),
            pl.col("mobi_full_lip_priority").fill_null(False),
            pl.col("ted_domain").fill_null(False),
            pl.col("low_complexity_domain").fill_null(False),
        )

    # ── CPT-1 ─────────────────────────────────────────────────────────────
    if cpt1_path is None:
        logger.info("Skipping CPT-1 (disabled)")
    elif (
        "protein_position" in annos.collect_schema().names()
        and "amino_acids" in annos.collect_schema().names()
    ):
        logger.info("Merging CPT-1 scores")
        cpt1_scores = pl.scan_parquet(cpt1_path)
        annos = (
            annos.with_columns(
                prot_pos=pl.col("protein_position").str.split("/").list.get(0)
            )
            .join(cpt1_scores, on=["region", "amino_acids", "prot_pos"], how="left")
            .drop("prot_pos")
        )

    # ── ESM-C (step 2l) ───────────────────────────────────────────────────
    if esmc_path is not None:
        logger.info("Merging ESM-C scores")
        esmc = pl.scan_parquet(esmc_path)
        annos = annos.join(esmc, on=["id", "gene"], how="left", validate="m:1")
    else:
        logger.info("Skipping ESM-C (disabled)")

    # ── AlphaFold pLDDT (step 2m) ─────────────────────────────────────────
    if plddt_path is not None:
        logger.info("Merging AlphaFold pLDDT")
        plddt = pl.scan_parquet(plddt_path)
        annos = annos.join(plddt, on=["id", "gene"], how="left", validate="m:1")
    else:
        logger.info("Skipping AlphaFold pLDDT (disabled)")

    # ── ENCODE ────────────────────────────────────────────────────────────
    # ENCODE is position-based (not gene-specific) → join on id only.
    if encode_path is not None:
        logger.info("Merging ENCODE cCRE annotations")
        encode_bool_cols = list(CCRE_COLUMN_MAP.values())
        encode_df = pl.scan_parquet(encode_path).select(["id"] + encode_bool_cols)
        annos = annos.join(encode_df, on="id", how="left", validate="m:1")
    else:
        logger.info("Skipping ENCODE (disabled)")

    # ── LOFTEE-2 ──────────────────────────────────────────────────────────
    # Precomputed LOFTEE-2 (gnomAD v4 flagship paper, Supplementary Dataset 1):
    # covers only stop-gained / essential-splice SNVs, so indels (incl.
    # frameshifts) and all other variants get loftee2_is_na = 1.
    if loftee2_file is not None:
        logger.info(f"Merging LOFTEE-2 annotations from {loftee2_file}")
        loftee2 = (
            pl.read_csv(
                loftee2_file,
                separator="\t",
                columns=["chrom", "pos", "ref", "alt", "gene_id", "relaxed", "strict"],
                schema_overrides={
                    "chrom": pl.Utf8,
                    "pos": pl.Utf8,
                    "relaxed": pl.Utf8,
                    "strict": pl.Utf8,
                },
            )
            .select(
                pl.concat_str(
                    [pl.col("chrom"), pl.col("pos"), pl.col("ref"), pl.col("alt")],
                    separator=":",
                ).alias("id"),
                pl.col("gene_id").alias("gene"),
                (pl.col("relaxed").str.to_lowercase() == "true")
                .cast(pl.Int8)
                .alias("loftee2_relaxed"),
                (pl.col("strict").str.to_lowercase() == "true")
                .cast(pl.Int8)
                .alias("loftee2_strict"),
            )
            # Max over transcripts: relaxed/strict in any transcript of the
            # gene makes the variant relaxed/strict for that gene.
            .group_by(["id", "gene"])
            .agg(pl.col("loftee2_relaxed").max(), pl.col("loftee2_strict").max())
            .with_columns(loftee2_is_na=pl.lit(0, dtype=pl.Int8))
        )
        annos = annos.join(
            loftee2.lazy(), on=["id", "gene"], how="left", validate="m:1"
        ).with_columns(
            pl.col("loftee2_relaxed").fill_null(0),
            pl.col("loftee2_strict").fill_null(0),
            pl.col("loftee2_is_na").fill_null(1),
        )
    else:
        logger.info("Skipping LOFTEE-2 (disabled)")

    # ── NMDetective ───────────────────────────────────────────────────────
    # Stop-gain SNVs only; everything else stays null (fill_nulls adds _is_na).
    if nmdetective_path is not None:
        logger.info("Merging NMDetective predictions")
        nmd = pl.scan_parquet(nmdetective_path)
        annos = annos.join(nmd, on=["id", "gene"], how="left", validate="m:1")
    else:
        logger.info("Skipping NMDetective (disabled)")

    # ── GeneBayes s_het ───────────────────────────────────────────────────
    # Per-gene constraint (Zeng et al. 2024 Nat Genet): posterior mean and
    # 95% CI of s_het, constant across all variants of a gene. s_het spans
    # ~1e-5..1, so log10 copies are added too. Genes without an estimate
    # stay null (fill_nulls adds _is_na).
    if genebayes_shet_file is not None:
        logger.info(f"Merging GeneBayes s_het from {genebayes_shet_file}")
        shet_cols = ["post_mean", "post_lower_95", "post_upper_95"]
        shet = (
            pl.read_csv(
                genebayes_shet_file,
                separator="\t",
                columns=["ensg"] + shet_cols,
            )
            .select(
                pl.col("ensg").str.split(".").list.first().alias("gene"),
                *[pl.col(c).alias(f"shet_{c}") for c in shet_cols],
                *[pl.col(c).log10().alias(f"shet_log10_{c}") for c in shet_cols],
            )
        )
        annos = annos.join(shet.lazy(), on="gene", how="left", validate="m:1")
    else:
        logger.info("Skipping GeneBayes s_het (disabled)")

    # ── REVEL, popEVE, MisFit, RovHer (step 2k) ───────────────────────────
    # Benchmark comparators; variants they do not rate stay null (fill_nulls adds _is_na).
    for name, path, on in [("REVEL", revel_path, ["id", "gene"]), ("popEVE", popeve_path, ["id"]),
                           ("MisFit", misfit_path, ["id", "gene"]), ("RovHer", rovher_path, ["id"])]:
        if path is not None:
            logger.info(f"Merging {name} scores")
            annos = annos.join(pl.scan_parquet(path), on=on, how="left", validate="m:1")
        else:
            logger.info(f"Skipping {name} (disabled)")

    logger.info(f"Writing pre-CADD annotations to {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    annos.sink_parquet(output_path, engine="streaming")
    logger.info("Pre-CADD merge complete")


# ── Step 4: finalize (optional CADD join) ─────────────────────────────────


def finalize_annotations(nocadd_path, cadd_file, annotation_columns, output_path):
    """
    Optionally merge CADD scores, then write the finalized annotation table.
    Casts all float64 columns to float32 to reduce disk size.
    With cadd_file=None the CADD join is skipped; column names are still
    lowercased and floats cast, so the output schema conventions do not depend
    on whether CADD ran.
    """
    logger.info("Loading pre-CADD annotations")
    gc.collect()
    annos = pl.scan_parquet(nocadd_path)

    if cadd_file is not None:
        logger.info(f"Loading CADD scores from {cadd_file}")
        cadd = (
            pl.scan_parquet(cadd_file)
            .with_columns(
                pl.concat_str(
                    [
                        "chr" + pl.col("#Chrom"),
                        pl.col("Pos"),
                        pl.col("Ref"),
                        pl.col("Alt"),
                    ],
                    separator=":",
                ).alias("id"),
                pl.col("GeneID").alias("region"),
            )
            .drop(["#Chrom", "Pos", "Ref", "Alt", "GeneID"])
        )
        to_lower_renamer = {i: i.lower() for i in cadd.columns}
        cadd = cadd.rename(to_lower_renamer)
        col_set = list(set(["id", "region"] + annotation_columns))
        col_set = [col for col in col_set if col in cadd.columns]
        logger.info(f"Joining columns from cadd: {col_set}")
        gene_set = set(annos.select(pl.col("region").unique()).collect().to_series())
        logger.info(f"Filtering CADD for {len(gene_set)} genes")
        cadd_small = cadd.select(*col_set).filter(pl.col("region").is_in(gene_set))

        logger.info("Joining CADD scores")
        annos = annos.join(cadd_small, on=["id", "region"], how="left")
    else:
        logger.info("Skipping CADD (disabled)")
    annos = annos.rename({col: col.lower() for col in annos.collect_schema().names()})

    logger.info("Casting float64 columns to float32")
    float64_cols = [name for name, dtype in annos.schema.items() if dtype == pl.Float64]
    annos = annos.with_columns([pl.col(c).cast(pl.Float32) for c in float64_cols])

    logger.info(f"Writing final annotations to {output_path}")
    annos.sink_parquet(output_path, engine="streaming")
    logger.info("Done")


# ── Step 5: Fill nulls ──────────────────────────────────────────────────────


def fill_nulls(input_path, annotation_specs, cols_to_keep, output_path, keep_consequences=True):
    """
    Fill missing values, add per-column _is_na indicators, and select the
    final output schema.

    annotation_specs: dict mapping column name → [fill_value]  (from config).
        fill_value may also be "min" or "max": the column's own min / max over
        its non-null values (as annotate_AGavi_GPNstar.ipynb does for
        AlphaGenome AVI and GPN-Star, whose benign end is data-dependent).
    cols_to_keep: list of columns to keep in the output
    Consequence columns (consequence_*) are kept (with keep_consequences) and filled
    with 0; no _is_na indicator is added for them.
    """
    fill_value_mapping = {col: vals[0] for col, vals in annotation_specs.items()}

    logger.info(f"Reading annotations from {input_path}")
    annos = pl.scan_parquet(input_path)

    logger.info("Filling consequence columns with 0")
    consequence_cols = [
        col for col in annos.collect_schema().names() if col.startswith("consequence_")
    ] if keep_consequences else []
    consequence_col_fills = {col: 0 for col in consequence_cols}
    fill_vals = {**fill_value_mapping, **consequence_col_fills}

    all_cols = cols_to_keep + consequence_cols
    schema_cols = set(annos.collect_schema().names())
    missing = set(all_cols) - schema_cols
    if missing:
        logger.warning(
            f"Columns in config but absent from parquet (will be skipped): {missing}"
        )
    all_cols = [c for c in all_cols if c in schema_cols]
    logger.info(f"Selecting {len(all_cols)} cols")
    annos = annos.select(all_cols)

    # Only fill columns that are actually present after selection (guards against
    # annotation_specs entries not listed in annotation_columns).
    schema_names = set(annos.collect_schema().names())
    fill_vals = {col: val for col, val in fill_vals.items() if col in schema_names}

    # Resolve data-dependent fills ("min" / "max") in one pass over the data.
    stat_cols = {col: val for col, val in fill_vals.items() if val in ("min", "max")}
    if stat_cols:
        stats = annos.select(
            [
                (pl.col(c).min() if how == "min" else pl.col(c).max()).alias(c)
                for c, how in stat_cols.items()
            ]
        ).collect()
        for col, how in stat_cols.items():
            value = stats[col][0]
            if value is None:
                logger.warning(f"{col}: no non-null values, leaving nulls as they are")
                del fill_vals[col]
            else:
                logger.info(f"{col}: fill_null <- {how} = {value}")
                fill_vals[col] = value
    logger.info(f"Filling {len(fill_vals)} columns")

    logger.info("Filling nulls and adding _is_na indicators")
    for col, fill_val in fill_vals.items():
        if "consequence_" not in col:
            annos = annos.with_columns(
                pl.col(col).is_null().cast(pl.Int8).alias(f"{col}_is_na")
            )
        annos = annos.with_columns(pl.col(col).fill_null(fill_val).alias(col))

    logger.info(f"Writing fill-null annotations to {output_path}")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    annos.sink_parquet(output_path, engine="streaming")
    logger.info("Done")
