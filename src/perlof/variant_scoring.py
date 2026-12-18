"""PERLoF scores for your own variants: one command for SNVs and indels alike.

    perlof-variant-scoring --variants my.vcf.gz --output scores.tsv
    perlof-variant-scoring --variants my.tsv --output scores.parquet --fasta GRCh38.fa

The input is a VCF (plain or gzipped) or a table (tsv, csv or parquet) with the columns chrom,
pos, ref, alt and optionally gene_id, on GRCh38. Every input variant gets at least one output row
(one per gene it is scored for), in input order, with a `status`:

    scored       the PERLoF score of the (variant, gene) pair
    not_scored   outside what PERLoF scores; `reason` says why
    pending      could be scored, but needs the annotation pipeline (indels); `reason` says what

Precomputed scores are looked up first (the tables of `release.yaml`, downloaded once into the
Hugging Face cache at pinned revisions, or with --remote queried over the network). SNVs are always
answered by the lookup: the coding-SNV table holds every coding SNV of every protein-coding gene, so
an absent SNV is not coding. Indels are not precomputed: they need the annotation pipeline
(utils/annotation) and are `pending` here.

Variants are normalised without a reference: `chr` prefix, upper case, multi-allelic records
split, extra shared bases trimmed (keeping the VCF anchor base). Indels must be left-aligned
(`bcftools norm -f GRCh38.fa -m -any`): an indel that is not is reported, never shifted. With
--fasta the REF alleles are also checked against GRCh38.

The routing columns (model, is_training_row, in_training_gene, id_in_training_data) are those of
perlof-predict, computed from the model's routing table: which model scored the row, and whether
the variant or its gene was in the training data.
"""

import argparse
import datetime
import gzip
import logging
import re
import sys
from importlib import metadata, resources
from pathlib import Path

import polars as pl
import yaml

from perlof.release import route

logger = logging.getLogger(__name__)

CONTIGS = [f"chr{c}" for c in [*range(1, 23), "X", "Y"]]
# longest indels scored: the 99th percentile of the training indels (deleted / inserted bases)
MAX_DELETED_BP = 39
MAX_INSERTED_BP = 41
ALLELE = re.compile(r"[ACGT]+")

VARIANT_TYPES = ["snv", "insertion", "deletion", "mnv", "complex", "invalid"]
STATUSES = ["scored", "not_scored", "pending"]
REASONS = [
    "invalid_allele", "unsupported_contig", "mnv_or_complex", "indel_too_long", "not_left_normalised",
    "not_coding", "not_coding_for_gene", "no_gene", "not_target_gene", "pending_annotation",
    "unverified_ref",
]
ROUTING_COLUMNS = ["model", "is_training_row", "in_training_gene", "id_in_training_data"]
OUTPUT_SCHEMA = {
    "input_index": pl.UInt32,
    "input_chrom": pl.String, "input_pos": pl.Int64, "input_ref": pl.String, "input_alt": pl.String,
    "chrom": pl.String, "pos": pl.Int32, "ref": pl.String, "alt": pl.String, "id": pl.String,
    "variant_type": pl.Enum(VARIANT_TYPES),
    "gene_id": pl.String,
    "perlof_score": pl.Float32,
    "status": pl.Enum(STATUSES),
    "reason": pl.Enum(REASONS),
    "source": pl.String,
    "model": pl.String, "is_training_row": pl.Boolean, "in_training_gene": pl.Boolean,
    "id_in_training_data": pl.Boolean,
}
HINTS = {
    "not_left_normalised": "left-align indels first: bcftools norm -f GRCh38.fa -m -any",
    "pending_annotation": "indels need the annotation pipeline (utils/annotation/README.md)",
    "unverified_ref": "pass --fasta GRCh38.fa to check REF",
}


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------
def _open_text(path):
    return gzip.open(path, "rt") if str(path).endswith((".gz", ".bgz")) else open(path)


def read_vcf(path) -> pl.DataFrame:
    """CHROM, POS, REF, ALT of a VCF's records, as chrom, pos, ref, alt (ALT as written)."""
    rows = []
    with _open_text(path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 5:
                raise ValueError(f"{path}: a record with fewer than 5 columns: {line[:80]!r}")
            rows.append((fields[0], int(fields[1]), fields[3], fields[4]))
    return pl.DataFrame(rows, schema={"chrom": pl.String, "pos": pl.Int64, "ref": pl.String, "alt": pl.String},
                        orient="row")


def read_variants(path) -> pl.DataFrame:
    """The input variants: chrom, pos, ref, alt (and gene_id if given), with input_index = the
    record's position in the input. A multi-allelic record (ALT a,b) becomes one row per ALT, with
    the same input_index."""
    path = Path(path)
    name = path.name.lower()
    if name.endswith((".vcf", ".vcf.gz", ".vcf.bgz")):
        df = read_vcf(path)
    elif name.endswith(".bcf"):
        raise ValueError(f"{path}: BCF is not read; convert it: bcftools view -Oz -o variants.vcf.gz {path}")
    elif name.endswith(".parquet"):
        df = pl.read_parquet(path)
    elif name.endswith((".tsv", ".tsv.gz", ".txt", ".txt.gz")):
        df = pl.read_csv(path, separator="\t", infer_schema=False)
    elif name.endswith((".csv", ".csv.gz")):
        df = pl.read_csv(path, infer_schema=False)
    else:
        raise ValueError(f"{path}: not a VCF, tsv, csv or parquet file")
    df = df.rename({c: c.lower() for c in df.columns})
    missing = [c for c in ["chrom", "pos", "ref", "alt"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: no column(s) {missing} (needs chrom, pos, ref, alt[, gene_id])")
    cols = ["chrom", "pos", "ref", "alt"] + (["gene_id"] if "gene_id" in df.columns else [])
    return (
        df.select(cols)
        .with_columns(pl.col("chrom", "ref", "alt").cast(pl.String), pl.col("pos").cast(pl.Int64))
        .with_row_index("input_index")
        .with_columns(pl.col("alt").str.split(","))
        .explode("alt")
        .rename({"chrom": "input_chrom", "pos": "input_pos", "ref": "input_ref", "alt": "input_alt"})
    )


# --------------------------------------------------------------------------
# normalising and classifying
# --------------------------------------------------------------------------
def normalise_chrom(chrom: str) -> str:
    c = chrom.strip()
    c = c[3:] if c.lower().startswith("chr") else c
    c = c.upper()
    return "chrM" if c in ("M", "MT") else f"chr{c}"


def trim(pos: int, ref: str, alt: str):
    """Drop the bases ref and alt share at the end, then at the start, keeping one base of each
    (the VCF anchor base of an indel)."""
    while len(ref) > 1 and len(alt) > 1 and ref[-1] == alt[-1]:
        ref, alt = ref[:-1], alt[:-1]
    while len(ref) > 1 and len(alt) > 1 and ref[0] == alt[0]:
        ref, alt, pos = ref[1:], alt[1:], pos + 1
    return pos, ref, alt


def classify(ref: str, alt: str) -> str:
    """snv, insertion, deletion, mnv, complex, or invalid, of trimmed, upper-case alleles."""
    if not (ALLELE.fullmatch(ref) and ALLELE.fullmatch(alt)) or ref == alt:
        return "invalid"
    if len(ref) == len(alt) == 1:
        return "snv"
    if len(ref) == 1 and alt[0] == ref:
        return "insertion"
    if len(alt) == 1 and ref[0] == alt:
        return "deletion"
    return "mnv" if len(ref) == len(alt) else "complex"


def can_shift_left(ref: str, alt: str) -> bool:
    """Whether an indel (VCF style: one anchor base, then the inserted or deleted bases X) can be
    written one base further left: exactly when the anchor base equals the last base of X. Needs
    no reference."""
    anchor, x = (ref, alt[1:]) if len(ref) == 1 else (alt, ref[1:])
    return anchor == x[-1]


def normalise(variants: pl.DataFrame, fasta=None) -> pl.DataFrame:
    """`variants` (read_variants) with the normalised chrom, pos, ref, alt, id, the variant_type,
    and `reason` set for the variants that are not scored (else null). With `fasta` (a path to an
    indexed GRCh38 FASTA), a REF that does not match the genome is an invalid_allele."""
    genome = _open_fasta(fasta) if fasta else None
    out = []
    for chrom_in, pos_in, ref_in, alt_in in variants.select(
        "input_chrom", "input_pos", "input_ref", "input_alt"
    ).iter_rows():
        chrom = normalise_chrom(chrom_in or "")
        ref, alt = (ref_in or "").strip().upper(), (alt_in or "").strip().upper()
        pos = pos_in
        if ALLELE.fullmatch(ref) and ALLELE.fullmatch(alt):
            pos, ref, alt = trim(pos, ref, alt)
        vtype = classify(ref, alt)
        reason = None
        if vtype == "invalid":
            reason = "invalid_allele"
        elif chrom not in CONTIGS:
            reason = "unsupported_contig"
        elif genome is not None and not _ref_matches(genome, chrom, pos, ref):
            reason = "invalid_allele"
        elif vtype in ("mnv", "complex"):
            reason = "mnv_or_complex"
        elif vtype == "deletion" and len(ref) - 1 > MAX_DELETED_BP:
            reason = "indel_too_long"
        elif vtype == "insertion" and len(alt) - 1 > MAX_INSERTED_BP:
            reason = "indel_too_long"
        elif vtype in ("insertion", "deletion") and can_shift_left(ref, alt):
            reason = "not_left_normalised"
        out.append((chrom, pos, ref, alt, vtype, reason))
    norm = pl.DataFrame(
        out,
        schema={"chrom": pl.String, "pos": pl.Int64, "ref": pl.String, "alt": pl.String,
                "variant_type": pl.Enum(VARIANT_TYPES), "reason": pl.Enum(REASONS)},
        orient="row",
    )
    return pl.concat([variants, norm], how="horizontal").with_columns(
        id=pl.when(pl.col("variant_type") != "invalid")
        .then(pl.concat_str(["chrom", pl.col("pos").cast(pl.String), "ref", "alt"], separator=":"))
    )


def _open_fasta(path):
    try:
        from pyfaidx import Fasta
    except ImportError as e:
        raise ImportError("--fasta needs pyfaidx: pip install pyfaidx (or the perlof[annotation] extra)") from e
    return Fasta(str(path), as_raw=True, sequence_always_upper=True)


def _ref_matches(genome, chrom, pos, ref) -> bool:
    name = chrom if chrom in genome else chrom.removeprefix("chr").replace("M", "MT")
    if name not in genome:
        raise ValueError(f"the FASTA has no contig {chrom} (nor {name})")
    return genome[name][pos - 1: pos - 1 + len(ref)] == ref


# --------------------------------------------------------------------------
# the release: precomputed tables and the model's routing table
# --------------------------------------------------------------------------
def load_registry(path=None) -> dict:
    """The release registry: `path`, else the one shipped with perlof (release.yaml)."""
    if path is None:
        return yaml.safe_load(resources.files("perlof").joinpath("release.yaml").read_text())
    with open(path) as f:
        return yaml.safe_load(f)


def _local(spec: dict, file: str, repo_type: str) -> str:
    """The local path of `file` of a registry entry: `path` (a local directory) or `repo` at
    `revision`, downloaded once into the Hugging Face cache."""
    if spec.get("path"):
        return str(Path(spec["path"]) / file)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(spec["repo"], file, revision=spec.get("revision"), repo_type=repo_type)


def table_source(table: dict, remote=False) -> str:
    """What polars scans for a precomputed table: a local path, or with `remote` its hf:// URL."""
    if remote and not table.get("path"):
        rev = f"@{table['revision']}" if table.get("revision") else ""
        return f"hf://datasets/{table['repo']}{rev}/{table['file']}"
    return _local(table, table["file"], "dataset")


def routing_rows(model: dict) -> pl.DataFrame:
    """id, region, fold of the model's training variants (its routing.parquet; the models
    themselves are not needed for routing)."""
    return pl.read_parquet(_local(model, "routing.parquet", "model"))


def lookup(variants: pl.DataFrame, source: str) -> pl.DataFrame:
    """The rows of the precomputed table at `source` for `variants` (chrom, pos, ref, alt):
    chrom, pos, ref, alt, gene_id, perlof_score. Filtering on chrom and pos first lets polars skip
    the parts of the file that cannot hold them."""
    keys = variants.select(pl.col("chrom"), pl.col("pos").cast(pl.Int32), "ref", "alt").unique()
    if keys.is_empty():
        return pl.DataFrame(schema={"chrom": pl.String, "pos": pl.Int32, "ref": pl.String, "alt": pl.String,
                                    "gene_id": pl.String, "perlof_score": pl.Float32})
    hits = (
        pl.scan_parquet(source)
        .filter(
            pl.col("chrom").cast(pl.String).is_in(keys["chrom"].unique().implode()),
            pl.col("pos").is_in(keys["pos"].unique().implode()),
        )
        .with_columns(pl.col("chrom", "gene_id").cast(pl.String))
        .select("chrom", pl.col("pos").cast(pl.Int32), "ref", "alt", "gene_id",
                pl.col("perlof_score").cast(pl.Float32))
        .collect()
    )
    return hits.join(keys, on=["chrom", "pos", "ref", "alt"], how="semi")


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def score_variants(variants: pl.DataFrame, registry: dict, remote=False, fasta=None) -> pl.DataFrame:
    """One row per (input variant, gene), in input order, with OUTPUT_SCHEMA's columns."""
    norm = normalise(variants, fasta=fasta).with_row_index("_row")
    has_gene = "gene_id" in norm.columns
    if not has_gene:
        norm = norm.with_columns(gene_id=pl.lit(None, dtype=pl.String))
    norm = norm.with_columns(pl.col("gene_id").cast(pl.String))
    todo = norm.filter(pl.col("reason").is_null())

    scored, answered = [], set()
    for table in registry["tables"]:
        mine = todo.filter(pl.col("variant_type").cast(pl.String).is_in(table["classes"]))
        if mine.is_empty():
            continue
        hits = lookup(mine, table_source(table, remote=remote))
        logger.info("%s: %d of %d variants found", table["name"], hits.select("chrom", "pos", "ref", "alt").n_unique(),
                    mine.height)
        found = (
            mine.select("_row", "chrom", pl.col("pos").cast(pl.Int32), "ref", "alt",
                        pl.col("gene_id").alias("_wanted"))
            .join(hits, on=["chrom", "pos", "ref", "alt"], how="inner")
        )
        any_gene = set(found["_row"].to_list())
        found = found.filter(pl.col("_wanted").is_null() | (pl.col("_wanted") == pl.col("gene_id")))
        scored.append(found.select("_row", "gene_id", "perlof_score", source=pl.lit(table["name"])))
        rows_found = set(found["_row"].to_list())
        if table.get("complete"):
            # inside a complete table's coverage a miss is an answer too
            # (an indel without a FASTA may only miss for a wrong REF: not judged not_coding)
            miss = mine.filter(~pl.col("_row").is_in(list(rows_found))).select(
                "_row",
                reason=pl.when(pl.col("variant_type").cast(pl.String).is_in(["insertion", "deletion"])
                               & pl.lit(fasta is None))
                .then(pl.lit("unverified_ref"))
                .when(pl.col("_row").is_in(list(any_gene))).then(pl.lit("not_coding_for_gene"))
                .otherwise(pl.lit("not_coding"))
                .cast(pl.Enum(REASONS)),
            )
            norm = norm.update(miss, on="_row", how="left")
            answered |= set(miss["_row"].to_list())
        answered |= rows_found

    # anything else that is valid needs the annotation pipeline
    norm = norm.with_columns(
        reason=pl.when(pl.col("reason").is_null() & ~pl.col("_row").is_in(list(answered)))
        .then(pl.lit("pending_annotation", dtype=pl.Enum(REASONS)))
        .otherwise(pl.col("reason"))
    )

    hits = (
        pl.concat(scored) if scored
        else pl.DataFrame(schema={"_row": pl.UInt32, "gene_id": pl.String, "perlof_score": pl.Float32,
                                  "source": pl.String})
    )
    base = norm.drop("gene_id")
    rows_scored = base.join(hits, on="_row", how="inner").with_columns(
        status=pl.lit("scored"), reason=pl.lit(None, dtype=pl.Enum(REASONS))
    )
    rows_other = norm.filter(~pl.col("_row").is_in(hits["_row"].implode())).with_columns(
        perlof_score=pl.lit(None, dtype=pl.Float32),
        source=pl.lit(None, dtype=pl.String),
        status=pl.when(pl.col("reason").cast(pl.String).is_in(["pending_annotation", "unverified_ref"]))
        .then(pl.lit("pending")).otherwise(pl.lit("not_scored")),
    )
    out = pl.concat([rows_scored, rows_other.select(rows_scored.columns)], how="vertical_relaxed")
    out = add_routing(out, registry)
    return (
        out.sort("_row", "gene_id", nulls_last=True)
        .with_columns(pl.col(c).cast(t) for c, t in OUTPUT_SCHEMA.items())
        .select(list(OUTPUT_SCHEMA))
    )


def add_routing(out: pl.DataFrame, registry: dict) -> pl.DataFrame:
    """The routing columns of the scored rows (null for the others), as perlof-predict gives them."""
    scored = out.filter(pl.col("status") == "scored")
    if scored.is_empty():
        return out.with_columns(
            pl.lit(None, dtype=OUTPUT_SCHEMA[c]).alias(c) for c in ROUTING_COLUMNS
        )
    rows = routing_rows(registry["model"])
    keys = scored.select(pl.col("id").cast(rows.schema["id"]), pl.col("gene_id").cast(pl.String).alias("region"))
    routed = route(keys.unique(), rows).with_columns(pl.col("id").cast(pl.String))
    return out.join(
        routed.rename({"region": "gene_id"}).select("id", "gene_id", *ROUTING_COLUMNS),
        on=["id", "gene_id"], how="left",
    ).with_columns(
        pl.when(pl.col("status") == "scored").then(pl.col(c)).alias(c) for c in ROUTING_COLUMNS
    )


def provenance(registry: dict) -> dict:
    """What the output was made from (parquet file metadata)."""
    try:
        version = metadata.version("perlof")
    except metadata.PackageNotFoundError:
        version = "unknown"
    return {
        "perlof_release": str(registry.get("release")),
        "perlof_version": version,
        "model": f"{registry['model'].get('repo') or registry['model'].get('path')}@{registry['model'].get('revision')}",
        "tables": ", ".join(
            f"{t['name']}={t.get('repo') or t.get('path')}@{t.get('revision')}/{t['file']}" for t in registry["tables"]
        ),
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }


def write_output(scores: pl.DataFrame, output, registry: dict):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    name = output.name.lower()
    if name.endswith((".tsv", ".csv", ".tsv.gz", ".csv.gz")):
        sep = "\t" if ".tsv" in name else ","
        if name.endswith(".gz"):
            with gzip.open(output, "wb") as f:
                scores.write_csv(f, separator=sep)
        else:
            scores.write_csv(output, separator=sep)
    else:
        scores.write_parquet(output, metadata=provenance(registry))


def summarise(scores: pl.DataFrame):
    per_variant = scores.group_by("input_index", "input_alt").agg(
        pl.col("status").first(), pl.col("reason").first()
    )
    counts = per_variant.group_by("status", "reason").len().sort("status", "reason")
    for status, reason, n in counts.iter_rows():
        hint = f" ({HINTS[reason]})" if reason in HINTS else ""
        logger.info("%6d variants %s%s%s", n, status, f" / {reason}" if reason else "", hint)


# --------------------------------------------------------------------------
# command line
# --------------------------------------------------------------------------
def build_parser():
    p = argparse.ArgumentParser(
        prog="perlof-variant-scoring",
        description="PERLoF scores of your variants (GRCh38): SNVs from the precomputed scores, "
                    "indels with the annotation pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--variants", required=True,
                   help="VCF (.vcf, .vcf.gz) or a tsv / csv / parquet with chrom, pos, ref, alt[, gene_id]")
    p.add_argument("--output", required=True, help="output .tsv, .csv (optionally .gz) or .parquet")
    p.add_argument("--fasta", default=None, help="indexed GRCh38 FASTA: check every REF against it")
    p.add_argument("--remote", action="store_true",
                   help="query the precomputed scores over the network instead of downloading them "
                        "(925 MB, once); fast for a few variants")
    p.add_argument("--registry", default=None,
                   help="a release registry (yaml) instead of the one shipped with perlof")
    return p


def main(argv=None):
    logging.basicConfig(format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s", stream=sys.stderr,
                        level=logging.INFO)
    for name in ("httpx", "httpx2"):  # one line per HTTP request of huggingface_hub
        logging.getLogger(name).setLevel(logging.WARNING)
    args = build_parser().parse_args(argv)
    registry = load_registry(args.registry)
    variants = read_variants(args.variants)
    logger.info("Read %d variants (%d records) from %s", variants.height, variants["input_index"].n_unique(),
                args.variants)
    scores = score_variants(variants, registry, remote=args.remote, fasta=args.fasta)
    write_output(scores, args.output, registry)
    summarise(scores)
    logger.info("Wrote %s: %d rows", args.output, scores.height)


if __name__ == "__main__":
    main()
