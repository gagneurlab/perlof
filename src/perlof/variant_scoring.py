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
VCF_COLUMNS = {"#CHROM": "chrom", "POS": "pos", "REF": "ref", "ALT": "alt"}


def read_vcf(path) -> pl.DataFrame:
    """CHROM, POS, REF, ALT of a VCF's records (plain or gzipped), as chrom, pos, ref, alt (ALT as
    written)."""
    df = pl.read_csv(
        path, separator="\t", comment_prefix="##", quote_char=None, infer_schema=False,
        columns=list(VCF_COLUMNS), truncate_ragged_lines=True,
    )
    return df.rename(VCF_COLUMNS)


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
    return read_variants_frame(df, source=path)


def read_variants_frame(df: pl.DataFrame, source="the variants") -> pl.DataFrame:
    """read_variants of a DataFrame with chrom, pos, ref, alt[, gene_id]."""
    df = df.rename({c: c.lower() for c in df.columns})
    missing = [c for c in ["chrom", "pos", "ref", "alt"] if c not in df.columns]
    if missing:
        raise ValueError(f"{source}: no column(s) {missing} (needs chrom, pos, ref, alt[, gene_id])")
    cols = ["chrom", "pos", "ref", "alt"] + (["gene_id"] if "gene_id" in df.columns else [])
    return (
        df.lazy()
        .select(cols)
        .with_columns(pl.col("chrom", "ref", "alt").cast(pl.String), pl.col("pos").cast(pl.Int64))
        .with_row_index("input_index")
        .with_columns(pl.col("alt").str.split(","))
        .explode("alt")
        .rename({"chrom": "input_chrom", "pos": "input_pos", "ref": "input_ref", "alt": "input_alt"})
        .collect()
    )


# --------------------------------------------------------------------------
# normalising and classifying (polars expressions over all variants at once)
# --------------------------------------------------------------------------
def normalise_chrom(chrom: pl.Expr) -> pl.Expr:
    """chr-prefixed chromosome names: 1 / chr1 / CHR1 -> chr1, x -> chrX, M / MT -> chrM."""
    c = chrom.fill_null("").str.strip_chars().str.replace(r"(?i)^chr", "").str.to_uppercase()
    return pl.when(c.is_in(["M", "MT"])).then(pl.lit("chrM")).otherwise(pl.lit("chr") + c)


def _valid(ref: pl.Expr, alt: pl.Expr) -> pl.Expr:
    return ref.str.contains(r"^[ACGT]+$") & alt.str.contains(r"^[ACGT]+$")


def trim(lf: pl.LazyFrame) -> pl.LazyFrame:
    """Drop the bases ref and alt share at the end, then at the start, keeping one base of each (the
    VCF anchor base of an indel); pos moves with the start. One base per pass, while any row still
    has a base to drop (rarely more than one or two passes)."""
    ref, alt = pl.col("ref"), pl.col("alt")
    longer = (ref.str.len_chars() > 1) & (alt.str.len_chars() > 1) & _valid(ref, alt)
    suffix = longer & (ref.str.slice(-1) == alt.str.slice(-1))
    prefix = longer & (ref.str.slice(0, 1) == alt.str.slice(0, 1))
    df = lf.collect()
    while df.select(suffix.any()).item():
        df = df.with_columns(
            pl.when(suffix).then(ref.str.slice(0, ref.str.len_chars() - 1)).otherwise(ref).alias("ref"),
            pl.when(suffix).then(alt.str.slice(0, alt.str.len_chars() - 1)).otherwise(alt).alias("alt"),
        )
    while df.select(prefix.any()).item():
        df = df.with_columns(
            pl.when(prefix).then(ref.str.slice(1)).otherwise(ref).alias("ref"),
            pl.when(prefix).then(alt.str.slice(1)).otherwise(alt).alias("alt"),
            pl.when(prefix).then(pl.col("pos") + 1).otherwise(pl.col("pos")).alias("pos"),
        )
    return df.lazy()


def classify(ref: pl.Expr, alt: pl.Expr) -> pl.Expr:
    """snv, insertion, deletion, mnv, complex, or invalid, of trimmed, upper-case alleles."""
    n_ref, n_alt = ref.str.len_chars(), alt.str.len_chars()
    return (
        pl.when(~_valid(ref, alt) | (ref == alt)).then(pl.lit("invalid"))
        .when((n_ref == 1) & (n_alt == 1)).then(pl.lit("snv"))
        .when((n_ref == 1) & (alt.str.slice(0, 1) == ref)).then(pl.lit("insertion"))
        .when((n_alt == 1) & (ref.str.slice(0, 1) == alt)).then(pl.lit("deletion"))
        .when(n_ref == n_alt).then(pl.lit("mnv"))
        .otherwise(pl.lit("complex"))
        .cast(pl.Enum(VARIANT_TYPES))
    )


def can_shift_left(ref: pl.Expr, alt: pl.Expr) -> pl.Expr:
    """Whether an indel (VCF style: one anchor base, then the inserted or deleted bases X) can be
    written one base further left: exactly when the anchor base equals the last base of X. Needs
    no reference."""
    insertion = ref.str.len_chars() == 1
    anchor = pl.when(insertion).then(ref).otherwise(alt)
    last = pl.when(insertion).then(alt.str.slice(-1)).otherwise(ref.str.slice(-1))
    return anchor == last


def normalise(variants: pl.DataFrame, fasta=None) -> pl.DataFrame:
    """`variants` (read_variants) with the normalised chrom, pos, ref, alt, id, the variant_type,
    and `reason` set for the variants that are not scored (else null). With `fasta` (a path to an
    indexed GRCh38 FASTA), a REF that does not match the genome is an invalid_allele."""
    lf = variants.lazy().with_columns(
        chrom=normalise_chrom(pl.col("input_chrom")),
        pos=pl.col("input_pos"),
        ref=pl.col("input_ref").fill_null("").str.strip_chars().str.to_uppercase(),
        alt=pl.col("input_alt").fill_null("").str.strip_chars().str.to_uppercase(),
    )
    ref, alt = pl.col("ref"), pl.col("alt")
    lf = trim(lf).with_columns(variant_type=classify(ref, alt))
    vtype = pl.col("variant_type")
    is_indel = vtype.is_in(["insertion", "deletion"])
    lf = lf.with_columns(
        _ref_ok=_ref_check(lf, fasta, (vtype != "invalid") & pl.col("chrom").is_in(CONTIGS))
    )
    reason = (
        pl.when(vtype == "invalid").then(pl.lit("invalid_allele"))
        .when(~pl.col("chrom").is_in(CONTIGS)).then(pl.lit("unsupported_contig"))
        .when(~pl.col("_ref_ok")).then(pl.lit("invalid_allele"))
        .when(vtype.is_in(["mnv", "complex"])).then(pl.lit("mnv_or_complex"))
        .when((vtype == "deletion") & (ref.str.len_chars() - 1 > MAX_DELETED_BP)).then(pl.lit("indel_too_long"))
        .when((vtype == "insertion") & (alt.str.len_chars() - 1 > MAX_INSERTED_BP)).then(pl.lit("indel_too_long"))
        .when(is_indel & can_shift_left(ref, alt)).then(pl.lit("not_left_normalised"))
        .cast(pl.Enum(REASONS))
    )
    return (
        lf.with_columns(reason=reason)
        .with_columns(
            id=pl.when(vtype != "invalid").then(pl.concat_str(["chrom", pl.col("pos").cast(pl.String), "ref", "alt"],
                                                              separator=":"))
        )
        .drop("_ref_ok")
        .collect()
    )


def _ref_check(lf: pl.LazyFrame, fasta, checkable: pl.Expr) -> pl.Expr:
    """Whether REF matches the genome (True without a FASTA, and for the rows not `checkable`).
    The FASTA is read only for the checkable rows (one pyfaidx lookup each)."""
    if not fasta:
        return pl.lit(True)
    genome = _open_fasta(fasta)
    rows = lf.filter(checkable).select("chrom", "pos", "ref").unique().collect()
    bad = rows.filter(pl.Series([not _ref_matches(genome, *r) for r in rows.iter_rows()], dtype=pl.Boolean))
    key = pl.concat_str(["chrom", pl.col("pos").cast(pl.String), "ref"], separator=":")
    bad_keys = bad.select(key.alias("k"))["k"]
    return ~key.is_in(bad_keys.implode())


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
KEYS = ["chrom", "pos", "ref", "alt"]


def _rows(schema=None) -> pl.DataFrame:
    return pl.DataFrame(schema=schema or {"_row": pl.UInt32})


def score_variants(variants: pl.DataFrame, registry: dict, remote=False, fasta=None) -> pl.DataFrame:
    """One row per (input variant, gene), in input order, with OUTPUT_SCHEMA's columns."""
    norm = normalise(variants, fasta=fasta).with_row_index("_row")
    if "gene_id" not in norm.columns:
        norm = norm.with_columns(gene_id=pl.lit(None, dtype=pl.String))
    norm = norm.with_columns(pl.col("gene_id").cast(pl.String), pl.col("pos").cast(pl.Int32))
    todo = norm.filter(pl.col("reason").is_null()).select("_row", *KEYS, "variant_type",
                                                         pl.col("gene_id").alias("_wanted"))

    scored = [_rows({"_row": pl.UInt32, "gene_id": pl.String, "perlof_score": pl.Float32, "source": pl.String})]
    answers = [_rows({"_row": pl.UInt32, "_answer": pl.Enum(REASONS)})]  # misses a complete table answers
    for table in registry["tables"]:
        answered = pl.concat([f.select("_row") for f in scored + answers])
        mine = todo.join(answered, on="_row", how="anti").filter(
            pl.col("variant_type").cast(pl.String).is_in(table["classes"]))
        if mine.is_empty():
            continue
        hits = mine.join(lookup(mine, table_source(table, remote=remote)), on=KEYS, how="inner")
        found = hits.filter(pl.col("_wanted").is_null() | (pl.col("_wanted") == pl.col("gene_id")))
        logger.info("%s: %d of %d variants found", table["name"], found["_row"].n_unique(), mine.height)
        scored.append(found.select("_row", "gene_id", "perlof_score", source=pl.lit(table["name"])))
        if table.get("complete"):
            # inside a complete table's coverage a miss is an answer too (an indel without a FASTA
            # may only miss for a wrong REF: not judged not_coding)
            answers.append(
                mine.join(found, on="_row", how="anti")
                .join(hits.select("_row").unique().with_columns(_other_gene=pl.lit(True)), on="_row", how="left")
                .select(
                    "_row",
                    _answer=pl.when(pl.col("variant_type").cast(pl.String).is_in(["insertion", "deletion"])
                                    & pl.lit(fasta is None)).then(pl.lit("unverified_ref"))
                    .when(pl.col("_other_gene").fill_null(False)).then(pl.lit("not_coding_for_gene"))
                    .otherwise(pl.lit("not_coding"))
                    .cast(pl.Enum(REASONS)),
                )
            )
    hits = pl.concat(scored).lazy()
    answer = pl.concat(answers).lazy()

    # every input row without a scored row: its reason; a valid one no table answered needs the pipeline
    norm = norm.lazy()
    rows_scored = norm.drop("gene_id").join(hits, on="_row", how="inner").with_columns(
        status=pl.lit("scored"), reason=pl.lit(None, dtype=pl.Enum(REASONS)))
    rows_other = (
        norm.join(hits.select("_row").unique(), on="_row", how="anti")
        .join(answer, on="_row", how="left")
        .with_columns(reason=pl.coalesce("reason", "_answer", pl.lit("pending_annotation", dtype=pl.Enum(REASONS))))
        .with_columns(
            perlof_score=pl.lit(None, dtype=pl.Float32),
            source=pl.lit(None, dtype=pl.String),
            status=pl.when(pl.col("reason").cast(pl.String).is_in(["pending_annotation", "unverified_ref"]))
            .then(pl.lit("pending")).otherwise(pl.lit("not_scored")),
        )
    )
    columns = rows_scored.collect_schema().names()
    out = pl.concat([rows_scored, rows_other.select(columns)], how="vertical_relaxed").collect()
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
