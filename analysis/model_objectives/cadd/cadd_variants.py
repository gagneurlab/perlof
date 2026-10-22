"""CADD v1.7 training variants -> input of the annotation pipeline (utils/annotation).

Reads the four CADD v1.7 GRCh38 training tables (one line per variant, CADD's chosen
annotation line; https://kircherlab.bihealth.org/download/CADD-development/v1.7/training_data/GRCh38/)
and writes into --out-dir:

    variant_metadata.parquet  chrom (chr1..), pos, ref, alt, id = chrom:pos:ref:alt; unique,
                              sorted by chromosome and position: the pipeline's input, the
                              same format as annotation/exonic_snvs_gencode47
    cadd_labels.parquet       id, label (1 simulated, 0 human-derived), kind (SNV / InDel),
                              and CADD's line: cadd_type, cadd_length, cadd_anno_type,
                              cadd_consequence, cadd_cons_score, cadd_gene_id,
                              cadd_feature_id; one row per (file, variant)

Only the needed columns are streamed out of the gzipped tables (zcat | cut), so memory
stays at the size of these columns.

    python analysis/model_objectives/cadd/cadd_variants.py \
        --cadd-dir ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd \
        --out-dir ${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/model_objective/cadd/annotation
"""

import argparse
import io
import logging
import subprocess
from pathlib import Path

import polars as pl

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

# file -> (label, kind)
FILES = {
    "humanDerived_SNVs_GRCh38.tsv.gz": (0, "SNV"),
    "simulated_SNVs_GRCh38.tsv.gz": (1, "SNV"),
    "humanDerived_InDels_GRCh38.tsv.gz": (0, "InDel"),
    "simulated_InDels_GRCh38.tsv.gz": (1, "InDel"),
}
# 1-based columns of the CADD tables and their names here
COLUMNS = {
    1: "chrom", 2: "pos", 3: "ref", 4: "alt", 5: "cadd_type", 6: "cadd_length",
    7: "cadd_anno_type", 8: "cadd_consequence", 9: "cadd_cons_score",
    19: "cadd_gene_id", 20: "cadd_feature_id",
}
CHROMS = [f"chr{c}" for c in [*range(1, 23), "X", "Y"]]


def read_table(path: Path) -> pl.DataFrame:
    """The COLUMNS of one CADD table."""
    header = subprocess.run(
        f"zcat {path} | head -1", shell=True, capture_output=True, text=True
    ).stdout.rstrip("\n").split("\t")
    expected = {"#Chrom": 1, "Pos": 2, "Ref": 3, "Alt": 4, "GeneID": 19, "FeatureID": 20}
    for name, i in expected.items():
        if header[i - 1] != name:
            raise ValueError(f"{path}: column {i} is {header[i - 1]!r}, expected {name!r}")
    fields = ",".join(str(i) for i in COLUMNS)
    out = subprocess.run(
        f"zcat {path} | cut -f{fields}", shell=True, check=True, capture_output=True
    ).stdout
    return pl.read_csv(
        io.BytesIO(out),
        separator="\t",
        has_header=False,
        skip_rows=1,
        new_columns=list(COLUMNS.values()),
        schema_overrides={
            "chrom": pl.Utf8, "pos": pl.Int64, "ref": pl.Utf8, "alt": pl.Utf8,
            "cadd_length": pl.Int64, "cadd_cons_score": pl.Int64,
            "cadd_gene_id": pl.Utf8, "cadd_feature_id": pl.Utf8,
        },
        null_values=["NA"],
        quote_char=None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cadd-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    tables = []
    for name, (label, kind) in FILES.items():
        df = read_table(args.cadd_dir / name)
        logger.info(f"{name}: {df.height:,} lines, {df.select('chrom', 'pos', 'ref', 'alt').n_unique():,} variants")
        tables.append(df.with_columns(label=pl.lit(label, pl.Int8), kind=pl.lit(kind)))
    labels = pl.concat(tables).with_columns(chrom="chr" + pl.col("chrom"))
    labels = labels.with_columns(id=pl.format("{}:{}:{}:{}", "chrom", "pos", "ref", "alt"))

    bad_chrom = labels.filter(~pl.col("chrom").is_in(CHROMS))
    if bad_chrom.height:
        raise ValueError(f"unexpected chromosomes: {bad_chrom['chrom'].unique().to_list()}")
    bad_allele = labels.filter(
        ~pl.col("ref").str.contains(r"^[ACGT]+$") | ~pl.col("alt").str.contains(r"^[ACGT]+$")
    )
    if bad_allele.height:
        raise ValueError(f"{bad_allele.height} variants with alleles other than ACGT, e.g. {bad_allele.head(3)}")

    # a variant in both classes (or twice in a file) keeps both label rows, as CADD trains
    # on both; the pipeline gets it once
    per_id = labels.group_by("id").agg(n=pl.len(), n_labels=pl.col("label").n_unique())
    logger.info(
        f"{labels.height:,} label rows, {per_id.height:,} unique variants; "
        f"{per_id.filter(pl.col('n') > 1).height:,} ids on more than one row, "
        f"{per_id.filter(pl.col('n_labels') > 1).height:,} with both labels"
    )

    labels.select(
        "id", "label", "kind", "cadd_type", "cadd_length", "cadd_anno_type", "cadd_consequence",
        "cadd_cons_score", "cadd_gene_id", "cadd_feature_id",
    ).write_parquet(args.out_dir / "cadd_labels.parquet")

    order = {c: i for i, c in enumerate(CHROMS)}
    vm = (
        labels.select("chrom", "pos", "ref", "alt", "id")
        .unique("id")
        .with_columns(_k=pl.col("chrom").replace_strict(order, return_dtype=pl.Int32))
        .sort("_k", "pos", "ref", "alt")
        .drop("_k")
    )
    vm.write_parquet(args.out_dir / "variant_metadata.parquet")

    summary = (
        labels.group_by("kind", "label").agg(n=pl.len()).sort("kind", "label")
    )
    logger.info(f"label rows per kind and label:\n{summary}")
    logger.info(
        f"wrote {vm.height:,} variants to {args.out_dir}"
    )


if __name__ == "__main__":
    main()
