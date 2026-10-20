"""The BRCA1 / BRCA2 variants of Zanti et al. (Nat. Commun. 2025) with their breast cancer
case-control evidence, as a table and as input for the annotation pipeline:

    <data_dir>/zanti_brca_case_control.parquet  one row per variant: id, gene, carrier
                                                count, likelihood ratios and odds ratios
                                                per study and combined
    <annotation_dir>/variant_metadata.parquet   id, chrom, pos, ref, alt
    <annotation_dir>/annotation_config.yaml     utils/annotation/annotation_config.yaml
                                                with annotation_dir set and without
                                                gene_filters (only if not there yet)

Then, from <annotation_dir>:

    snakemake --snakefile ~/deeprvat2_sumstats/utils/annotation/Snakefile \\
        --workflow-profile ~/snakemake_profile/profiles/prod/ \\
        --configfile annotation_config.yaml

    python zanti_variants.py [--config ../../../configs/zanti_brca.yaml]
"""

import argparse
import logging
import sys
from pathlib import Path

import polars as pl
import yaml

from deeprvat2_sumstats.vep_benchmarks import COORDS, variant_id

REPO = Path(__file__).parents[3]
sys.path.insert(0, str(REPO / "analysis" / "benchmarks" / "gpn_msa"))
from prepare_variants import write_run_config  # noqa: E402

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

STUDIES = ["bridges", "carriers", "ukb", "combined"]
# Sheet column (1-based, A = 1) -> name. The sheet has three header rows with merged and
# repeated labels ("LR", "OR (95% CI)", "p-value" once per study), so columns are taken
# by position; `HEADER_CHECK` guards against a shifted layout.
COLUMNS = {
    1: "id_hg19",
    2: "id_hg38",
    8: "distance",
    9: "consequence_paper",
    10: "gene",
    11: "exon",
    12: "intron",
    13: "hgvsc",
    14: "hgvsp",
    15: "rsid",
    16: "clinvar_review_status",
    17: "clinvar_class",
    18: "gnomad_af",
    25: "gnomad_faf",
    28: "lr_bridges",
    29: "or_ci_bridges",
    30: "pval_bridges",
    31: "lr_carriers",
    32: "or_ci_carriers",
    33: "pval_carriers",
    34: "lr_ukb",
    35: "or_ci_ukb",
    36: "pval_ukb",
    37: "n_carriers_reported",
    38: "lr_combined",
    39: "cclr_evidence",
    41: "or_ci_combined",
    42: "pval_combined",
    43: "ps4_criterion",
}
HEADER_CHECK = {1: "hg19", 2: "hg38", 10: "GENE", 28: "LR", 37: "N", 38: "LR", 41: "OR (95% CI)"}
CENSORED = "<5"  # UK Biobank small-number rule: carrier counts below 5 are not reported
Z_95 = 1.959964


def read_case_control(xlsx, sheet, chrom_prefix="chr"):
    """One row per variant of the sheet. `lr_*` is the case-control likelihood ratio
    towards pathogenicity and `or_*`, `or_lo_*`, `or_hi_*` the logistic regression odds
    ratio with its 95% CI (only for variants seen in cases and in controls), per study
    and combined; `log_or_*`, `log_or_se_*` are derived from them. `n_carriers` is null
    where the sheet says "<5" (`n_carriers_censored`)."""
    raw = pl.read_excel(xlsx, sheet_name=sheet, has_header=False, engine="calamine", infer_schema_length=0)
    # the row with the column labels (its position depends on how the reader treats empty rows)
    header = raw.row(by_predicate=pl.nth(0).str.strip_chars() == "hg19")
    for position, label in HEADER_CHECK.items():
        found = (header[position - 1] or "").strip()
        # footnote letters are appended to some labels ("Ng", "HGVScb")
        assert found.startswith(label), f"column {position}: expected {label!r}, found {found!r}"

    rows = raw.select(pl.nth(position - 1).str.strip_chars().alias(name) for position, name in COLUMNS.items())
    has_alleles = pl.col("id_hg38").str.contains(r"^\w+_\d+_[ACGT]+_[ACGT]+$")
    # the sheet has one copy number variant ("<CNV>" alleles), which cannot be annotated
    not_sequence = rows.filter(pl.col("gene").is_not_null() & pl.col("id_hg19").ne("hg19") & ~has_alleles)
    if not_sequence.height:
        logger.info("Dropping %d variants without sequence alleles: %s", not_sequence.height, not_sequence["id_hg38"].to_list())
    variants = (
        # also drops the title, header and footnote rows
        rows.filter(has_alleles)
        .with_columns(
            pl.col("id_hg38").str.split("_").list.to_struct(fields=COORDS).alias("coords")
        )
        .unnest("coords")
        .with_columns(pl.col("pos").cast(pl.Int64))
        .with_columns(variant_id(chrom_prefix))
        .with_columns((pl.lit(chrom_prefix) + pl.col("chrom")).alias("chrom"))
    )

    odds_ratio = r"^\s*(\S+)\s*\(\s*(\S+?)-(\S+?)\s*\)\s*$"  # "0.61 (0.04-9.76)"
    variants = variants.with_columns(
        n_carriers_censored=pl.col("n_carriers_reported") == CENSORED,
        n_carriers=pl.col("n_carriers_reported").cast(pl.Float64, strict=False).cast(pl.Int64),
        *[pl.col(c).cast(pl.Float64, strict=False) for c in ["distance", "gnomad_af", "gnomad_faf"]],
        # "N/A" (no likelihood ratio) becomes null
        *[pl.col(f"{kind}_{study}").cast(pl.Float64, strict=False) for kind in ["lr", "pval"] for study in STUDIES],
        *[
            pl.col(f"or_ci_{study}").str.extract(odds_ratio, group).cast(pl.Float64, strict=False).alias(f"{name}_{study}")
            for study in STUDIES
            for group, name in [(1, "or"), (2, "or_lo"), (3, "or_hi")]
        ],
    ).with_columns(
        *[pl.col(f"or_{study}").log().alias(f"log_or_{study}") for study in STUDIES],
        *[
            ((pl.col(f"or_hi_{study}").log() - pl.col(f"or_lo_{study}").log()) / (2 * Z_95)).alias(f"log_or_se_{study}")
            for study in STUDIES
        ],
    )

    for study in STUDIES:
        unparsed = variants.filter(pl.col(f"or_ci_{study}").is_not_null() & ~pl.col(f"log_or_se_{study}").is_finite())
        if unparsed.height:
            logger.warning(
                "%s: %d odds ratios without a usable CI, e.g. %s",
                study, unparsed.height, unparsed[f"or_ci_{study}"].head(3).to_list(),
            )
    assert variants["id"].is_unique().all(), "duplicated variants in the sheet"
    front = ["id", *COORDS, "gene"]
    return variants.select(*front, pl.exclude(front)).sort("chrom", "pos", "ref", "alt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "zanti_brca.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())

    variants = read_case_control(
        REPO / config["supplement_xlsx"], config["supplement_sheet"], config["chrom_prefix"]
    )
    logger.info(
        "%d variants: %s", variants.height, dict(variants.group_by("gene").len().sort("gene").iter_rows())
    )
    logger.info(
        "carrier count below 5 (not reported): %d; with a combined likelihood ratio: %d, odds ratio: %d",
        variants["n_carriers_censored"].sum(),
        variants["lr_combined"].is_not_null().sum(),
        variants["log_or_combined"].is_not_null().sum(),
    )

    data_dir = Path(config["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    out = data_dir / "zanti_brca_case_control.parquet"
    variants.write_parquet(out)
    logger.info("Wrote %s", out)

    annotation_dir = Path(config["annotation_dir"])
    annotation_dir.mkdir(parents=True, exist_ok=True)
    out = annotation_dir / "variant_metadata.parquet"
    variants.select("id", *COORDS).write_parquet(out)
    logger.info("Wrote %s: %d variants", out, variants.height)
    write_run_config(annotation_dir)


if __name__ == "__main__":
    main()
