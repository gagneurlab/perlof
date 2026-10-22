"""The union of the coding benchmark variant sets (`BENCHMARKS` in vep_benchmarks.py, without
`NON_CODING_BENCHMARKS`) as input for the annotation pipeline:

    <annotation_dir>/variant_metadata.parquet   id, chrom, pos, ref, alt
    <annotation_dir>/annotation_config.yaml     utils/annotation/annotation_config.yaml
                                                with annotation_dir set and without
                                                gene_filters (only if not there yet)

Then, from <annotation_dir>:

    snakemake --snakefile ~/deeprvat2_sumstats/utils/annotation/Snakefile \\
        --workflow-profile ~/snakemake_profile/profiles/prod/ \\
        --configfile annotation_config.yaml

    python prepare_variants.py [--config ../../../configs/gpn_msa_benchmarks.yaml]
"""

import argparse
import logging
from pathlib import Path

import polars as pl
import yaml

from perlof.vep_benchmarks import BENCHMARKS, NON_CODING_BENCHMARKS, load_benchmark

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO
)
logger = logging.getLogger(__name__)

REPO = Path(__file__).parents[3]


def write_run_config(annotation_dir):
    """The annotation pipeline's run config with `annotation_dir` pointing here and
    without its `gene_filters`, so that every variant gets annotated and scored. An
    existing run config is left as it is."""
    out = Path(annotation_dir) / "annotation_config.yaml"
    if out.exists():
        logger.info("Keeping the existing %s", out)
        return
    run_config = yaml.safe_load(
        (REPO / "utils" / "annotation" / "annotation_config.yaml").read_text()
    )
    run_config["annotation_dir"] = str(annotation_dir)
    run_config.pop("gene_filters", None)
    out.write_text(yaml.safe_dump(run_config, sort_keys=False))
    logger.info("Wrote %s", out)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=REPO / "configs" / "gpn_msa_benchmarks.yaml"
    )
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    prefix = config["chrom_prefix"]

    parts = []
    for name in [n for n in BENCHMARKS if n not in NON_CODING_BENCHMARKS]:
        df, _ = load_benchmark(config["data_dir"], name, prefix)
        parts.append(df.select("id", "chrom", "pos", "ref", "alt"))
    variants = (
        pl.concat(parts)
        .unique("id")
        .with_columns(
            (pl.lit(prefix) + pl.col("chrom").str.strip_prefix("chr")).alias("chrom")
        )
        .sort("chrom", "pos", "ref", "alt")
    )
    annotation_dir = Path(config["annotation_dir"])
    annotation_dir.mkdir(parents=True, exist_ok=True)
    out = annotation_dir / "variant_metadata.parquet"
    variants.write_parquet(out)
    logger.info("Wrote %s: %d variants", out, variants.height)
    write_run_config(annotation_dir)


if __name__ == "__main__":
    main()
