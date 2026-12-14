"""
Merge the shards of precompute_esmc_scores.py into the single ESM-C table read
by the annotation pipeline (annotation_functions.prepare_esmc): one row per
(transcript, position, alt aa), columns
    enst_id, ensg_id, gene_name, protein_position (1-based), ref_aa, alt_aa, esmc_llr

Shards from before the _PAR_Y fix hold the chrY copies of pseudoautosomal genes
under the chrX IDs with identical scores; those duplicates are dropped.

Usage:
    python prepare_esmc_scores.py \\
        --esmc-shards "$PERLOF_DATA/project/.../esmc/shard_*.parquet" \\
        --esmc-out $PERLOF_DATA/project/.../esmc/esmc_600m_canonical.parquet
"""

import argparse
import logging

import polars as pl

logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
log = logging.getLogger(__name__)

KEY = ["enst_id", "protein_position", "alt_aa"]


def merge_esmc(shards, out_path):
    esmc = (
        pl.scan_parquet(shards)
        .with_columns(pl.col(pl.Categorical).cast(pl.Utf8))
        .select("enst_id", "ensg_id", "gene_name", "protein_position",
                "ref_aa", "alt_aa", "esmc_llr")
        .unique(KEY, keep="first")
        .sort("ensg_id", "enst_id", "protein_position", "alt_aa")
        .collect()
    )
    n_dup = esmc.select(pl.struct(KEY).is_duplicated().sum()).item()
    assert n_dup == 0, n_dup
    log.info(f"ESM-C: {esmc.height:,} substitutions, {esmc['enst_id'].n_unique():,} "
             f"transcripts, {esmc['ensg_id'].n_unique():,} genes -> {out_path}")
    esmc.write_parquet(out_path, compression="zstd", statistics=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--esmc-shards", required=True, help="glob of the shard files")
    parser.add_argument("--esmc-out", required=True)
    args = parser.parse_args()

    merge_esmc(args.esmc_shards, args.esmc_out)


if __name__ == "__main__":
    main()
