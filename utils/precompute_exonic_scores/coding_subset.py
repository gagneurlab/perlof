"""The coding SNVs of a processed annotation file: LOFTEE HC, LOFTEE LC, missense /
inframe and synonymous rows (variant x protein-coding gene), with the columns the PERLoF /
PERLoF+ models and the gene-constraint analysis need.

The class is the first match, as in analysis/gene_constraint/gene_constraint_bias.ipynb and
the former plof_scaling_slim.ipynb, except that LOFTEE LC is kept as its own class:
LOFTEE HC > LOFTEE LC > other PTV (stop gained / frameshift / splice site, not LOFTEE:
dropped) > missense / inframe > splice region (dropped) > synonymous.

    python utils/precompute_exonic_scores/coding_subset.py --input ANNOTATION.parquet \\
        --output CODING.parquet --exp-dir EXP [--exp-dir EXP2 ...]
"""

import argparse
from pathlib import Path

import polars as pl
import torch
import yaml

CLASSES = ["LOFTEE HC", "LOFTEE LC", "missense / inframe", "synonymous"]
EXTRA = ["cadd_phred", "cadd_phred_is_na", "alphagenome_avi", "alphagenome_avi_is_na",
         "gpn-star-hg38-v100-200m", "gpn-star-hg38-v100-200m_is_na"]


def consequence_class(present):
    def has(*cols):
        cols = [c for c in cols if c in present]  # an SNV file has no indel consequences
        return pl.any_horizontal(pl.col(c).cast(pl.Float64).fill_null(0) == 1 for c in cols) if cols else pl.lit(False)

    return (
        pl.when(has("loftee_hc")).then(pl.lit("LOFTEE HC"))
        .when(has("loftee_lc")).then(pl.lit("LOFTEE LC"))
        .when(has("consequence_stop_gained", "consequence_frameshift_variant",
                  "consequence_splice_acceptor_variant", "consequence_splice_donor_variant")).then(pl.lit("other"))
        .when(has("consequence_missense_variant", "consequence_inframe_deletion", "consequence_inframe_insertion",
                  "consequence_protein_altering_variant", "consequence_start_lost", "consequence_stop_lost"))
        .then(pl.lit("missense / inframe"))
        .when(has("consequence_splice_region_variant", "consequence_splice_donor_region_variant")).then(pl.lit("other"))
        .when(has("consequence_synonymous_variant")).then(pl.lit("synonymous"))
        .otherwise(pl.lit("other"))
    )


def model_inputs(exp_dir):
    """The annotations the models of a crossfit experiment (or of the first member of an
    ensemble, `ensemble_of`) take, from the full model's checkpoint."""
    config = yaml.safe_load(open(Path(exp_dir) / "config.yaml"))
    crossfit = Path(config["ensemble_of"][0] if config.get("ensemble_of") else exp_dir) / "crossfit"
    ckpt = torch.load(crossfit / "full" / "best_model.ckpt", map_location="cpu", weights_only=False)
    return list(ckpt["hyper_parameters"]["annotations"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--exp-dir", type=Path, action="append", required=True, help="experiment(s) whose model inputs to keep")
    p.add_argument("--row-group-size", type=int, default=250_000)
    args = p.parse_args()

    lf = pl.scan_parquet(args.input)
    present = set(lf.collect_schema().names())
    cols = []
    for exp_dir in args.exp_dir:
        for c in model_inputs(exp_dir) + EXTRA:
            if c in present and c not in cols:
                cols.append(c)
    tmp = args.output.with_name(f".{args.output.name}.tmp")
    (
        lf.select("id", "region", consequence_class(present).alias("cls"), *cols)
        .filter(pl.col("cls").is_in(CLASSES))
        .sink_parquet(tmp, row_group_size=args.row_group_size)
    )
    tmp.replace(args.output)
    print(pl.scan_parquet(args.output).group_by("cls").agg(n=pl.len(), genes=pl.col("region").n_unique()).sort("cls").collect())


if __name__ == "__main__":
    main()
