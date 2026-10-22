#!/usr/bin/env python3
"""Score variants with a trained model.

    perlof-score --annotation-file annotations.parquet --model-dir path/to/model_dir \\
        --model-name perlof --output scores.parquet

`--model-dir` holds `best_model.ckpt`. The checkpoint carries the annotation list, the scaling
fitted on its training variants and the model class, so nothing else is needed. The annotation
file needs `id`, `region` and the model's annotation columns, raw (unscaled). The output has the
columns id, region and `<model-name>`. `scripts/sumstats_crossfit.py --apply` scores each variant
with the models of a crossfit experiment that have not seen it, through `cmd_vep`.
"""

import argparse
import logging
import sys
from pathlib import Path

import polars as pl
from tqdm import tqdm

logging.basicConfig(
    format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

BATCH_SIZE = 2_000_000


def cmd_vep(args):
    """Score the variants of one annotation file with a trained model (`--model-dir`)."""
    import numpy as np
    import torch

    import perlof.models as perlof_models
    from perlof.sumstats_data import smart_standardize

    checkpoint = Path(args.model_dir) / "best_model.ckpt"
    logger.info(f"Checkpoint: {checkpoint}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = perlof_models.load_model(checkpoint).to(device)
    anno_cols = list(model.hparams.annotations)
    standardize_dict = model.hparams.annotation_standardize_dict
    for col, stats in standardize_dict.items():
        # smart_standardize indexes the columns by stats["col"]: a mismatch would scale the
        # wrong column rather than fail
        if anno_cols.index(col) != stats["col"]:
            raise ValueError(f"{checkpoint}: scaling of {col} is for column {stats['col']}, not {anno_cols.index(col)}")
    logger.info(f"{type(model).__name__} on {device}: {len(anno_cols)} annotations, {len(standardize_dict)} scaled")

    logger.info(f"Scoring variants from {args.annotation_file}")
    annotations = pl.scan_parquet(args.annotation_file)
    missing = [c for c in anno_cols if c not in annotations.collect_schema().names()]
    if missing:
        raise ValueError(
            f"{len(missing)} annotation(s) the model was trained on are not in "
            f"{args.annotation_file}: {missing}"
        )
    # Collect id+region once; use this same frame for scoring to guarantee
    # that row order is identical between the id/region columns and variant_scores.
    id_region_df = annotations.select("id", "region").collect()
    num_rows = len(id_region_df)

    all_scores = []
    with torch.no_grad():
        for start in tqdm(range(0, num_rows, BATCH_SIZE)):
            annos_np = annotations.slice(start, BATCH_SIZE).select(anno_cols).collect().to_numpy()
            annos_np, _ = smart_standardize(annos_np, anno_cols, standardize_dict)
            x = torch.tensor(annos_np, dtype=torch.float32, device=device)
            all_scores.append(perlof_models.score_variants(model, x).cpu().numpy())

    out_df = id_region_df.with_columns(pl.Series(args.model_name, np.concatenate(all_scores)))
    if getattr(args, "return_only", False):
        return out_df
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out_df.write_parquet(args.output)
    logger.info(f"Wrote {args.output}: {num_rows:,} variants scored for model '{args.model_name}'")


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--annotation-file",
        required=True,
        help="Parquet with id, region and the model's annotation columns",
    )
    parser.add_argument("--model-dir", required=True, help="Directory with best_model.ckpt")
    parser.add_argument(
        "--model-name",
        required=True,
        help="Name of the score column in the output parquet",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output parquet path (columns: id, region, {model_name})",
    )
    return parser


def main():
    cmd_vep(build_parser().parse_args())


if __name__ == "__main__":
    main()
