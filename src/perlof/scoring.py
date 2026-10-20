#!/usr/bin/env python3
"""Score variants with a trained model.

    python -m perlof.scoring \\
        --annotation-file annotations_fill_na.parquet \\
        --model-dir path/to/model_dir \\
        --model-name perlof \\
        --output scores.parquet

`--model-dir` holds `best_model.ckpt` (or `logs/best_model.ckpt`), and optionally a
`model_config.yaml` and `anno_standardizing_factors.pkl`; without them the annotation
set and the scaling factors come from the checkpoint. The output has the columns id,
region and `<model-name>`. `scripts/sumstats_crossfit.py --apply` scores held-out
variants through `cmd_vep`.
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


def cmd_vep(args):
    """Score the variants of one annotation file with a trained model (`--model-dir`)."""
    import pickle

    import numpy as np
    import torch
    import yaml

    import perlof.models as perlof_models
    from perlof.sumstats_data import smart_standardize

    model_dir = Path(args.model_dir)
    model_name = args.model_name

    # ── Locate the checkpoint ─────────────────────────────────────────────────
    for candidate in (
        model_dir / "best_model.ckpt",
        model_dir / "logs" / "best_model.ckpt",
    ):
        if candidate.exists():
            checkpoint = str(candidate)
            break
    else:
        raise FileNotFoundError(
            f"No best_model.ckpt found in {model_dir} or {model_dir}/logs"
        )
    logger.info(f"Checkpoint: {checkpoint}")

    try:
        ckpt_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:  # torch too old for weights_only
        ckpt_data = torch.load(checkpoint, map_location="cpu")
    ckpt_hparams = dict(ckpt_data.get("hyper_parameters", {}))

    # ── Annotation set + architecture ─────────────────────────────────────────
    config_file = model_dir / "model_config.yaml"
    if config_file.exists():
        logger.info(f"Loading model config from {config_file}")
        with open(config_file, "rb") as fh:
            model_config = yaml.safe_load(fh)
        anno_cols = list(model_config["rare_variant_annotations"])
        model_type = model_config["model"].get("type", args.model_type)
    else:
        # A training run writes only best_model.ckpt; the model's hparams hold the
        # resolved annotation list, the fitted scaling factors and the architecture.
        if "annotations" not in ckpt_hparams:
            raise ValueError(
                f"{config_file} does not exist and the checkpoint has no "
                "'annotations' hyperparameter, so the annotation set is unknown. "
                "Supply a model_config.yaml with `rare_variant_annotations`."
            )
        anno_cols = list(ckpt_hparams["annotations"])
        model_type = args.model_type
        logger.info(
            f"No model_config.yaml — reading the checkpoint's hparams instead "
            f"({len(anno_cols)} annotations, model type {model_type})"
        )

    # ── Standardization factors ───────────────────────────────────────────────
    # The per-trial dict stored in the checkpoint wins: it is already restricted and
    # reindexed to this model's annotation order. An explicit pkl in the model dir is
    # the fallback for older model dirs. A model trained WITH scaling always carries
    # the hparam, so it can never be silently scored on the raw scale.
    standardize_dict = ckpt_hparams.get("annotation_standardize_dict")
    factors_source = "checkpoint hparams"
    if standardize_dict is None:
        factors_pkl = model_dir / "anno_standardizing_factors.pkl"
        if factors_pkl.exists():
            with open(factors_pkl, "rb") as fh:
                standardize_dict = pickle.load(fh)
            factors_source = str(factors_pkl)

    if standardize_dict is not None:
        if 'delta_score' in standardize_dict:
            standardize_dict['spliceai_delta_score'] = standardize_dict['delta_score']
        standardize_dict = {k: v for k, v in standardize_dict.items() if k in anno_cols}
        # smart_standardize indexes annos_np by stats["col"], so a mismatch here
        # would scale the wrong column rather than fail loudly.
        for col, stats in standardize_dict.items():
            if anno_cols.index(col) != stats["col"]:
                raise ValueError(
                    f"Standardization index mismatch for '{col}': factors say column "
                    f"{stats['col']}, annotation order says {anno_cols.index(col)}"
                )
        logger.info(
            f"Standardizing {len(standardize_dict)}/{len(anno_cols)} annotations "
            f"(factors from {factors_source})"
        )
        logger.info(f"Standardization factors:{standardize_dict}")
    else:
        logger.warning(
            "No standardization factors in the checkpoint or the model dir — "
            "scoring RAW annotations. This is correct only if the model was trained "
            "without standardization (standardize_annotations: false)."
        )

    # ── Load model ─────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using {device}")

    # the model stores its class in the checkpoint
    model_type = ckpt_hparams.get("model_class", model_type)
    logger.info(f"Model type {model_type}")
    model = perlof_models.load_model(model_type, checkpoint)
    model = model.eval().to(device)

    # ── Score variants ─────────────────────────────────────────────────────────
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
    batch_size = 2_000_000

    all_scores = []
    with torch.no_grad():
        for start in tqdm(range(0, num_rows, batch_size)):
            annos_np = (
                annotations.slice(start, batch_size)
                .select(anno_cols)
                .collect()
                .to_numpy()
            )
            if standardize_dict is not None:
                annos_np, _ = smart_standardize(annos_np, anno_cols, standardize_dict)
            scores = (
                perlof_models.score_variants(
                    model, torch.tensor(annos_np, dtype=torch.float32, device=device)
                )
                .cpu()
                .numpy()
            )
            all_scores.append(scores)

    variant_scores = np.concatenate(all_scores)
    out_df = id_region_df.with_columns(pl.Series(model_name, variant_scores))
    if getattr(args, "return_only", False):
        return out_df
    # ── Write output ───────────────────────────────────────────────────────────
    else:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Writing VEP scores → {args.output}")
        (
            out_df.write_parquet(
                args.output
            )
        )
        logger.info(f"Done — {num_rows:,} variants scored for model '{model_name}'")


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
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Directory with best_model.ckpt (or logs/best_model.ckpt) "
        "[+ model_config.yaml + anno_standardizing_factors.pkl]",
    )
    parser.add_argument(
        "--model-type",
        default="perlof",
        help="Model name in perlof.models' MODEL_REGISTRY; only used when neither "
        "the checkpoint (`model_class`) nor a model_config.yaml (`model.type`) "
        "names it (default: perlof)",
    )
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
