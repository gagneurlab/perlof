#!/usr/bin/env python3
"""
run_burdens.py — DeepRVAT burden-score pipeline (CLI entry point)

Subcommands
-----------
  vep               Score variants with a DeepRVAT model for one batch.
  burdens           Aggregate per-variant scores to gene-level burdens for one
                    (model, threshold) combination. The score comes either from a
                    `vep` output (--vep-scores-dir) or straight from a column of
                    annotations_fill_na.parquet (--from-annotations), in which case
                    no model is involved and the `vep` step is skipped entirely.
  bgen              Build a BGEN pseudovariant file from a burden parquet.
  allele-counts     Count carriers per (region, btype, trait) for one
                    phenotype file.
  merge-allele-counts
                    Concatenate per-phenotype allele-count parquets into a
                    single allele_count_by_trait.parquet.

Naming convention (consistent with downstream notebooks)
--------------------------------------------------------
  Burden columns    : {model_name}_sum, {model_name}_max, n_variants
  BGEN filename     : {model_name}-{threshold_str}-pseudovariants.bgen
  btype (REGENIE)   : {model_name}   — from BGEN filename split('-')[0]
  allele_filter     : {threshold_str} — from BGEN filename split('-')[1]
  btype (allele cnt): {model_name}   — direct join key in eval notebooks

Usage examples
--------------
  python run_burdens.py vep \\
      --annotation-file data/batch_0/annotations_fill_na.parquet \\
      --model-dir models/my_model \\
      --wgs-training-dir /path/to/wgs_training \\
      --model-name deeprvat_wgs \\
      --output burdens/deeprvat_wgs/vep_scores/batch_0.parquet

  python run_burdens.py burdens \\
      --model-name deeprvat_wgs \\
      --threshold-col ac_cohort --threshold-val 20 \\
      --ag-file-base-dir data/ \\
      --batches batch_0 batch_1 batch_2 batch_3 \\
      --vep-scores-dir burdens/deeprvat_wgs/vep_scores \\
      --output burdens/deeprvat_wgs/burdens_ac_cohort_20.parquet

  # Score that is already a column of annotations_fill_na.parquet: no model, no
  # checkpoint, no vep step -- --model-name IS the annotation column name.
  python run_burdens.py burdens \\
      --model-name am_pathogenicity \\
      --threshold-col ac_cohort --threshold-val 20 \\
      --ag-file-base-dir data/ \\
      --batches batch_0 batch_1 batch_2 batch_3 \\
      --from-annotations \\
      --output burdens/am_pathogenicity/burdens_ac_cohort_20.parquet

  python run_burdens.py bgen \\
      --burden-file burdens/deeprvat_wgs/burdens_ac_cohort_20.parquet \\
      --model-name deeprvat_wgs --threshold-str ac_cohort_20 \\
      --output-bgen bgen/deeprvat_wgs/deeprvat_wgs-ac_cohort_20-pseudovariants.bgen \\
      --output-sample bgen/deeprvat_wgs/deeprvat_wgs-ac_cohort_20-pseudovariants.sample

  python run_burdens.py allele-counts \\
      --model-names deeprvat_wgs deeprvat_baseline \\
      --ac-threshold-str ac_cohort_20 \\
      --burdens-base-dir burdens/ \\
      --sample-file cohort_samples.txt \\
      --pheno-file phenotypes/base_phenos_binary.txt \\
      --output burdens/tmp_allele_counts/base_phenos_binary.parquet

  python run_burdens.py merge-allele-counts \\
      --input burdens/tmp_allele_counts/pheno1.parquet burdens/tmp_allele_counts/pheno2.parquet \\
      --output burdens/allele_count_by_trait.parquet
"""

import argparse
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice
from pathlib import Path
import polars as pl
from tqdm import tqdm


logging.basicConfig(
    format="[%(asctime)s] %(levelname)s:%(name)s: %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════


def _batched(xs, n):
    it = iter(xs)
    while True:
        b = list(islice(it, n))
        if not b:
            break
        yield b


# ══════════════════════════════════════════════════════════════════════════════
# vep
# ══════════════════════════════════════════════════════════════════════════════


def cmd_vep(args):
    """Score variants with a DeepRVAT aggregation model for one batch."""
    import pickle

    import numpy as np
    import torch
    import yaml

    # Add wgs_training/ to path so deeprvat is importable
    sys.path.insert(0, str(args.wgs_training_dir))
    logger.info(sys.path)
    import deeprvat.deeprvat.models_anngeno_gene_batch as deeprvat_models  # noqa: E402
    from train_data_loader import smart_standardize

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
        model_type = model_config["model"]["type"]
        init_config = model_config["model"]["config"]
    else:
        # Training runs (hpopt_1_5/train.sbatch) write only best_model.ckpt into
        # logs/{run_name}/. DeepSet.__init__ calls save_hyperparameters(config) and
        # save_hyperparameters(kwargs), so the resolved annotation list, the fitted
        # scaling factors and the full architecture are all inside the checkpoint.
        if "annotations" not in ckpt_hparams:
            raise ValueError(
                f"{config_file} does not exist and the checkpoint has no "
                "'annotations' hyperparameter, so the annotation set is unknown. "
                "Supply a model_config.yaml with `rare_variant_annotations`."
            )
        anno_cols = list(ckpt_hparams["annotations"])
        model_type = args.model_type
        init_config = ckpt_hparams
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

    model_class = getattr(deeprvat_models, model_type)
    model = model_class.load_from_checkpoint(
        checkpoint,
        config=init_config,
        phi_only=True,
    )

    model.hparams.agg_only = True
    model = model.eval().to(device)
    agg_model = model.agg_model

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
                agg_model.score_variants(
                    torch.tensor(annos_np, dtype=torch.float32, device=device)
                )
                .squeeze(-1)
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


# ══════════════════════════════════════════════════════════════════════════════
# burdens
# ══════════════════════════════════════════════════════════════════════════════


def cmd_burdens(args):
    """Aggregate per-variant scores to gene-level burdens for one (model, threshold).

    The per-variant score is read either from a VEP score parquet written by the
    `vep` subcommand (--vep-scores-dir) or, when the score is already a column of
    annotations_fill_na.parquet, from the annotation file itself
    (--from-annotations). In the latter case --model-name must name that column.
    """
    from tqdm import tqdm

    model_name = args.model_name
    threshold_col = args.threshold_col
    threshold_val = args.threshold_val
    anno_cols = [model_name]

    from_annotations = args.from_annotations
    if not from_annotations and args.vep_scores_dir is None:
        raise ValueError(
            "--vep-scores-dir is required unless --from-annotations is given"
        )
    vep_scores_dir = Path(args.vep_scores_dir) if args.vep_scores_dir else None
    if from_annotations:
        logger.info(
            f"Reading per-variant scores from the '{model_name}' annotation column "
            "(--from-annotations); no model is loaded"
        )
    variants_to_keep_file = args.variants_to_keep
    regions_to_keep_file = args.regions_to_keep

    # Load regions filter once (shared across all batches)
    if regions_to_keep_file:
        regions_whitelist = set(
            pl.read_parquet(regions_to_keep_file)["region"].to_list()
        )
        logger.info(
            f"regions_to_keep: {len(regions_whitelist):,} regions from {regions_to_keep_file}"
        )
    else:
        regions_whitelist = None

    aggs = [
        pl.sum(model_name).alias(f"{model_name}_sum"),
        pl.max(model_name).alias(f"{model_name}_max"),
        pl.len().alias("n_variants"),
    ]

    out_path = Path(args.output)
    tmp_dir = (
        out_path.parent / f"tmp_burdens_{model_name}_{threshold_col}_{threshold_val}"
    )
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Chunks are collected below with a glob, so leftovers from an aborted run would
    # be concatenated into this one. When the two runs used different chunk sizes the
    # stale files are not all overwritten, which duplicates rows instead of failing.
    stale_chunks = sorted(tmp_dir.glob("burdens_chunk*.parquet"))
    if stale_chunks:
        logger.info(
            f"Removing {len(stale_chunks)} stale chunk file(s) from a previous run "
            f"in {tmp_dir}"
        )
        for stale in stale_chunks:
            stale.unlink()

    chunk_idx = 0

    for batch in args.batches:
        logger.info(f"Processing batch '{batch}' ...")
        ag_file = Path(args.ag_file_base_dir) / batch
        gt_dir = ag_file / "gt_long_by_region"
        annotation_file = ag_file / "annotations_fill_na.parquet"

        annotations = pl.scan_parquet(str(annotation_file))

        all_regions = [
            d.replace("region=", "")
            for d in os.listdir(gt_dir)
            if d.startswith("region=")
        ]
        if regions_whitelist is not None:
            all_regions = [r for r in all_regions if r in regions_whitelist]
            logger.info(f"  {len(all_regions)} regions after regions_to_keep filter")
        else:
            logger.info(f"  {len(all_regions)} regions in {gt_dir}")

        # # Threshold filter
        # CODING = [
        #     "consequence_stop_gained", "consequence_frameshift_variant",
        #     "consequence_stop_lost", "consequence_start_lost",
        #     "consequence_splice_acceptor_variant", "consequence_splice_donor_variant",
        #     "consequence_missense_variant", "consequence_synonymous_variant",
        # ]
        all_vars_to_keep = (
            annotations.filter(pl.col(threshold_col) <= threshold_val)
            #DELETE THIS AGAIN!!!
            # .filter(pl.sum_horizontal(CODING) > 0)
            .select("id")
            .unique()
            .collect()
        )

        logger.info(
            f"  {len(all_vars_to_keep):,} variants pass "
            f"{threshold_col} <= {threshold_val}"
        )

        # Optional variants-to-keep filter
        if variants_to_keep_file:
            extra_keep = pl.read_parquet(variants_to_keep_file).select("id")
            logger.info(
                f"  Applying variants_to_keep ({len(extra_keep):,} IDs from "
                f"{variants_to_keep_file})"
            )
            all_vars_to_keep = all_vars_to_keep.join(extra_keep, on="id", how="semi")
            logger.info(f"  {len(all_vars_to_keep):,} variants remain")

        # id → region → model_name score
        if from_annotations:
            available = annotations.collect_schema().names()
            if model_name not in available:
                raise ValueError(
                    f"--from-annotations: column '{model_name}' is not in "
                    f"{annotation_file}. Available columns: {sorted(available)}"
                )
            ann_with_score = annotations.select(["id", "region", model_name])
            n_null = (
                ann_with_score.select(pl.col(model_name).is_null().sum())
                .collect()
                .item()
            )
            if n_null:
                logger.warning(
                    f"  '{model_name}' has {n_null:,} null values in "
                    f"{annotation_file}; those variants are skipped by sum/max but "
                    "still counted in n_variants"
                )
        else:
            vep_file = vep_scores_dir / f"{batch}.parquet"
            vep_scores = pl.scan_parquet(str(vep_file))
            ann_with_score = annotations.select(["id", "region"]).join(
                vep_scores, on=["id", "region"], how="inner"
            )

        # Expand the partition glob ONCE per batch, not once per chunk. Listing the
        # region=*/ tree is a fixed cost that does not shrink with chunk_size, so
        # doing it inside the loop made a small chunk_size quadratically expensive
        # (e.g. 18k regions at chunk_size=10 → 1808 directory walks instead of 1).
        gt_all = pl.scan_parquet(
            str(gt_dir / "region=*/*.parquet"),
            hive_partitioning=True,
        ).select(["id", "region", "sample", "gt"])

        for region_chunk in tqdm(
            list(_batched(all_regions, args.chunk_size)),
            desc=f"batch={batch}",
        ):
            gt_chunk = gt_all.filter(pl.col("region").is_in(region_chunk))
            ann_chunk = ann_with_score.filter(
                pl.col("region").is_in(region_chunk)
            ).select(["id", "region", *anno_cols])
            burdens_chunk = (
                gt_chunk.join(all_vars_to_keep.lazy(), on="id", how="semi")
                .join(ann_chunk, on=["id", "region"], how="inner")
                .with_columns(pl.col(anno_cols) * pl.col("gt"))
                .group_by(["region", "sample"])
                .agg(aggs)
                .collect()
            )
            out_file = tmp_dir / f"burdens_chunk{chunk_idx:04d}.parquet"
            burdens_chunk.write_parquet(str(out_file))
            chunk_idx += 1

    chunk_files = sorted(tmp_dir.glob("burdens_chunk*.parquet"))
    logger.info(f"Combining {len(chunk_files)} chunk(s) → {args.output}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a sibling temp file and rename into place. A parquet footer is written
    # last, so writing straight to out_path lets a killed job (OOM, scancel, Ctrl-C)
    # leave a truncated file that looks present to snakemake but fails every later
    # read with "Invalid thrift: bad data". os.replace is atomic within a filesystem,
    # so out_path is either absent or complete.
    tmp_out = out_path.with_name(out_path.name + ".tmp")
    pl.concat([pl.read_parquet(str(f)) for f in chunk_files]).write_parquet(
        str(tmp_out)
    )
    os.replace(str(tmp_out), str(out_path))
    logger.info(
        f"Done — {args.output}\n"
        f"  columns: {model_name}_sum, {model_name}_max, n_variants"
    )


# ══════════════════════════════════════════════════════════════════════════════
# bgen
# ══════════════════════════════════════════════════════════════════════════════


def _process_chunk(
    burden_matrix, chunk_idx, region_chunk, burden_col, samples, tmp_path, da_threshold
):
    this_m = burden_matrix.filter(pl.col("region").is_in(region_chunk))
    if da_threshold is not None:
        this_m = this_m.filter(pl.col(burden_col) > da_threshold)
    this_m = (
        this_m.sort(burden_col, descending=True)
        .unique(subset=["region", "sample"], keep="first")
        .pivot(on="region", index="sample", values=burden_col)
        .join(samples, on="sample", how="right")
        .fill_null(0)
    )
    this_m.write_parquet(str(tmp_path / f"chunk_{chunk_idx}.parquet"))


def cmd_bgen(args):
    """Build a BGEN pseudovariant file from a burden parquet."""
    import numpy as np
    import pandas as pd
    from bgen import BgenWriter
    from tqdm import tqdm

    model_name = args.model_name
    threshold_str = args.threshold_str

    if (model_name.endswith("sum") or model_name.endswith("max")):
        burden_col = model_name
    else:
        burden_col = f"{model_name}_sum"
    print(burden_col)
    Path(args.output_bgen).parent.mkdir(parents=True, exist_ok=True)

    # ── Load long burden matrix ────────────────────────────────────────────────
    logger.info(f"Loading burden file: {args.burden_file}")
    burden_matrix = pl.read_parquet(
        args.burden_file, columns=["region", "sample", burden_col]
    )
    regions = sorted(burden_matrix["region"].unique().to_list())
    samples = pl.DataFrame(
        {"sample": sorted(burden_matrix["sample"].unique().to_list())}
    )
    n_regions = len(regions)
    n_samples = len(samples)
    logger.info(f"  {n_samples:,} samples, {n_regions:,} regions")

    # ── Pivot to wide in parallel chunks ──────────────────────────────────────
    tmp_path = Path(args.output_bgen).parent / f"tmp_{model_name}_{threshold_str}"
    tmp_path.mkdir(parents=True, exist_ok=True)

    region_chunks = list(_batched(regions, args.chunk_size))
    n_chunks = len(region_chunks)
    logger.info(f"Pivoting to wide format in {n_chunks} chunk(s) ...")

    if args.da_threshold is not None:
        logger.info(f"Applying DeepRVAT threshold: {args.da_threshold} to burdens ")

    actual_workers = min(args.n_workers, n_chunks) if n_chunks > 0 else 1
    with ThreadPoolExecutor(max_workers=actual_workers) as exc:
        futures = {
            exc.submit(
                _process_chunk,
                burden_matrix,
                i,
                chunk,
                burden_col,
                samples,
                tmp_path,
                args.da_threshold,
            ): i
            for i, chunk in enumerate(region_chunks)
        }
        for fut in tqdm(as_completed(futures), total=n_chunks, desc="Pivoting"):
            fut.result()

    logger.info("Joining wide chunks ...")
    final_matrix = pl.read_parquet(str(tmp_path / "chunk_0.parquet"))
    for i in tqdm(range(1, n_chunks), desc="Joining"):
        final_matrix = final_matrix.join(
            pl.read_parquet(str(tmp_path / f"chunk_{i}.parquet")),
            on="sample",
            how="left",
        )

    sample_ids = final_matrix["sample"].to_numpy()
    genes_df = final_matrix.drop("sample")
    genes = genes_df.columns
    n_genes = len(genes)
    burdens = genes_df.to_numpy()
    logger.info(f"Wide matrix: {len(sample_ids):,} samples × {n_genes:,} genes")

    # ── Write .sample file ─────────────────────────────────────────────────────
    logger.info(f"Writing sample file: {args.output_sample}")
    sample_df = pd.DataFrame({"FID": sample_ids, "IID": sample_ids})
    pd.concat(
        [
            pd.DataFrame({"ID_1": [0], "ID_2": [0]}),
            sample_df.rename(columns={"FID": "ID_1", "IID": "ID_2"}),
        ]
    ).to_csv(args.output_sample, sep=" ", index=False)

    # ── Write BGEN file ────────────────────────────────────────────────────────
    logger.info(f"Writing BGEN: {args.output_bgen}")
    pseudovar_pos = list(range(1, n_genes + 1))

    with BgenWriter(
        args.output_bgen, len(sample_ids), samples=list(sample_ids.astype(str))
    ) as bgen_writer:
        for i in tqdm(range(n_genes), desc="Writing pseudovariants"):
            varid = f"pseudovariant_gene_{genes[i]}"
            this_burdens = burdens[:, i].astype(float)
            b_min, b_max = this_burdens.min(), this_burdens.max()
            norm_burdens = (
                2.0 * (this_burdens - b_min) / (b_max - b_min)
                if b_max > b_min
                else np.zeros_like(this_burdens)
            )
            bgen_writer.add_variant(
                varid=varid,
                rsid=varid,
                chrom="chr1",
                pos=pseudovar_pos[i],
                alleles=["A", "C"],
                genotypes=np.stack(
                    (
                        norm_burdens / 2.0,
                        np.zeros_like(norm_burdens),
                        1.0 - norm_burdens / 2.0,
                    ),
                    axis=1,
                ),
                ploidy=2,
                bit_depth=16,
            )

    logger.info(
        f"Done — BGEN written: {args.output_bgen}\n"
        f"  model: {model_name}, threshold: {threshold_str}, "
        f"samples: {len(sample_ids):,}, genes: {n_genes:,}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# allele-counts
# ══════════════════════════════════════════════════════════════════════════════


def cmd_allele_counts(args):
    """Count carriers per (region, btype, trait) for one phenotype file."""
    import pandas as pd

    is_quant = args.quant

    # ── Load sample file ───────────────────────────────────────────────────────
    logger.info(f"Loading sample file: {args.sample_file}")
    sample_ids = None
    if getattr(args, "sample_file", None) is not None:
        sample_raw = pd.read_csv(args.sample_file, sep=r"\s+", header=None, dtype=str)
        if sample_raw.shape[1] >= 2:
            first = sample_raw.iloc[0, 0].upper()
            if first in {"FID", "IID", "#IID", "#FID"}:
                sample_raw = sample_raw.iloc[1:]
            sample_ids = set(sample_raw.iloc[:, 1].tolist())
        else:
            sample_ids = set(sample_raw.iloc[:, 0].tolist())
        logger.info(f"  {len(sample_ids):,} samples in cohort")

    # ── Load phenotype file ────────────────────────────────────────────────────
    logger.info(f"Loading phenotype file: {args.pheno_file}")
    pheno_raw = pd.read_csv(
        args.pheno_file, sep=r"\s+", dtype=str, na_values=["-9", "NA", ""]
    )
    pheno_raw.columns = [c.strip() for c in pheno_raw.columns]

    id_cols = pheno_raw.columns[:2].tolist()
    iid_col = "IID" if "IID" in id_cols else id_cols[-1]
    trait_cols = args.trait_cols if args.trait_cols else list(pheno_raw.columns[2:])

    pheno_raw = pheno_raw[[iid_col] + trait_cols].rename(columns={iid_col: "sample"})
    if sample_ids is not None:
        pheno_raw = pheno_raw[pheno_raw["sample"].isin(sample_ids)]
    logger.info(
        f"  {len(pheno_raw):,} samples after cohort filter; traits: {trait_cols}"
    )

    for tc in trait_cols:
        pheno_raw[tc] = pd.to_numeric(pheno_raw[tc], errors="coerce")
    pheno_pl = pl.from_pandas(pheno_raw)

    # ── Compute allele counts per model ───────────────────────────────────────
    all_results = []
    burdens_base = Path(args.burdens_base_dir)

    da_threshold = args.da_threshold
    # Label written into the da_threshold column. Taken verbatim from --da-label so
    # it matches the caller's spelling exactly (a workflow passing "0" would not
    # round-trip through float as "0"); derived from the value otherwise.
    da_label = args.da_label
    if da_label is None:
        da_label = "none" if da_threshold is None else str(da_threshold)

    for model_name in args.model_names:
        burden_file = (
            burdens_base / model_name / f"burdens_{args.ac_threshold_str}.parquet"
        )
        score_col = f"{model_name}_sum"
        logger.info(f"Loading: {burden_file}")
        df = pl.read_parquet(
            str(burden_file), columns=["region", "sample", score_col]
        ).with_columns(pl.col("sample").cast(pl.Utf8))
        if da_threshold is not None:
            df = df.filter(pl.col(score_col) > da_threshold)
        carriers = df.select(["region", "sample"])
        logger.info(
            f"  {carriers.height:,} carrier (region, sample) pairs "
            + (
                f"[{score_col} > {da_threshold}]"
                if da_threshold is not None
                else f"[all non-null {score_col}]"
            )
        )

        for trait in trait_cols:
            if is_quant:
                cases = pheno_pl.filter(pl.col(trait).is_not_null()).select("sample")
            else:
                # Binary coding: 1 = case, 0 = control
                cases = (
                    pheno_pl.with_columns(pl.col(trait).cast(pl.Float64))
                    .filter(pl.col(trait) == 1.0)
                    .select("sample")
                )
            if len(cases) == 0:
                logger.warning(f"  No cases for trait '{trait}' — skipping")
                continue

            all_results.append(
                carriers.join(cases, on="sample", how="semi")
                .group_by("region")
                .agg(pl.len().alias("n_cases_with_var"))
                .with_columns(
                    trait=pl.lit(trait),
                    btype=pl.lit(model_name),
                    # Keeps rows from different thresholds distinct once several
                    # allele-count files are merged; matches allele_filter in the
                    # REGENIE output.
                    allele_filter=pl.lit(args.ac_threshold_str),
                    # Same, for the burden-score cutoff ("none" = unfiltered).
                    da_threshold=pl.lit(da_label),
                )
            )

    result = (
        pl.concat(all_results)
        if all_results
        else pl.DataFrame(
            schema={
                "region": pl.Utf8,
                "n_cases_with_var": pl.UInt32,
                "trait": pl.Utf8,
                "btype": pl.Utf8,
                "allele_filter": pl.Utf8,
                "da_threshold": pl.Utf8,
            }
        )
    )

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    result.write_parquet(args.output)
    logger.info(
        f"Allele counts written → {args.output}\n"
        f"  allele_filter: {args.ac_threshold_str}\n"
        f"  da_threshold: {da_label}\n"
        f"  btypes: {sorted(result['btype'].unique().to_list()) if result.height > 0 else []}\n"
        f"  traits: {result['trait'].n_unique() if result.height > 0 else 0}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# merge-allele-counts
# ══════════════════════════════════════════════════════════════════════════════


def cmd_merge_allele_counts(args):
    """Concatenate per-phenotype allele-count parquets into one file.

    Also strips the _int suffix from trait names to match the convention used
    by regenie_to_parquet.ipynb.
    """

    logger.info(f"Merging {len(args.input)} allele-count file(s) ...")
    ac_df = pl.concat([pl.read_parquet(f) for f in args.input])
    ac_df = ac_df.with_columns(trait=pl.col("trait").str.replace("_int", ""))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    ac_df.write_parquet(args.output)
    logger.info(
        f"Written → {args.output}\n"
        f"  allele_filters: {sorted(ac_df['allele_filter'].unique().to_list())}\n"
        f"  da_thresholds: {sorted(ac_df['da_threshold'].unique().to_list())}\n"
        f"  btypes: {sorted(ac_df['btype'].unique().to_list())}\n"
        f"  traits: {ac_df['trait'].n_unique()}"
    )


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════


def build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── vep ───────────────────────────────────────────────────────────────────
    p = sub.add_parser("vep", help="Score variants with a DeepRVAT model")
    p.add_argument(
        "--annotation-file",
        required=True,
        help="Path to annotations_fill_na.parquet for one batch",
    )
    p.add_argument(
        "--model-dir",
        required=True,
        help="Model directory. Either a full model dir (model_config.yaml + "
        "best_model.ckpt [+ anno_standardizing_factors.pkl]) or a bare training "
        "checkpoint dir such as hpopt_1_5's logs/{run_name}/, in which case the "
        "annotation set, scaling factors and architecture come from the checkpoint.",
    )
    p.add_argument(
        "--model-type",
        default="DeepSet",
        help="Model class in deeprvat.deeprvat.models_anngeno_gene_batch. Only used "
        "when there is no model_config.yaml to read `model.type` from "
        "(default: DeepSet)",
    )
    p.add_argument(
        "--wgs-training-dir",
        required=True,
        help="wgs_training/ directory (contains train_data_loader.py)",
    )
    p.add_argument(
        "--model-name",
        required=True,
        help="Name used for the score column in output parquet",
    )
    p.add_argument(
        "--output",
        required=True,
        help="Output parquet path (columns: id, {model_name})",
    )

    # ── burdens ───────────────────────────────────────────────────────────────
    p = sub.add_parser(
        "burdens", help="Aggregate per-variant scores to gene-level burdens"
    )
    p.add_argument(
        "--model-name",
        required=True,
        help="Model name; with --from-annotations this must be an annotation column",
    )
    p.add_argument(
        "--threshold-col",
        required=True,
        help="Annotation column used as frequency/count threshold",
    )
    p.add_argument(
        "--threshold-val",
        required=True,
        type=float,
        help="Maximum value for threshold-col (variants with col <= val are kept)",
    )
    p.add_argument(
        "--ag-file-base-dir",
        required=True,
        help="Base directory; batch sub-dirs live here",
    )
    p.add_argument(
        "--batches",
        required=True,
        nargs="+",
        help="Batch names (sub-directory names under ag-file-base-dir)",
    )
    p.add_argument(
        "--vep-scores-dir",
        default=None,
        help="Directory containing {batch}.parquet VEP score files "
        "(required unless --from-annotations is given)",
    )
    p.add_argument(
        "--from-annotations",
        action="store_true",
        help="Take the per-variant score from the '{model_name}' column of "
        "annotations_fill_na.parquet instead of a VEP score file. No model, "
        "checkpoint or `vep` step is needed.",
    )
    p.add_argument("--output", required=True, help="Output burden parquet path")
    p.add_argument(
        "--chunk-size",
        type=int,
        default=400,
        help="Genes per intermediate chunk file (default: 400)",
    )
    p.add_argument(
        "--variants-to-keep",
        default=None,
        help="Optional parquet with 'id' column to restrict variant set",
    )
    p.add_argument(
        "--regions-to-keep",
        default=None,
        help="Optional parquet with 'region' column to restrict to a gene subset",
    )

    # ── bgen ──────────────────────────────────────────────────────────────────
    p = sub.add_parser("bgen", help="Build BGEN pseudovariant file from burden parquet")
    p.add_argument("--burden-file", required=True)
    p.add_argument(
        "--model-name",
        required=True,
        help="Used for burden column ({model_name}_sum) and BGEN filename",
    )
    p.add_argument(
        "--threshold-str",
        required=True,
        help="e.g. ac_cohort_20 — used in BGEN filename",
    )
    p.add_argument("--output-bgen", required=True)
    p.add_argument("--output-sample", required=True)
    p.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="Genes per pivot chunk (default: 500)",
    )
    p.add_argument(
        "--n-workers",
        type=int,
        default=8,
        help="Parallel workers for pivot step (default: 8)",
    )
    p.add_argument(
        "--da-threshold",
        type=float,
        default=None,
        help="Samples with {model_name}_sum <= threshold are set to 0 before "
        "normalization (default: None, i.e. scores kept as-is)",
    )

    # ── allele-counts ─────────────────────────────────────────────────────────
    p = sub.add_parser(
        "allele-counts", help="Count carriers per (region, btype, trait)"
    )
    p.add_argument("--model-names", required=True, nargs="+")
    p.add_argument(
        "--ac-threshold-str",
        required=True,
        help="e.g. ac_cohort_20 — suffix of burden parquet filenames",
    )
    p.add_argument(
        "--burdens-base-dir",
        required=True,
        help="Base dir; burden files at {base}/{model_name}/burdens_{threshold}.parquet",
    )
    p.add_argument(
        "--sample-file",
        # required=True,
        help="Cohort sample list (FID IID or one ID per line)",
    )
    p.add_argument(
        "--pheno-file",
        required=True,
        help="Phenotype file in REGENIE format (FID IID trait1 ...)",
    )
    p.add_argument(
        "--quant",
        action="store_true",
        help="Treat traits as quantitative (all non-null = included)",
    )
    p.add_argument(
        "--trait-cols",
        nargs="+",
        default=None,
        help="Subset of trait columns to use (default: all after FID/IID)",
    )
    p.add_argument(
        "--da-threshold",
        type=float,
        default=None,
        help="Min {model_name}_sum to count a sample as a carrier (default: None, all non-null samples)",
    )
    p.add_argument(
        "--da-label",
        default=None,
        help="Value written into the da_threshold column, e.g. 'none' or '0.05'. "
        "Defaults to 'none' when --da-threshold is absent, else its value. Pass it "
        "explicitly when sweeping thresholds so the label matches the caller.",
    )
    p.add_argument("--output", required=True)

    # ── merge-allele-counts ───────────────────────────────────────────────────
    p = sub.add_parser(
        "merge-allele-counts", help="Merge per-phenotype allele-count parquets"
    )
    p.add_argument(
        "--input", required=True, nargs="+", help="Input allele-count parquet files"
    )
    p.add_argument(
        "--output", required=True, help="Output allele_count_by_trait.parquet path"
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    dispatch = {
        "vep": cmd_vep,
        "burdens": cmd_burdens,
        "bgen": cmd_bgen,
        "allele-counts": cmd_allele_counts,
        "merge-allele-counts": cmd_merge_allele_counts,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
