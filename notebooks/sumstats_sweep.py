"""Annotation sweep for the summary-statistic model.

Every trial trains on one `feature_group_set` (add-one-in on top of a baseline), with
the NA flags always attached to their features (see `with_na_flags`). The data is
prepared once per process over the superset of all groups; each trial slices its
columns out of it, so all trials see the same variants, genes and scaling.

Three ways to run it:

    # 1. create the wandb sweep once; prints the sweep id
    python sumstats_sweep.py --create-sweep

    # 2. one agent per GPU, each pulling grid points until the sweep is exhausted
    python sumstats_sweep.py --sweep-id deeprvat2/deeprvat_sumstats/<id>
    sbatch --array=0-7 sumstats_sweep.sbatch deeprvat2/deeprvat_sumstats/<id>

    # 3. no wandb sweep: every grid point sequentially in this process
    python sumstats_sweep.py

    # 4. gene p-value threshold scan on a pinned val set (one job per threshold)
    python sumstats_sweep.py --prepare-only --sweep-name val_reference   # writes val_genes.txt
    sbatch --array=0-5 pval_threshold_sweep.sbatch
"""

import argparse
import copy
import logging
from pathlib import Path

import polars as pl
import torch
import wandb
import yaml

from deeprvat2_sumstats.sumstats_data import prepare_data_sumstats
from deeprvat2_sumstats.train_wes_hyperopt import (
    prune_groups,
    run_trainer_sweep_local,
    save_standardize_dict,
    with_na_flags,
)

REPO_DIR = Path(__file__).resolve().parent.parent  # notebooks/ lives in the repo root
EXP_DIR = Path(
    "${PERLOF_DATA}/project/deeprvat_wgs/deeprvat2_sumstats/experiments/sumstats_run_2_sig_single_trait"
)
SEED_GENE_VAL_FRAC = 0.3
REPEATS = ["rep0", "rep1", "rep2"]

logger = logging.getLogger("sumstats_sweep")
torch.set_float32_matmul_precision("medium")

# current config set, minus loftee_hc (a group of its own so it can be swapped out)
_CORE = [
    "am_pathogenicity",
    "consequence_frameshift_variant", "consequence_inframe_deletion",
    "consequence_inframe_insertion", "consequence_missense_variant",
    "consequence_protein_altering_variant", "consequence_splice_acceptor_variant",
    "consequence_splice_donor_variant", "consequence_splice_region_variant",
    "consequence_start_lost", "consequence_stop_gained", "consequence_stop_lost",
    "pangolin_score",
    "relative_cds_position", "variant_length",
]

# Bare features only: the NA flags are appended automatically.
FEATURE_GROUPS = {
    "core": _CORE,
    "loftee_hc": ["loftee_hc"],
    "loftee_lc": ["loftee_lc"],
    "loftee2_relaxed": ["loftee2_relaxed"],
    "loftee2_strict": ["loftee2_strict"],
    "next_in_frame": ["next_in_frame_relative"],
    "gpn": ["gpn_score"],
    "gpn_star_v100": ["gpn-star-hg38-v100-200m"],
    "gpn_star_p243": ["gpn-star-hg38-p243-200m"],
    "gpn_star_m447": ["gpn-star-hg38-m447-200m"],
    "alphagenome": ["alphagenome_avi", "alphagenome_splicing"],
    "blosum62": ["blosum62"],
    "indel": ["is_indel", "is_insertion", "is_deletion"],
    "domains": ["ted_domain", "low_complexity_domain"],
    "absplice2": ["absplice2_max"],
    "cpt1_llr": ["cpt1_llr"],
    "cadd_raw": ["cadd_raw"],
    "extra_consequences": [
        "consequence_coding_sequence_variant", "consequence_intron_variant",
        "consequence_splice_donor_region_variant", "consequence_start_retained_variant",
        "consequence_stop_retained_variant", "consequence_synonymous_variant",
    ],
    "alphagenome_splicing": ["alphagenome_splicing"],
    # building block for replacing pangolin, not a candidate of its own
    "core_minus_pangolin": [f for f in _CORE if f != "pangolin_score"],
}

# add-one-in on top of the baseline, plus loftee2 as a replacement for loftee_hc
BASELINE = ["core", "loftee_hc"]
HELPER_GROUPS = ["core_minus_pangolin"]
FEATURE_GROUP_SETS = {"baseline": BASELINE}
FEATURE_GROUP_SETS |= {
    f"plus_{g}": BASELINE + [g]
    for g in FEATURE_GROUPS
    if g not in BASELINE and g not in HELPER_GROUPS
}
FEATURE_GROUP_SETS["swap_pangolin_for_alphagenome_splicing"] = [
    "core_minus_pangolin", "loftee_hc", "alphagenome_splicing"
]
FEATURE_GROUP_SETS |= {
    f"swap_hc_for_{g}": ["core", g] for g in ["loftee2_relaxed", "loftee2_strict"]
}
FEATURE_GROUP_SETS["swap_hc_for_loftee2_both"] = ["core", "loftee2_relaxed", "loftee2_strict"]
FEATURE_GROUP_SETS["all"] = [g for g in FEATURE_GROUPS if g not in HELPER_GROUPS]

# `all` minus AlphaGenome (avi and splicing) and CADD: the list in
# configs/genebass_sumstats.yaml
FEATURE_GROUP_SETS["all_minimal"] = [
    g
    for g in FEATURE_GROUP_SETS["all"]
    if g not in ("alphagenome", "alphagenome_splicing", "cadd_raw")
]


def load_config(
    config_path,
    max_epochs=None,
    min_epochs=None,
    gene_pval_threshold=None,
    val_genes_file=None,
):
    with open(config_path, "rb") as f:
        config = yaml.safe_load(f)
    # a fixed run_name would give every trial the same name and checkpoint dir;
    # without it train_once names trials <set>-dim9_l5-<rep>
    config.pop("run_name", None)
    trainer = config["training"]["pl_trainer"]
    if max_epochs is not None:
        trainer["max_epochs"] = max_epochs
    if min_epochs is not None:
        trainer["min_epochs"] = min_epochs
    if gene_pval_threshold is not None:
        config["sumstats"]["gene_pval_threshold"] = gene_pval_threshold
    if val_genes_file is not None:
        config["sumstats"]["val_genes_file"] = str(val_genes_file)
    return config


def create_sweep(config, sets=None):
    # a grid sweep cannot be extended once created, so sets added later go into a
    # sweep of their own
    unknown = [s for s in sets or [] if s not in FEATURE_GROUP_SETS]
    if unknown:
        raise KeyError(f"Unknown feature_group_sets: {unknown}")
    sweep = {
        "name": "annotation_sweep" if sets is None else "annotation_sweep_extra",
        "method": "grid",
        "metric": {
            "name": "best_val_" + config["model"]["config"]["metrics"]["objective"],
            "goal": "maximize",
        },
        "parameters": {
            "feature_group_set": {"values": sets or list(FEATURE_GROUP_SETS)},
            "repeat": {"values": REPEATS},
        },
    }
    train_cfg = config["training"]["config"]
    sweep_id = wandb.sweep(
        sweep, project=train_cfg["wandb_project"], entity=train_cfg["wandb_entity"]
    )
    print(f"{train_cfg['wandb_entity']}/{train_cfg['wandb_project']}/{sweep_id}")


def check_val_genes(val_genes, sweep_dir):
    """Every agent prepares its own data: make sure they all got the same split."""
    path = sweep_dir / "val_genes.txt"
    if not path.exists():
        path.write_text("\n".join(val_genes) + "\n")
        return
    expected = path.read_text().split()
    if expected != val_genes:
        raise ValueError(
            f"Val genes differ from {path}: the data prep or config changed since the "
            "sweep started"
        )


def prepare(config, sweep_dir):
    # schema only, no data read
    available = set(pl.scan_parquet(config["annotation_file"]).collect_schema().names())
    # raises if a column is missing from the annotation parquet
    groups, _ = prune_groups(FEATURE_GROUPS, available, allow_missing=False)

    # superset = every group feature + its NA flag (loftee2_is_na included once)
    anno_superset = with_na_flags(
        list(dict.fromkeys(f for fs in groups.values() for f in fs)), available
    )
    logger.info("Annotation superset (%d): %s", len(anno_superset), anno_superset)

    batch_dict, betas, standardize_dict, _, _ = prepare_data_sumstats(
        config, anno_superset, seed_gene_val_frac=SEED_GENE_VAL_FRAC
    )
    check_val_genes(batch_dict["val"]["genes"], sweep_dir)
    save_standardize_dict(standardize_dict, sweep_dir)
    return dict(
        batch_dict_all=batch_dict,
        betas=betas,
        anno_cols_all=anno_superset,
        feature_groups=groups,
        feature_group_sets=FEATURE_GROUP_SETS,
        arch_presets=None,
        standardize_dict=standardize_dict,
        checkpoint_dir=None,  # -> <sweep_dir>/<run_name>/best_model.ckpt
        sweep_mode=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=REPO_DIR / "configs" / "genebass_sumstats.yaml")
    parser.add_argument("--exp-dir", type=Path, default=EXP_DIR)
    parser.add_argument("--create-sweep", action="store_true")
    parser.add_argument("--sweep-id", default=None, help="entity/project/sweep_id")
    parser.add_argument(
        "--count", type=int, default=None, help="trials per agent; default: until done"
    )
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--min-epochs", type=int, default=None)
    parser.add_argument(
        "--gene-pval-threshold",
        type=float,
        default=None,
        help="overrides sumstats.gene_pval_threshold; trials are then named and "
        "stored under pval<threshold>",
    )
    parser.add_argument(
        "--val-genes-file",
        type=Path,
        default=None,
        help="pin the val genes to this list (one gene per line) instead of the "
        "rank-based split",
    )
    parser.add_argument(
        "--sets",
        nargs="+",
        default=None,
        help="feature_group_sets for the sequential loop or a new sweep; default: all",
    )
    parser.add_argument("--sweep-name", default="annotation_sweep")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="prepare the data, write <sweep dir>/val_genes.txt, and exit",
    )
    args = parser.parse_args()

    config = load_config(
        args.config,
        args.max_epochs,
        args.min_epochs,
        args.gene_pval_threshold,
        args.val_genes_file,
    )
    if args.create_sweep:
        create_sweep(config, args.sets)
        return

    sweep_dir = args.exp_dir / args.sweep_name
    tag = None
    if args.gene_pval_threshold is not None:
        # the train set (and so the annotation scaling) differs per threshold
        tag = f"pval{args.gene_pval_threshold:g}"
        sweep_dir = sweep_dir / tag
    sweep_dir.mkdir(parents=True, exist_ok=True)
    trial_kwargs = prepare(config, sweep_dir)
    if args.prepare_only:
        return

    if args.sweep_id is not None:
        # the sweep's feature_group_set / repeat arrive via wandb.config and are
        # merged into the config by train_once
        wandb.agent(
            args.sweep_id,
            lambda: run_trainer_sweep_local(config, sweep_dir, **trial_kwargs),
            count=args.count,
        )
        return

    for set_name in args.sets or FEATURE_GROUP_SETS:
        for rep in REPEATS:
            cfg = copy.deepcopy(config)
            cfg["feature_group_set"] = set_name  # takes precedence over rare_variant_annotations
            cfg["repeat"] = rep  # seed = base_seed + rep index
            if tag is not None:
                # otherwise all thresholds would share the name <set>-dim9_l5-<rep>
                cfg["run_name"] = f"{tag}-{set_name}-{rep}"
            run_trainer_sweep_local(config=cfg, log_dir=sweep_dir, **trial_kwargs)


if __name__ == "__main__":
    main()
