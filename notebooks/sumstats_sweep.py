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

    # 5. train allele-count window scan, same pinned val set (one job per window)
    sbatch --array=0-9 ac_bin_sweep.sbatch

Architecture sweep (`--arch-stage`), on the `production` feature set only. The
`dim9_l5` default was inherited from the WES stage-B sweep and never checked here.

    # stage 1: phi_hidden_dim x phi_layers
    python sumstats_sweep.py --create-sweep --arch-stage shape
    sbatch --array=0-7 sumstats_sweep.sbatch <sweep id> --sweep-name arch_sweep

    # stage 2: lr / weight decay / dropout / LayerNorm / skip / activation / no
    # per-gene loss normalization, one at a time on top of the shape stage 1 picked
    python sumstats_sweep.py --create-sweep --arch-stage regularization --base-shape dim16_l3
    sbatch --array=0-7 sumstats_sweep.sbatch <sweep id> --sweep-name arch_sweep

    # or sequentially, without wandb sweeps
    python sumstats_sweep.py --arch-stage shape
"""

import argparse
import copy
import logging
from pathlib import Path

import polars as pl
import torch
import wandb
import yaml

from deeprvat2_sumstats.sumstats_data import prepare_data_sumstats, train_mask
from deeprvat2_sumstats.train_wes_hyperopt import (
    prune_groups,
    save_standardize_dict,
    train_once,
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
    "alphagenome": ["alphagenome_avi"],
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
    "nmdetective": ["nmdetective_ai", "nmdetective_bplus"],
    "nmdetective_ai": ["nmdetective_ai"],
    "nmdetective_bplus": ["nmdetective_bplus"],
    # building block for replacing pangolin, not a candidate of its own
    "core_minus_pangolin": [f for f in _CORE if f != "pangolin_score"],
    # added to the config after the annotation sweep; kept out of its sets below so
    # `all` / `all_minimal` still mean what they meant there
    "shet": ["shet_log10_post_mean"],
}

# add-one-in on top of the baseline, plus loftee2 as a replacement for loftee_hc
BASELINE = ["core", "loftee_hc"]
HELPER_GROUPS = ["core_minus_pangolin", "shet"]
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
# configs/genebass_sumstats_deepset.yaml
FEATURE_GROUP_SETS["all_minimal"] = [
    g
    for g in FEATURE_GROUP_SETS["all"]
    if g not in ("alphagenome", "alphagenome_splicing", "cadd_raw")
]
# what configs/genebass_sumstats_deepset.yaml trains on now; the architecture sweep's set
FEATURE_GROUP_SETS["production"] = FEATURE_GROUP_SETS["all_minimal"] + ["shet"]

# --- architecture -----------------------------------------------------------
# Presets are merged into `model` before training (`apply_arch_preset`) and name the
# trial and its checkpoint dir, so every preset gets its own name.
ARCH_FEATURE_SET = "production"
SHAPES = {
    f"dim{d}_l{l}": {"config": {"phi_hidden_dim": d, "phi_layers": l}}
    for d in [4, 9, 16, 32, 64]
    for l in [1, 2, 3, 5, 8]
}
# one change at a time on top of a shape; the config's values are the reference
# (lr 1e-3, AdamW weight decay 0.01, no dropout, no LayerNorm, no skip, LeakyReLU)
REGULARIZATION = {
    "lr3e-4": {"optimizer": {"config": {"lr": 3e-4}}},
    "lr3e-3": {"optimizer": {"config": {"lr": 3e-3}}},
    "wd0": {"optimizer": {"config": {"weight_decay": 0.0}}},
    "wd0.1": {"optimizer": {"config": {"weight_decay": 0.1}}},
    "do0.1": {"dropout": 0.1},
    "do0.3": {"dropout": 0.3},
    "ln": {"use_batchnorm": True},  # LayerNorm, despite the key's name
    # only acts between layers of equal width, i.e. from phi layer 2 on
    "skip": {"use_skip_connection": True},
    "relu": {"activation": "ReLU"},
    "gelu": {"activation": "GELU"},
    "silu": {"activation": "SiLU"},
    # loss weighting w_k instead of w_k / W_j: genes count by their variant count.
    # Not read by the model; `run_trial` swaps the train mask, and in the model config
    # it ends up in the checkpoint's hparams.
    "nonorm": {"normalize_per_gene": False},
}
ARCH_PRESETS = dict(SHAPES)
ARCH_PRESETS |= {
    f"{shape}-{name}": {"config": {**SHAPES[shape]["config"], **change}}
    for shape in SHAPES
    for name, change in REGULARIZATION.items()
}
DEFAULT_BASE_SHAPE = "dim9_l5"  # the config's current architecture


def arch_stage_presets(stage, base_shape=DEFAULT_BASE_SHAPE):
    if stage == "shape":
        return list(SHAPES)
    if base_shape not in SHAPES:
        raise KeyError(f"Unknown base shape {base_shape}; choose from {list(SHAPES)}")
    return [base_shape] + [f"{base_shape}-{name}" for name in REGULARIZATION]


def run_trial(config, log_dir, batch_dict_all, **kwargs):
    """`run_trainer_sweep_local`, plus the one setting that lives in the data: the
    train mask's per-gene normalization. The batch is prepared once per process with
    the config's setting; a preset asking for the other one gets a rebuilt train mask
    (one extra [V, G] tensor for the duration of the trial)."""
    train_cfg = config["training"]["config"]
    with wandb.init(
        project=train_cfg["wandb_project"],
        entity=train_cfg["wandb_entity"],
        dir=str(log_dir),
        settings=wandb.Settings(_service_wait=300),
    ) as run:
        # a sweep's preset arrives via wandb.config, the sequential loop's in config
        preset = run.config.get("arch_preset", config.get("arch_preset"))
        prepared = config["sumstats"].get("normalize_per_gene", True)
        wanted = prepared
        if preset:
            wanted = ARCH_PRESETS[preset]["config"].get("normalize_per_gene", prepared)
        if wanted != prepared:
            train = batch_dict_all["train"]
            mask = train_mask(
                train["weight"], train["variant_gene_idx"], train["n_genes"], wanted
            )
            batch_dict_all = batch_dict_all | {"train": train | {"phenotype_mask": mask}}
        train_once(
            config=config,
            log_dir=log_dir,
            batch_dict_all=batch_dict_all,
            this_run=run,
            **kwargs,
        )


def load_config(
    config_path,
    max_epochs=None,
    min_epochs=None,
    gene_pval_threshold=None,
    val_genes_file=None,
    train_ac_range=None,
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
    if train_ac_range is not None:
        config["sumstats"]["train_variant_range"] = list(train_ac_range)
    return config


def create_sweep(config, sets=None, arch_presets=None, name=None):
    # a grid sweep cannot be extended once created, so sets added later go into a
    # sweep of their own
    unknown = [s for s in sets or [] if s not in FEATURE_GROUP_SETS]
    if unknown:
        raise KeyError(f"Unknown feature_group_sets: {unknown}")
    parameters = {
        "feature_group_set": {"values": sets or list(FEATURE_GROUP_SETS)},
        "repeat": {"values": REPEATS},
    }
    if arch_presets is not None:
        parameters["arch_preset"] = {"values": arch_presets}
    if name is None:
        name = "annotation_sweep" if sets is None else "annotation_sweep_extra"
    sweep = {
        "name": name,
        "method": "grid",
        "metric": {
            "name": "best_val_" + config["model"]["config"]["metrics"]["objective"],
            "goal": "maximize",
        },
        "parameters": parameters,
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
        arch_presets=ARCH_PRESETS,
        standardize_dict=standardize_dict,
        checkpoint_dir=None,  # -> <sweep_dir>/<run_name>/best_model.ckpt
        sweep_mode=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=REPO_DIR / "configs" / "genebass_sumstats_deepset.yaml")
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
        "--train-ac-range",
        type=int,
        nargs=2,
        metavar=("LO", "HI"),
        default=None,
        help="train genes on the variants with rounded AC_proxy in [LO, HI]; the val "
        "rows and the pLoF anchors stay AC <= variant_threshold. Needs "
        "--val-genes-file; trials are then named and stored under ac<LO>to<HI>",
    )
    parser.add_argument(
        "--sets",
        nargs="+",
        default=None,
        help="feature_group_sets for the sequential loop or a new sweep; default: all",
    )
    parser.add_argument(
        "--arch-stage",
        choices=["shape", "regularization"],
        default=None,
        help="architecture sweep on the production set instead of the annotation sweep",
    )
    parser.add_argument(
        "--base-shape",
        default=DEFAULT_BASE_SHAPE,
        help="shape the regularization stage varies around, e.g. dim16_l3",
    )
    parser.add_argument(
        "--sweep-name",
        default=None,
        help="subdir of --exp-dir; default: arch_sweep with --arch-stage, else "
        "annotation_sweep. Agents must get the same one (it is not in the sweep)",
    )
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
        args.train_ac_range,
    )
    sets = args.sets
    presets = [None]
    if args.arch_stage is not None:
        sets = sets or [ARCH_FEATURE_SET]
        presets = arch_stage_presets(args.arch_stage, args.base_shape)
    if args.create_sweep:
        if args.arch_stage is None:
            create_sweep(config, sets)
        else:
            name = f"arch_sweep_{args.arch_stage}"
            if args.arch_stage == "regularization":
                name += f"_{args.base_shape}"
            create_sweep(config, sets, arch_presets=presets, name=name)
        return

    sweep_name = args.sweep_name or (
        "annotation_sweep" if args.arch_stage is None else "arch_sweep"
    )
    sweep_dir = args.exp_dir / sweep_name
    # the train set (and so the annotation scaling) differs per threshold / AC range
    tags = []
    if args.gene_pval_threshold is not None:
        tags.append(f"pval{args.gene_pval_threshold:g}")
    if args.train_ac_range is not None:
        tags.append("ac{}to{}".format(*args.train_ac_range))
    tag = "_".join(tags) or None
    if tag is not None:
        sweep_dir = sweep_dir / tag
    sweep_dir.mkdir(parents=True, exist_ok=True)
    trial_kwargs = prepare(config, sweep_dir)
    if args.prepare_only:
        return

    if args.sweep_id is not None:
        # the sweep's feature_group_set / arch_preset / repeat arrive via wandb.config
        # and are merged into the config by train_once
        wandb.agent(
            args.sweep_id,
            lambda: run_trial(config, sweep_dir, **trial_kwargs),
            count=args.count,
        )
        return

    for set_name in sets or FEATURE_GROUP_SETS:
        for preset in presets:
            for rep in REPEATS:
                cfg = copy.deepcopy(config)
                cfg["feature_group_set"] = set_name  # takes precedence over rare_variant_annotations
                cfg["repeat"] = rep  # seed = base_seed + rep index
                if preset is not None:
                    cfg["arch_preset"] = preset  # names the trial <set>-<preset>-<rep>
                if tag is not None:
                    # otherwise all thresholds would share the name <set>-dim9_l5-<rep>
                    parts = [tag, set_name, preset, rep]
                    cfg["run_name"] = "-".join(p for p in parts if p is not None)
                run_trial(config=cfg, log_dir=sweep_dir, **trial_kwargs)


if __name__ == "__main__":
    main()
