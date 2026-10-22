"""A synthetic training table shaped like the one scripts/build_training_table.py writes, and a small
PERLoF config to train on it.

Nothing here reads real data: the tests must run anywhere, including CI.
"""

import copy

import numpy as np
import polars as pl
import pytest
import torch

# the model's annotations, in the table's order: two monotone scores with NA flags, one without,
# a context feature, and the consequence flags
ANNOTATIONS = [
    "am_pathogenicity",
    "am_pathogenicity_is_na",
    "cadd_raw",
    "gpn_score",
    "gpn_score_is_na",
    "relative_cds_position",
    "consequence_missense_variant",
    "consequence_stop_gained",
    "consequence_synonymous_variant",
    "loftee_hc",
]
MONO = ["am_pathogenicity", "cadd_raw", "gpn_score"]
# the annotation pipeline's fill values of the flagged scores
FILL_VALUES = {"am_pathogenicity": 0.0, "gpn_score": -1.41}
SCORE_SIGNS = {"am_pathogenicity": 1.0, "cadd_raw": -1.0, "gpn_score": 1.0}
N_FOLDS = 3

# PerlofModel's arguments, as the config's `model` (configs/genebass_sumstats.yaml), at a small size
MODEL_CONFIG = {
    "consequence_columns": ["consequence_", "loftee_"],
    "score_columns": MONO,
    "context_columns": ["relative_cds_position"],
    "score_clamp": [0.0, float("inf")],
    "score_hidden": [8],
    "score_activation": "tanh",
    "score_dim": 4,
    "ctx_hidden": [8, 8],
    "ctx_dropout": 0.2,
    "head_hidden": [8, 8],
    "head_activation": ["tanh", "mono_gelu"],
    "mono_dropout": 0.2,
    "free_skip": {"hidden": [8], "l2": 10.0},
    "beta1_free": True,
    "beta1_warmup_epochs": 1,
    "anchor_penalty": 1.0,
    "optimizer": {"lr": 0.001, "lr_decay": 1.0, "lr_decay_every": 1000, "weight_decay": 0.01},
}

TRAINING_CONFIG = {
    "gene_batch_size": 4,
    "ema_decay": 0.9,
    "checkpoint": {"start_epoch": 1},
    "early_stopping": {"start_epoch": 1, "patience": 50, "min_delta": 1.0e-07, "mode": "max"},
    "pl_trainer": {
        "accelerator": "cpu",
        "devices": 1,
        "max_epochs": 3,
        "min_epochs": 2,
        "precision": "32-true",
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "log_every_n_steps": 1,
    },
}


def random_annotations(V=300, seed=0):
    """[V, len(ANNOTATIONS)]: random scores, NA flags set for 30% of the variants (the score then at
    its fill value), each variant missense, stop_gained (LOFTEE HC) or synonymous."""
    g = torch.Generator().manual_seed(seed)
    x = 2 * torch.randn(V, len(ANNOTATIONS), generator=g)
    for i, a in enumerate(ANNOTATIONS):
        if a.endswith("_is_na"):
            x[:, i] = (torch.rand(V, generator=g) < 0.3).float()
            # the annotation pipeline's fill value where the flag is set
            base = ANNOTATIONS.index(a.removesuffix("_is_na"))
            x[x[:, i] == 1, base] = FILL_VALUES[ANNOTATIONS[base]]
    kind = torch.randint(3, (V,), generator=g)
    for k, c in enumerate(["consequence_missense_variant", "consequence_stop_gained", "consequence_synonymous_variant"]):
        x[:, ANNOTATIONS.index(c)] = (kind == k).float()
    x[:, ANNOTATIONS.index("loftee_hc")] = (kind == 1).float()
    return x


def training_table(n_genes=24, n_traits=3, variants_per_unit=30, seed=0) -> pl.DataFrame:
    """One row per (variant, unit), the columns of the real table (`TABLE_COLUMNS`, then
    `ANNOTATIONS`). Every third gene has two units (two traits, as the per-mask units); a unit's
    variants are its gene's, so the two units of a gene share their variant ids."""
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_genes):
        region = f"ENSG{g:05d}"
        x = random_annotations(variants_per_unit, seed=seed + g).numpy()
        traits = [f"trait_{g % n_traits}"] + ([f"trait_{(g + 1) % n_traits}"] if g % 3 == 0 else [])
        for trait in traits:
            plof_effect = rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)
            pvalue = float(rng.uniform(1e-12, 1e-7))
            am, hc = x[:, ANNOTATIONS.index("am_pathogenicity")], x[:, ANNOTATIONS.index("loftee_hc")]
            se = 1.0 / np.sqrt(rng.integers(1, 3, variants_per_unit))
            beta = plof_effect * (hc + 0.3 * np.tanh(am)) + rng.normal(scale=0.1, size=variants_per_unit) * se
            w = 1.0 / se**2
            beta1 = float((w * beta)[hc == 1].sum() / w[hc == 1].sum())
            for v in range(variants_per_unit):
                rows.append(
                    {
                        "id": g * 1000 + v,
                        "region": region,
                        "unit": f"{region}|{trait}",
                        "phenotype": trait,
                        "Pvalue": pvalue,
                        "beta": float(beta[v]),
                        "SE": float(se[v]),
                        "w": float(w[v]),
                        "beta1": beta1,
                        "fold": g % N_FOLDS,
                        **{a: float(x[v, i]) for i, a in enumerate(ANNOTATIONS)},
                    }
                )
    return pl.DataFrame(rows).with_columns(pl.col("fold").cast(pl.Int32))


@pytest.fixture
def table_path(tmp_path):
    path = tmp_path / "training_table.parquet"
    training_table().write_parquet(path)
    return path


@pytest.fixture
def config(table_path):
    """A config in the shape of configs/genebass_sumstats.yaml, on the synthetic table."""
    return {
        "seed": 1000,
        "training_table": str(table_path),
        "model": copy.deepcopy(MODEL_CONFIG),
        "training": copy.deepcopy(TRAINING_CONFIG),
    }
