"""Synthetic summary-statistic table shaped like the Genebass extract.

Nothing here reads real data: the tests must run anywhere, including CI.
"""

import copy

import numpy as np
import polars as pl
import pytest

ANNOTATIONS = ["am_pathogenicity", "loftee_hc", "cadd_raw"]

MODEL_CONFIG = {
    "activation": "LeakyReLU",
    "dropout": 0.0,
    "metrics": {
        "all": {"MAE": {}, "MSE": {}},
        "loss": "MSE",
        "objective": "avg_abs_correlation",
        "objective_mode": "max",
    },
    "optimizer": {"config": {"lr": 0.001}, "type": "AdamW"},
    "phi_hidden_dim": 4,
    "phi_layers": 2,
    "pool": "sum",
    "use_batchnorm": False,
    "use_sigmoid": False,
    "use_skip_connection": False,
}


def _sumstats_table(n_genes=24, n_traits=3, variants_per_gene=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for g in range(n_genes):
        trait = f"trait_{g % n_traits}"
        # every variant of a gene appears under two traits, as in the real table
        for t in {trait, f"trait_{(g + 1) % n_traits}"}:
            plof_effect = rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)
            # gene-level, so constant within (gene, trait) as in Genebass
            pval_fdr = float(rng.uniform(0, 0.05))
            for v in range(variants_per_gene):
                loftee = int(v < 5)
                am = rng.uniform()
                ac = float(rng.integers(1, 3))
                se = 1.0 / np.sqrt(ac)
                beta = plof_effect * (loftee + 0.5 * am) + rng.normal(scale=0.1)
                rows.append(
                    {
                        "id": g * 1000 + v,
                        "region": f"ENSG{g:05d}",
                        "phenotype": t,
                        "mean_pheno_value": beta,
                        "SE": se,
                        "AC_proxy": ac,
                        "pval_fdr": pval_fdr,
                        "is_cross_gene_beta": False,
                        "am_pathogenicity": am,
                        "loftee_hc": loftee,
                        "cadd_raw": float(rng.normal(20, 5)),
                    }
                )
    return pl.DataFrame(rows)


@pytest.fixture
def sumstats_config(tmp_path):
    """Config in the shape ``implement_sumstat_training.ipynb`` builds (CONFIG)."""
    table = _sumstats_table()
    # the loader joins the effects with the annotations on (id, region)
    table.drop(ANNOTATIONS).write_parquet(tmp_path / "sumstats.parquet")
    table.select("id", "region", *ANNOTATIONS).unique().write_parquet(
        tmp_path / "annotations.parquet"
    )
    return {
        "sumstats_file": str(tmp_path / "sumstats.parquet"),
        "annotation_file": str(tmp_path / "annotations.parquet"),
        "standardize_annotations": True,
        "rare_variant_annotations_all": list(ANNOTATIONS),
        "rare_variant_annotations": list(ANNOTATIONS),
        "sumstats": {
            "target_col": "mean_pheno_value",
            "se_col": "SE",
            "plof_col": "loftee_hc",
            "variant_threshold_col": "AC_proxy",
            "variant_threshold": 2,
            "pheno_col": "phenotype",
            "gene_pval_col": "pval_fdr",
            "gene_pval_threshold": 0.05,
            "standardize_targets_per_trait": True,
            "min_plof_variants": 3,
            "min_abs_beta1": 0.02,
            "min_variants_per_gene": 10,
            "genes_to_exclude": [],
        },
        "model": {
            "config": copy.deepcopy(MODEL_CONFIG),
            "kwargs": {"phi_only": True},
            "type": "DeepSet",
        },
        "training": {
            "pl_trainer": {
                "accelerator": "cpu",
                "devices": 1,
                "max_epochs": 2,
                "min_epochs": 1,
                "precision": "32-true",
                "enable_progress_bar": False,
            },
        },
    }
