"""sumstats.traits_per_gene: per_mask -- a gene enters once per burden mask (its most significant trait for
that mask), each gene-trait pair a training unit of its own, while folds, the val split and the scoring stay
by gene, so that no model is evaluated on a gene it has trained on under another trait."""
import importlib.util
from pathlib import Path

import polars as pl
import pytest

from deeprvat2_sumstats.sumstats_data import (
    assign_gene_folds,
    drop_heldout,
    load_sumstats_table,
    split_train_val_genes,
)

from conftest import ANNOTATIONS


def _crossfit():
    spec = importlib.util.spec_from_file_location(
        "sumstats_crossfit", Path(__file__).parents[1] / "notebooks" / "sumstats_crossfit.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def per_mask_config(sumstats_config, tmp_path):
    """Even genes: pLoF finds trait_{g%3}, missense trait_{(g+1)%3} (two units); odd genes below 12: both
    masks find trait_{g%3} (one unit); odd genes from 12: no mask (one unit, the most significant trait)."""
    rows = []
    for g in range(24):
        region, t1, t2 = f"ENSG{g:05d}", f"trait_{g % 3}", f"trait_{(g + 1) % 3}"
        if g % 2 == 0:
            rows += [(region, t1, "pLoF", 1e-9), (region, t2, "missense|LC", 1e-9), (region, t2, "pLoF", 0.5)]
        elif g < 12:
            rows += [(region, t1, "pLoF", 1e-9), (region, t1, "missense|LC", 1e-8)]
        else:
            rows += [(region, t1, "pLoF", 0.5)]
    pl.DataFrame(rows, schema=["region", "phenocode", "annotation", "Pvalue_Burden"], orient="row") \
        .write_parquet(tmp_path / "mask_pairs.parquet")
    # one annotation row per variant, as in the real annotation file (the shared fixture has one per trait)
    anno = pl.read_parquet(sumstats_config["annotation_file"]).unique(["id", "region"], keep="first").sort("id")
    anno.write_parquet(sumstats_config["annotation_file"])
    kw = sumstats_config["sumstats"]
    kw.update(traits_per_gene="per_mask", mask_pairs_file=str(tmp_path / "mask_pairs.parquet"),
              masks=["pLoF", "missense|LC"])
    kw["gene_pval_threshold"] = 1.0  # every candidate pair; the masks use the same threshold
    kw["min_abs_beta1"] = 0.0
    return sumstats_config


def test_units_and_fallback(per_mask_config):
    df, _ = load_sumstats_table(per_mask_config, ANNOTATIONS)
    units = df.select("gene_id", "base_gene", "phenotype").unique()
    per_gene = dict(units.group_by("base_gene").agg(pl.col("phenotype").sort()).iter_rows())
    for g in range(24):
        traits = per_gene[f"ENSG{g:05d}"]
        if g % 2 == 0:
            assert traits == sorted({f"trait_{g % 3}", f"trait_{(g + 1) % 3}"}), g
        else:
            assert len(traits) == 1, g
    # a unit's rows are its trait's rows of its gene; the anchor is per unit
    assert df.select("gene_id", "phenotype").unique()["gene_id"].is_unique().all()
    assert df.group_by("gene_id").agg(pl.col("beta1").n_unique())["beta1"].max() == 1


def test_units_to_exclude(per_mask_config):
    per_mask_config["sumstats"]["units_to_exclude"] = ["ENSG00000|trait_1"]
    df, _ = load_sumstats_table(per_mask_config, ANNOTATIONS)
    assert set(df.filter(pl.col("base_gene") == "ENSG00000")["gene_id"]) == {"ENSG00000|trait_0"}


def test_all_traits_per_gene(sumstats_config):
    """traits_per_gene: all -- every trait of a gene that passes the gene threshold is a unit of its own."""
    one, _ = load_sumstats_table(sumstats_config, ANNOTATIONS)
    sumstats_config["sumstats"].update(traits_per_gene="all", gene_pval_threshold=1.0, min_abs_beta1=0.0)
    df, _ = load_sumstats_table(sumstats_config, ANNOTATIONS)
    units = df.select("gene_id", "base_gene", "phenotype").unique()
    assert (units["gene_id"] == units["base_gene"] + "|" + units["phenotype"].cast(pl.String)).all()
    assert units.group_by("base_gene").len()["len"].max() > 1
    assert set(units["base_gene"]) >= set(one["gene_id"])
    assert df.group_by("gene_id").agg(pl.col("beta1").n_unique())["beta1"].max() == 1


def test_default_is_one_trait_per_gene(sumstats_config):
    df, _ = load_sumstats_table(sumstats_config, ANNOTATIONS)
    assert "base_gene" not in df.columns
    assert df.select("gene_id", "phenotype").unique()["gene_id"].is_unique().all()


def test_folds_and_val_split_keep_a_gene_together(per_mask_config):
    df, _ = load_sumstats_table(per_mask_config, ANNOTATIONS)
    folds = assign_gene_folds(df, 5)
    assert folds["gene_id"].is_unique().all()
    assert set(folds["gene_id"]) == set(df["gene_id"])
    assert folds.group_by("base_gene").agg(pl.col("fold").n_unique())["fold"].max() == 1
    assert folds["fold"].n_unique() == 5
    split = split_train_val_genes(df, per_mask_config, 0.3)
    base = dict(df.select("gene_id", "base_gene").unique().iter_rows())
    assert not {base[u] for u in split["train"]} & {base[u] for u in split["val"]}
    assert set(split["train"]) | set(split["val"]) == set(df["gene_id"])


def test_held_out_gene_is_scored_by_a_model_that_saw_none_of_its_units(per_mask_config):
    cf = _crossfit()
    df, _ = load_sumstats_table(per_mask_config, ANNOTATIONS)
    folds = assign_gene_folds(df, 5)
    # every row of a held-out gene, under any trait, is gone from its fold's training table
    for k in range(5):
        test_units = folds.filter(pl.col("fold") == k)["gene_id"].to_list()
        rest = drop_heldout(df, test_units)
        held_genes = set(folds.filter(pl.col("fold") == k)["base_gene"])
        assert not set(rest["base_gene"]) & held_genes
    # annotation-file keys use the gene: training rows and other variants of a training gene go to its fold
    two_unit_gene = df.group_by("base_gene").agg(pl.col("gene_id").n_unique()).filter(pl.col("gene_id") == 2)["base_gene"][0]
    fold = folds.filter(pl.col("base_gene") == two_unit_gene)["fold"][0]
    ids = df.filter(pl.col("base_gene") == two_unit_gene)["id"].unique().to_list()
    keys = pl.DataFrame({"id": [*ids, 10**9], "region": [two_unit_gene] * (len(ids) + 1)},
                        schema={"id": df.schema["id"], "region": pl.String})
    routed = cf.route(keys, df, folds)
    assert routed.height == keys.height
    assert (routed["model"] == f"fold{fold}").all()
    assert routed.filter(pl.col("id") != 10**9)["is_training_row"].all()


def test_crossfit_end_to_end_with_gene_trait_units(per_mask_config, tmp_path, monkeypatch):
    """Train every fold model and the full one, score: training scores keyed by gene (unit kept), every
    training variant's held-out score from the fold of its gene, the annotation file scored by gene."""
    cf = _crossfit()
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # as the crossfit jobs
    per_mask_config["training"]["pl_trainer"].update(max_epochs=1, min_epochs=1)
    per_mask_config["training"]["config"] = {"wandb_project": "test", "wandb_entity": "test"}
    out = tmp_path / "exp"
    out.mkdir()
    n_folds = 3
    for name in cf.model_names(n_folds):
        cf.train(per_mask_config, out, name, n_folds)
    cf.score(per_mask_config, out, n_folds)
    tv = pl.read_parquet(out / "training_variant_scores.parquet")
    assert {"region", "unit"} <= set(tv.columns)
    assert (tv["unit"].str.split("|").list.first() == tv["region"]).all()
    assert tv["heldout_score"].null_count() == 0
    folds = pl.read_parquet(out / "gene_folds.parquet")
    gene_fold = dict(folds.select("base_gene", "fold").unique().iter_rows())
    assert (tv["heldout_model"] == tv["region"].replace_strict(gene_fold).map_elements(lambda k: f"fold{k}", return_dtype=pl.String)).all()
    scores = pl.read_parquet(out / "variant_scores.parquet")
    trained = scores.filter(pl.col("region").is_in(list(gene_fold)))
    assert (trained["model"] == trained["region"].replace_strict(gene_fold).map_elements(lambda k: f"fold{k}", return_dtype=pl.String)).all()
