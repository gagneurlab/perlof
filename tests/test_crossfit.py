"""The training table (scripts/build_training_table.py: gene-trait units per burden mask, the pLoF
anchors, the folds) and the cross-fitted models (scripts/sumstats_crossfit.py: train, score the
training variants held out, route and score new variants, the ensemble mean)."""

import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from perlof.scoring import cmd_vep

from conftest import ANNOTATIONS, MODEL_CONFIG, N_FOLDS, TRAINING_CONFIG, random_annotations, training_table

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build_training_table = _load("build_training_table")
crossfit = _load("sumstats_crossfit")


# --- the training table ------------------------------------------------------------------------
N_GENES, PER_GENE = 12, 20


@pytest.fixture
def recipe(tmp_path):
    """Raw inputs in the shape of the Genebass extract. Gene g has 20 variants (4 LOFTEE HC) under each
    of 3 traits, with the most significant burden P for trait g % 3. Mask pairs: even genes are
    significant for pLoF with trait g % 3 and for missense with trait (g + 1) % 3, odd genes for no
    mask. Gene 11 has only 2 LOFTEE HC variants (no anchor); every 4th variant has AC 2."""
    rng = np.random.default_rng(0)
    sumstats, annotations = [], []
    for g in range(N_GENES):
        region = f"ENSG{g:05d}"
        x = random_annotations(PER_GENE, seed=g).numpy()
        hc = x[:, ANNOTATIONS.index("loftee_hc")]
        hc[:] = 0
        hc[: 2 if g == 11 else 4] = 1
        for v in range(PER_GENE):
            annotations.append({"id": g * 100 + v, "region": region, **{a: float(x[v, i]) for i, a in enumerate(ANNOTATIONS)}})
        for t in range(3):
            effect = rng.uniform(0.5, 1.0)
            for v in range(PER_GENE):
                ac = 2.0 if v % 4 == 3 else 1.0
                sumstats.append({
                    "id": g * 100 + v, "region": region, "phenocode": f"trait_{t}",
                    "mean_pheno_value": float(effect * hc[v] + rng.normal(scale=0.2)), "SE": float(1.5 / np.sqrt(ac)),
                    "AC_proxy": ac, "Pvalue_Burden": 1e-12 if t == g % 3 else 1e-8,
                })
    pairs = []
    for g in range(0, N_GENES, 2):
        pairs += [(f"ENSG{g:05d}", f"trait_{g % 3}", "pLoF", 1e-9), (f"ENSG{g:05d}", f"trait_{(g + 1) % 3}", "missense|LC", 1e-9)]
    pl.DataFrame(sumstats).write_parquet(tmp_path / "sumstats.parquet")
    pl.DataFrame(annotations).write_parquet(tmp_path / "annotations.parquet")
    pl.DataFrame(pairs, schema=["region", "phenocode", "annotation", "Pvalue_Burden"], orient="row").write_parquet(
        tmp_path / "pairs.parquet"
    )
    return {
        "sumstats_file": str(tmp_path / "sumstats.parquet"), "annotation_file": str(tmp_path / "annotations.parquet"),
        "mask_pairs_file": str(tmp_path / "pairs.parquet"), "masks": ["pLoF", "missense|LC"],
        "gene_pval_threshold": 1e-6, "max_allele_count": 1, "min_plof_variants": 3, "min_abs_beta1": 0.0,
        "min_variants_per_gene": 10, "n_folds": 3, "annotations": list(ANNOTATIONS),
        "units_to_exclude": ["ENSG00002|trait_0"],
    }


def test_training_table(recipe):
    df = build_training_table.build(recipe)
    assert df.columns == ["id", "region", "unit", "phenotype", "Pvalue", "beta", "SE", "w", "beta1", "fold", *ANNOTATIONS]
    units = dict(df.group_by("region").agg(pl.col("unit").unique().sort()).iter_rows())
    for g in range(N_GENES):
        region = f"ENSG{g:05d}"
        if g == 11:  # no anchor
            assert region not in units
        elif g == 2:  # its missense unit is excluded
            assert units[region] == [f"{region}|trait_2"]
        elif g % 2 == 0:  # one unit per mask
            assert units[region] == sorted([f"{region}|trait_{g % 3}", f"{region}|trait_{(g + 1) % 3}"])
        else:  # no mask: the most significant trait
            assert units[region] == [f"{region}|trait_{g % 3}"]
    # AC 1 only; the effects in trait SDs, weighted by their inverse variance; the anchor is the IVW
    # mean effect of the unit's LOFTEE HC variants
    assert df.height == df["unit"].n_unique() * 15
    np.testing.assert_allclose(df["w"], 1 / df["SE"] ** 2)
    anchors = df.filter(pl.col("loftee_hc") == 1).group_by("unit").agg(
        ((pl.col("w") * pl.col("beta")).sum() / pl.col("w").sum()).alias("expected"), pl.col("beta1").first()
    )
    np.testing.assert_allclose(anchors["beta1"], anchors["expected"])
    # all units of a gene in one fold, every fold used
    assert df.group_by("region").agg(pl.col("fold").n_unique())["fold"].max() == 1
    assert sorted(df["fold"].unique()) == [0, 1, 2]


# --- the crossfit models -----------------------------------------------------------------------
def _config(table, seed):
    training = copy.deepcopy(TRAINING_CONFIG)
    training["pl_trainer"].update(max_epochs=2, min_epochs=2)
    return {"seed": seed, "training_table": str(table), "model": copy.deepcopy(MODEL_CONFIG), "training": training}


@pytest.fixture(scope="module")
def experiments(tmp_path_factory):
    """Two crossfit experiments on the synthetic table (seeds 1000 and 1001), trained and scored."""
    root = tmp_path_factory.mktemp("crossfit")
    table = root / "training_table.parquet"
    training_table().write_parquet(table)
    members = []
    for k in range(2):
        out = root / f"seed{k}" / "crossfit"
        config = _config(table, 1000 + k)
        for name in crossfit.model_names(N_FOLDS):
            crossfit.train(copy.deepcopy(config), out, name)
        crossfit.score(config, out)
        members.append(root / f"seed{k}")
    return SimpleNamespace(root=root, table=table, members=members)


def test_heldout_scores(experiments):
    out = experiments.members[0] / "crossfit"
    tv = pl.read_parquet(out / "training_variant_scores.parquet")
    df = pl.read_parquet(experiments.table)
    assert tv.height == df.height and tv["heldout_score"].null_count() == 0
    assert (tv["heldout_model"] == "fold" + tv["fold"].cast(pl.String)).all()
    long = pl.read_parquet(out / "variant_scores_long.parquet")
    # a fold model has seen none of its fold's units
    for k in range(N_FOLDS):
        roles = pl.read_parquet(out / f"fold{k}" / "gene_roles.parquet")
        held = set(df.filter(pl.col("fold") == k)["unit"])
        assert set(roles.filter(pl.col("role") == "test")["unit"]) == held
        assert not held & set(roles.filter(pl.col("role") != "test")["unit"])
    assert set(long["model"]) == set(crossfit.model_names(N_FOLDS))


def _new_variants(table, tmp_path):
    """Annotation rows: three training rows, a new variant of a training gene, a new variant of a new
    gene whose id is a training id, and a new variant of a new gene."""
    df = pl.read_parquet(table)
    train_rows = df.unique(["id", "region"]).sort("id").head(3).select("id", "region", *ANNOTATIONS)
    x = random_annotations(3, seed=99).numpy()
    new = pl.DataFrame(
        {"id": [999_999, 5001, 999_998], "region": ["ENSG00005", "ENSG99999", "ENSG99999"],
         **{a: x[:, i] for i, a in enumerate(ANNOTATIONS)}}
    ).cast({"id": df.schema["id"]})
    path = tmp_path / "variants.parquet"
    pl.concat([train_rows, new.select(train_rows.columns)], how="vertical_relaxed").write_parquet(path)
    return path, train_rows


def test_apply_routes_every_variant_to_a_model_that_has_not_seen_it(experiments, tmp_path):
    crossfit_dir = experiments.members[0] / "crossfit"
    path, train_rows = _new_variants(experiments.table, tmp_path)
    scores = crossfit.apply_models(crossfit_dir, path, tmp_path / "scores.parquet")
    folds = dict(pl.read_parquet(experiments.table).select("region", "fold").unique().iter_rows())
    model = dict(zip(zip(scores["id"], scores["region"]), scores["model"]))
    for row in train_rows.iter_rows(named=True):
        assert model[(row["id"], row["region"])] == f"fold{folds[row['region']]}"
    assert model[(999_999, "ENSG00005")] == f"fold{folds['ENSG00005']}"
    assert model[(5001, "ENSG99999")] == f"fold{folds['ENSG00005']}"  # id 5001 is a variant of gene 5
    assert model[(999_998, "ENSG99999")] == "full"
    flags = scores.filter(pl.col("id") == 5001).row(0, named=True)
    assert not flags["is_training_row"] and not flags["in_training_gene"] and flags["id_in_training_data"]
    # each one's score is its model's
    for name in set(scores["model"]):
        direct = cmd_vep(SimpleNamespace(annotation_file=str(path), model_dir=str(crossfit_dir / name),
                                         model_name="direct", return_only=True))
        got = scores.filter(pl.col("model") == name).join(direct, on=["id", "region"])
        np.testing.assert_allclose(got["score"], got["direct"], rtol=1e-6)


def test_apply_ensemble_is_the_members_mean(experiments, tmp_path):
    path, _ = _new_variants(experiments.table, tmp_path)
    parts = [crossfit.apply_models(m / "crossfit", path, tmp_path / f"m{k}.parquet") for k, m in enumerate(experiments.members)]
    out = tmp_path / "ensemble" / "scores.parquet"
    out.parent.mkdir()
    total = crossfit.apply_ensemble(experiments.members, "crossfit", path, out)
    mean = parts[0].join(parts[1].select("id", "region", pl.col("score").alias("other")), on=["id", "region"])
    got = total.join(mean, on=["id", "region"], suffix="_m")
    np.testing.assert_allclose(got["score"], (got["score_m"] + got["other"]) / 2, rtol=1e-6)
    assert (got["model"] == got["model_m"]).all()
