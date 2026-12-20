"""The training table (scripts/build_training_table.py: gene-trait units per burden mask, the pLoF
anchors, the folds) and the cross-fitted models (scripts/sumstats_crossfit.py: train, score the
training variants held out, route and score new variants, the ensemble mean)."""

import copy
import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest
import yaml

from perlof.scoring import cmd_vep
from perlof.sumstats_data import check_training_table, table_recipe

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


def test_training_table_other_anchor_columns(recipe):
    """With `anchor_columns`, the anchor is the IVW mean effect of the variants with any of the
    columns 1."""
    columns = ["consequence_stop_gained", "consequence_missense_variant"]
    path = recipe["annotation_file"]
    pl.read_parquet(path).with_columns((pl.col(c) > 0).cast(pl.Float64) for c in columns).write_parquet(path)
    df = build_training_table.build({**recipe, "anchor_columns": columns, "min_plof_variants": 1})
    anchors = df.filter(pl.any_horizontal(pl.col(c) == 1 for c in columns)).group_by("unit").agg(
        ((pl.col("w") * pl.col("beta")).sum() / pl.col("w").sum()).alias("expected"), pl.col("beta1").first()
    )
    assert anchors.height == df["unit"].n_unique()
    np.testing.assert_allclose(anchors["beta1"], anchors["expected"])


def test_training_table_min_abs_z_plof(recipe):
    """min_abs_z_plof keeps the units whose anchor variants of AC 2-20 have an IVW mean effect with
    |z| at least it: here every 4th variant has AC 2, so a unit has one LOFTEE HC variant of AC 2."""
    ss = pl.read_parquet(recipe["sumstats_file"])
    hc = pl.read_parquet(recipe["annotation_file"]).filter(pl.col("loftee_hc") == 1).select("id", "region")
    ac2 = ss.join(hc, on=["id", "region"]).filter(pl.col("AC_proxy") == 2)
    z = ac2.with_columns(z=(pl.col("mean_pheno_value") / pl.col("SE")).abs(), unit=pl.col("region") + "|" + pl.col("phenocode"))
    threshold = float(z["z"].median())
    df = build_training_table.build({**recipe, "min_abs_z_plof": threshold, "z_plof_allele_counts": [2, 20]})
    full = build_training_table.build(recipe)
    kept = set(z.filter(pl.col("z") >= threshold)["unit"])
    assert set(df["unit"]) == set(full["unit"]) & kept and 0 < df["unit"].n_unique() < full["unit"].n_unique()


def test_training_table_balance_plof_only(recipe):
    """balance_plof_only: as many pLoF-only units as units significant for another mask, the same
    ones for the same seed. Here the even genes are significant for pLoF with one trait and for
    missense with another, so the missense units are subsampled to the pLoF-only ones."""
    path = recipe["mask_pairs_file"]
    pairs = pl.read_parquet(path)
    # genes 0 and 4 lose their missense association: 6 pLoF-only units, 4 missense ones
    pairs.filter(~((pl.col("annotation") == "missense|LC") & pl.col("region").is_in(["ENSG00000", "ENSG00004"]))).write_parquet(path)
    full = build_training_table.build(recipe)
    units = []
    for seed in [0, 0, 1]:
        df = build_training_table.build({**recipe, "balance_plof_only": {"seed": seed}})
        units.append(sorted(df["unit"].unique()))
    masks = pl.read_parquet(path).with_columns(unit=pl.col("region") + "|" + pl.col("phenocode"))
    missense = set(masks.filter(pl.col("annotation") == "missense|LC")["unit"])
    plof = set(masks.filter(pl.col("annotation") == "pLoF")["unit"]) - missense
    kept = set(units[0])
    assert len(kept & plof) == len(kept & missense) == len(set(full["unit"]) & missense)
    assert kept - plof - missense == set(full["unit"]) - plof - missense  # no mask: kept
    assert units[0] == units[1] and units[0] != units[2]


def test_training_table_records_its_data(recipe, tmp_path, monkeypatch, caplog):
    """The table records the `data` it was built from; training refuses it under another `data`. A
    table without the record (built before it) gets it if the rows are the same, and is only replaced
    with --overwrite."""
    table = tmp_path / "training_table.parquet"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump({"data": recipe, "training_table": str(table)}))

    def main(*args):
        monkeypatch.setattr("sys.argv", ["build_training_table.py", "--config", str(config_path), *args])
        build_training_table.main()

    build_training_table.build(recipe).write_parquet(table)  # an old table, no record
    assert table_recipe(table) is None
    with caplog.at_level("WARNING"):
        check_training_table({"data": recipe, "training_table": str(table)})
    assert "records no recipe" in caplog.text
    main()
    assert table_recipe(table) == recipe
    check_training_table({"data": recipe, "training_table": str(table)})

    changed = {**recipe, "min_variants_per_gene": 12}
    with pytest.raises(ValueError, match="min_variants_per_gene"):
        check_training_table({"data": changed, "training_table": str(table)})
    config_path.write_text(yaml.safe_dump({"data": changed, "training_table": str(table)}))
    with pytest.raises(SystemExit, match="--overwrite"):
        main()
    main("--overwrite")
    assert table_recipe(table) == changed


def test_ensemble_script(recipe, tmp_path):
    """sumstats_ensemble.sh EXP_DIR: from the hand-written EXP_DIR/config.yaml it builds the table,
    writes the seed configs and appends `ensemble_of`, keeping the config's comments; run again, it
    changes nothing."""
    exp = tmp_path / "exp"
    exp.mkdir()
    config = {"seed": 7, "n_seeds": 2, "data": recipe, "model": MODEL_CONFIG, "training": TRAINING_CONFIG}
    (exp / "config.yaml").write_text("# my experiment\n" + yaml.safe_dump(config, sort_keys=False))
    env = {**os.environ, "DRY_RUN": "1", "PYTHON": sys.executable}
    for _ in range(2):
        out = subprocess.run([str(SCRIPTS / "sumstats_ensemble.sh"), str(exp)], env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
    root = (exp / "config.yaml").read_text()
    assert root.startswith("# my experiment\n") and root.count("ensemble_of") == 1
    assert yaml.safe_load(root)["ensemble_of"] == [str(exp / "seed0"), str(exp / "seed1")]
    assert table_recipe(exp / "training_table.parquet") == recipe
    for k in range(2):
        member = yaml.safe_load(open(exp / f"seed{k}" / "config.yaml"))
        run = {key: v for key, v in config.items() if key != "n_seeds"}
        assert member == {**run, "seed": 7 + k, "training_table": str(exp / "training_table.parquet")}
    # the 2 seed jobs and the export of the bundle after them
    assert sum(line.startswith("sbatch ") for line in out.stdout.splitlines()) == 3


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


@pytest.mark.parametrize("missing", [None, float("nan")], ids=["null", "nan"])
def test_cmd_vep_refuses_missing_values(experiments, tmp_path, missing):
    """A null or NaN annotation is an error, not scored: a missing score has the pipeline's fill
    value and its _is_na flag."""
    model_dir = experiments.members[0] / "crossfit" / "full"
    path, _ = _new_variants(experiments.table, tmp_path)
    col = ANNOTATIONS[0]
    broken = tmp_path / "missing.parquet"
    df = pl.read_parquet(path)
    df.with_columns(pl.when(pl.int_range(pl.len()) == 0).then(missing).otherwise(pl.col(col)).cast(df.schema[col]).alias(col)).write_parquet(broken)
    with pytest.raises(ValueError, match=f"nulls or NaNs.*{col}"):
        cmd_vep(SimpleNamespace(annotation_file=str(broken), model_dir=str(model_dir), model_name="s", return_only=True))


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


# --- the portable bundle (perlof.release) --------------------------------------------------
@pytest.fixture(scope="module")
def bundle(experiments):
    from perlof.release import export

    # the toy models train a few epochs: φ barely varies, so no collapse check
    return export(experiments.members, experiments.root / "bundle", experiments.table, check_collapse=False)


def test_bundle_scores_as_the_ensemble(experiments, bundle, tmp_path):
    from perlof.release import load_bundle, score

    path, _ = _new_variants(experiments.table, tmp_path)
    out = tmp_path / "ensemble" / "scores.parquet"
    out.parent.mkdir()
    ensemble = crossfit.apply_ensemble(experiments.members, "crossfit", path, out)
    scores = score(load_bundle(bundle), path)
    # in the input's order, with the columns of --apply
    assert scores.columns == ensemble.columns
    assert scores.select("id", "region").equals(pl.read_parquet(path).select("id", "region"))
    got = scores.join(ensemble, on=["id", "region"], suffix="_e")
    assert got.height == scores.height
    np.testing.assert_allclose(got["score"], got["score_e"], rtol=1e-6, atol=1e-7)
    for c in ["model", "is_training_row", "in_training_gene", "id_in_training_data"]:
        assert (got[c] == got[f"{c}_e"]).all(), c


def test_bundle_is_self_contained(bundle):
    """Plain-typed checkpoints (weights_only), no units' anchors, checksums in the manifest."""
    import torch
    import yaml

    manifest = yaml.safe_load(open(bundle / "manifest.yaml"))
    assert manifest["annotations"] == ANNOTATIONS and manifest["models"] == crossfit.model_names(N_FOLDS)
    assert len(manifest["seeds"]) == 2 and set(manifest["files"]) >= {"routing.parquet", "seed0/full.ckpt"}
    ckpt = torch.load(bundle / "seed1" / "fold2.ckpt", weights_only=True)
    assert ckpt["hyper_parameters"]["n_genes"] == 0 and ckpt["state_dict"]["beta1"].numel() == 0
    assert sorted(pl.read_parquet(bundle / "routing.parquet").columns) == ["fold", "id", "region"]


def test_bundle_refuses_a_changed_file(bundle, tmp_path):
    import shutil

    from perlof.release import export, load_bundle

    copy_ = tmp_path / "bundle"
    shutil.copytree(bundle, copy_)
    with open(copy_ / "seed0" / "full.ckpt", "ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError, match="seed0/full.ckpt"):
        load_bundle(copy_)
    with pytest.raises(FileExistsError):
        export([], copy_, bundle / "routing.parquet")


def test_predict_cli(experiments, bundle, tmp_path):
    from perlof.release import main

    path, _ = _new_variants(experiments.table, tmp_path)
    tsv = tmp_path / "variants.tsv"
    pl.read_parquet(path).write_csv(tsv, separator="\t")
    main(["--model", str(bundle), "--annotations", str(tsv), "--output", str(tmp_path / "out.tsv")])
    main(["--model", str(bundle), "--annotations", str(path), "--output", str(tmp_path / "out.parquet")])
    a, b = pl.read_csv(tmp_path / "out.tsv", separator="\t"), pl.read_parquet(tmp_path / "out.parquet")
    assert a.height == b.height == 6
    np.testing.assert_allclose(a["score"], b["score"], rtol=1e-6)
    # a missing annotation column is an error that names it
    pl.read_parquet(path).drop("cadd_raw").write_parquet(tmp_path / "bad.parquet")
    with pytest.raises(ValueError, match="cadd_raw"):
        main(["--model", str(bundle), "--annotations", str(tmp_path / "bad.parquet"), "--output", str(tmp_path / "x.parquet")])


def test_missing_scores_as_nulls(experiments, bundle, tmp_path):
    """A missing score given as null (without its _is_na flag) scores as the pipeline's fill + flag."""
    import yaml

    from perlof.release import load_bundle, score

    manifest = yaml.safe_load(open(bundle / "manifest.yaml"))
    assert manifest["missing_values"]["gpn_score_is_na"] == {"columns": ["gpn_score"], "fill": [pytest.approx(-1.41)]}
    path, _ = _new_variants(experiments.table, tmp_path)
    filled = pl.read_parquet(path).with_columns(
        gpn_score=pl.when(pl.col("gpn_score_is_na") == 1).then(pl.lit(-1.41, dtype=pl.Float32).cast(pl.Float64)).otherwise("gpn_score")
    )
    nulls = filled.with_columns(gpn_score=pl.when(pl.col("gpn_score_is_na") == 1).then(None).otherwise("gpn_score")).drop("gpn_score_is_na")
    assert nulls["gpn_score"].null_count() > 0
    b = load_bundle(bundle)
    np.testing.assert_array_equal(score(b, nulls)["score"], score(b, filled)["score"])


def test_non_coding_rows(experiments, bundle, tmp_path, caplog):
    """Rows without a coding consequence or LOFTEE call are scored with a warning, or dropped."""
    from perlof.release import CODING_COLUMNS, load_bundle, score

    path, _ = _new_variants(experiments.table, tmp_path)
    flags = [c for c in CODING_COLUMNS if c in ANNOTATIONS]
    d = pl.read_parquet(path)
    d = d.with_columns(pl.when(pl.col("id") == 999_998).then(0.0).otherwise(pl.col(c)).alias(c) for c in flags)
    b = load_bundle(bundle)
    with caplog.at_level("WARNING"):
        all_rows = score(b, d)
    assert all_rows.height == d.height and "1 rows are not coding" in caplog.text
    coding = score(b, d, coding_only=True)
    assert coding.height == d.height - 1 and 999_998 not in coding["id"]


def test_bundle_from_hugging_face(experiments, bundle, tmp_path, monkeypatch):
    """`load_bundle` and `perlof-predict` take a Hugging Face repo; the default `--model` is the released
    one. The download is faked: it returns the local bundle."""
    from types import SimpleNamespace

    from perlof.release import DEFAULT_MODEL, load_bundle, main, score

    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        return str(bundle)

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=snapshot_download))
    path, _ = _new_variants(experiments.table, tmp_path)
    b = load_bundle("owner/perlof@v1.0")
    assert b.path == bundle
    np.testing.assert_allclose(score(b, path)["score"], score(load_bundle(bundle), path)["score"], rtol=1e-6)
    main(["--annotations", str(path), "--output", str(tmp_path / "out.parquet")])
    assert pl.read_parquet(tmp_path / "out.parquet").height == 6
    assert [c["repo_id"] for c in calls] == ["owner/perlof", DEFAULT_MODEL]
    assert [c["revision"] for c in calls] == ["v1.0", None]
