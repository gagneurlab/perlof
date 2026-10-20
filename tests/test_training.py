"""GatedMonoModel through `train_once` with the training options of the PerLoF reference
(gene batches, weight EMA, delayed checkpoint, snapshots), and its gate penalty."""

import polars as pl
import pytest
import torch

from deeprvat2_sumstats.models import GatedMonoModel
from deeprvat2_sumstats.sumstats_data import prepare_data_sumstats
from deeprvat2_sumstats.train_wes_hyperopt import WeightEMA, train_once
from deeprvat2_sumstats.wes_data_loader import standardize_batches

from conftest import ANNOTATIONS

X_ANNOTATIONS = [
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
GM_CONFIG = {
    "model_class": "gated_mono",
    "consequence_columns": ["consequence_", "loftee_"],
    "score_columns": MONO,
    "context_columns": ["relative_cds_position"],
    "score_signs": {"am_pathogenicity": 1.0, "cadd_raw": -1.0, "gpn_score": 1.0},
    "score_hidden": [8],
    "score_dim": 4,
    "ctx_hidden": [8, 8],
    "head_hidden": [8, 8],
    "head_activation": ["tanh", "mono_gelu"],
    "optimizer": {"lr": 0.001, "weight_decay": 0.01},
    "metrics": {"objective": "avg_correlation", "objective_mode": "max"},
}
# the fixture's two scores
FIXTURE_CONFIG = {
    **GM_CONFIG,
    "consequence_columns": ["loftee_"],
    "score_columns": ["am_pathogenicity", "cadd_raw"],
    "context_columns": [],
    "score_signs": None,
    "score_transformation": "range",
    "mask_missing_scores": True,
    "score_skip": True,
}


def _model(seed=0, **overrides):
    torch.manual_seed(seed)
    return GatedMonoModel(annotations=X_ANNOTATIONS, n_genes=5, **{**GM_CONFIG, **overrides}).eval()


def _annotations(V=300, seed=0):
    """Random scores and NA flags; each variant missense, stop_gained or synonymous."""
    g = torch.Generator().manual_seed(seed)
    x = 2 * torch.randn(V, len(X_ANNOTATIONS), generator=g)
    for i, a in enumerate(X_ANNOTATIONS):
        if a.endswith("_is_na"):
            x[:, i] = (torch.rand(V, generator=g) < 0.3).float()
    kind = torch.randint(3, (V,), generator=g)
    for k, c in enumerate(["consequence_missense_variant", "consequence_stop_gained", "consequence_synonymous_variant"]):
        x[:, X_ANNOTATIONS.index(c)] = (kind == k).float()
    x[:, X_ANNOTATIONS.index("loftee_hc")] = (kind == 1).float()
    return x


def _train(config, tmp_path, name, **model_overrides):
    batch_dict, betas, standardize_dict, *_ = prepare_data_sumstats(config, ANNOTATIONS)
    config["run_name"] = name
    config["model"] = {"type": "gated_mono", "config": {**FIXTURE_CONFIG, **model_overrides}}
    train_once(
        config=config, batch_dict_all=batch_dict, betas=betas, anno_cols_all=ANNOTATIONS,
        log_dir=tmp_path / "logs", feature_groups=None, feature_group_sets=None, arch_presets=None,
        standardize_dict=standardize_dict, checkpoint_dir=tmp_path / name, this_run=None,
    )
    return tmp_path / name


def test_reference_training_options(sumstats_config, tmp_path):
    """Gene batches, weight EMA, no checkpoint before start_epoch, and snapshots."""
    sumstats_config["training"]["pl_trainer"].update(max_epochs=7, min_epochs=7)
    sumstats_config["training"]["gene_batch_size"] = 4
    sumstats_config["training"]["ema_decay"] = 0.9
    sumstats_config["training"]["checkpoint"] = {"start_epoch": 2, "snapshot_every": 2}
    model_dir = _train(sumstats_config, tmp_path, "ref")
    ckpt = torch.load(model_dir / "best_model.ckpt", weights_only=False)
    assert ckpt["epoch"] >= 2 and ckpt["hyper_parameters"]["model_class"] == "gated_mono"
    # every 2nd epoch from start_epoch on (Lightning counts epochs from 0, saves at 1, 3, 5)
    snapshots = sorted(p.name for p in (model_dir / "snapshots").iterdir())
    assert snapshots == ["epoch0003.ckpt", "epoch0005.ckpt"]
    snap = GatedMonoModel.load_from_checkpoint(model_dir / "snapshots" / snapshots[0], weights_only=False)
    assert snap.hparams.annotation_standardize_dict is not None
    # the snapshots are of the averaged weights, which differ between epochs
    other = torch.load(model_dir / "snapshots" / snapshots[1], weights_only=False)["state_dict"]
    assert any(not torch.equal(v, other[k]) for k, v in snap.state_dict().items() if k in other)


def test_no_snapshots_by_default(sumstats_config, tmp_path):
    model_dir = _train(sumstats_config, tmp_path, "plain")
    assert (model_dir / "best_model.ckpt").exists() and not (model_dir / "snapshots").exists()


def test_checkpoint_start_epoch_after_min_epochs_is_an_error(sumstats_config, tmp_path):
    sumstats_config["training"]["checkpoint"] = {"start_epoch": 3}  # min_epochs is 1
    with pytest.raises(ValueError, match="start_epoch .* must be <= pl_trainer.min_epochs"):
        _train(sumstats_config, tmp_path, "late")


def test_weight_ema_average_and_swap():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

    class T:
        sanity_checking = False

    m, ema = Tiny(), WeightEMA(0.5)
    for value in (1.0, 3.0):  # ema: 1, then 0.5 · 1 + 0.5 · 3 = 2
        with torch.no_grad():
            m.w.fill_(value)
        ema.on_train_batch_end(T(), m, None, None, 0)
    ema.on_validation_start(T(), m)
    assert float(m.w) == 2.0
    ema.on_train_batch_start(T(), m, None, 0)
    assert float(m.w) == 3.0
    ema.on_train_end(T(), m)
    assert float(m.w) == 2.0
    with pytest.raises(ValueError, match="ema_decay"):
        WeightEMA(1.0)


def test_standardize_ignores_flagged_fill_values():
    """With na_suffix the fill of a flagged value does not enter the fitted factors."""
    cols = ["am_pathogenicity", "am_pathogenicity_is_na"]
    values = torch.tensor([[0.1, 0.0], [0.2, 0.0], [0.3, 0.0], [0.4, 0.0], [-50.0, 1.0], [-50.0, 1.0], [-50.0, 1.0]])
    fit = lambda **kw: standardize_batches(  # noqa: E731
        {"train": {"annotations": values.clone()}, "val": {"annotations": values.clone()}}, cols, **kw
    )
    batches, _ = fit(na_suffix="_is_na")
    observed, _ = standardize_batches(
        {"train": {"annotations": values[:4].clone()}, "val": {"annotations": values[:4].clone()}}, cols
    )
    torch.testing.assert_close(batches["train"]["annotations"][:4, 0], observed["train"]["annotations"][:, 0])
    plain, _ = fit()
    assert not torch.allclose(plain["train"]["annotations"][:4, 0], observed["train"]["annotations"][:, 0])


def test_gate_penalty_off_by_default():
    model = _model()
    assert model.hparams.gate_l1 == 0.0
    _, penalties, _ = model._score(_annotations())
    assert "gate_l1" not in penalties
    # the same weights and the same φ as a model built with the option
    torch.testing.assert_close(model.score_variants(_annotations()), _model(gate_l1=0.5).score_variants(_annotations()))


def test_gate_penalty_covers_the_classes_and_scores():
    x = _annotations()
    model = _model(gate_l1=0.5, gate_l1_classes=["synonymous"], gate_l1_scores=["gpn_"])
    with torch.no_grad():  # a gate that differs between variants and scores
        model.gate.weight.normal_()
    phi, penalties, extras = model._score(x)
    weight, value = penalties["gate_l1"]
    synonymous = x[:, X_ANNOTATIONS.index("consequence_synonymous_variant")] == 1
    observed = x[:, X_ANNOTATIONS.index("gpn_score_is_na")] == 0
    expected = extras["gate"][synonymous & observed, MONO.index("gpn_score")].mean()
    assert weight == 0.5 and float(value) == pytest.approx(float(expected), rel=1e-5)
    # every variant, every score: the mean gate over the observed pairs
    _, penalties, extras = _model(gate_l1=0.5)._score(x)
    assert float(penalties["gate_l1"][1]) == pytest.approx(float(extras["gate"][extras["observed"]].mean()), rel=1e-5)
    # no covered variant: 0, and the gradient reaches the gate only
    none = x[~synonymous]
    assert float(model._score(none)[1]["gate_l1"][1]) == 0.0
    value.backward()
    assert model.gate.weight.grad.abs().sum() > 0 and model.head.out.weight.grad is None


@pytest.mark.parametrize(
    "overrides, match",
    [
        ({"gate_l1": -1.0}, "gate_l1 must be a number >= 0"),
        ({"gate_l1": 0.1, "score_gate": False}, "gate_l1 needs score_gate"),
        ({"gate_l1_classes": ["nonsense"]}, "gate_l1_classes .* unknown"),
        ({"gate_l1_scores": ["blosum"]}, "gate_l1_scores .* select no monotone score"),
    ],
)
def test_gate_penalty_invalid(overrides, match):
    with pytest.raises(ValueError, match=match):
        _model(**overrides)


def test_train_once_with_gate_penalty(sumstats_config, tmp_path):
    model_dir = _train(sumstats_config, tmp_path, "gate", gate_l1=0.1, gate_l1_scores=["cadd_raw"])
    ckpt = torch.load(model_dir / "best_model.ckpt", weights_only=False)
    assert ckpt["hyper_parameters"]["gate_l1"] == 0.1
    assert GatedMonoModel.load_from_checkpoint(model_dir / "best_model.ckpt", weights_only=False).gate_l1_score_mask.tolist() == [False, True]


def test_calibration_criterion():
    """Two groups, 25 genes with one variant each in bin 0.2-0.3 and (group 0 only) 5 genes
    in bin 0.7-0.8, which has too few genes to count."""
    from deeprvat2_sumstats.models.base import calibration_criterion

    n = 30
    phi = torch.cat([torch.full((25,), 0.25), torch.full((5,), 0.75)])
    y = torch.cat([torch.full((25,), 0.35), torch.full((5,), 0.0)])
    ww = torch.ones(n)
    wc = torch.full((n,), 0.5)  # observed = Σ ww y / Σ wc = 2 · mean y
    groups = torch.stack([torch.ones(n, dtype=torch.bool), torch.arange(n) >= 25], 1)
    crit, ece = calibration_criterion(phi, y, ww, wc, torch.arange(n), groups)
    assert float(ece[0]) == pytest.approx(0.7 - 0.25) and torch.isnan(ece[1])
    assert float(crit) == pytest.approx(0.45)


def _calibration_file(config, tmp_path):
    """The fixture's variants as a calibration table: AC 2 rows, β1 = 0.5 for every gene."""
    import polars as pl

    table = pl.read_parquet(config["sumstats_file"]).unique(["id", "region"]).join(
        pl.read_parquet(config["annotation_file"]), on=["id", "region"]
    )
    table.select(
        "id", "region", *ANNOTATIONS,
        cls=pl.when(pl.col("loftee_hc") == 1).then(pl.lit("LOFTEE HC")).otherwise(pl.lit("missense / inframe")),
        ac_bin=pl.lit("2"), is_anchor=pl.lit(False), beta=pl.col("mean_pheno_value"),
        beta1=pl.lit(0.5), v1=pl.lit(0.01), weight_beta=pl.lit(1.0),
    ).write_parquet(tmp_path / "calib.parquet")
    return tmp_path / "calib.parquet"


def test_checkpoint_on_the_calibration_criterion(sumstats_config, tmp_path):
    """With a calibration batch the model logs val_calib_crit, and the checkpoint can monitor it."""
    from deeprvat2_sumstats.sumstats_data import make_calibration_batch

    batch_dict, betas, standardize_dict, *_ = prepare_data_sumstats(sumstats_config, ANNOTATIONS)
    genes = [*batch_dict["train"]["genes"], *batch_dict["val"]["genes"]]
    batch_dict["calib"] = make_calibration_batch(
        _calibration_file(sumstats_config, tmp_path), genes, ANNOTATIONS, standardize_dict
    )
    assert batch_dict["calib"]["groups"].shape[1] == 4 and batch_dict["calib"]["annotations"].shape[1] == len(ANNOTATIONS)
    sumstats_config["run_name"] = "calib"
    sumstats_config["model"] = {"type": "gated_mono", "config": {
        **FIXTURE_CONFIG, "metrics": {"objective": "calib_crit", "objective_mode": "min"}}}
    sumstats_config["training"]["pl_trainer"].update(max_epochs=3, min_epochs=3)
    train_once(
        config=sumstats_config, batch_dict_all=batch_dict, betas=betas, anno_cols_all=ANNOTATIONS,
        log_dir=tmp_path / "logs", feature_groups=None, feature_group_sets=None, arch_presets=None,
        standardize_dict=standardize_dict, checkpoint_dir=tmp_path / "calib", this_run=None,
    )
    ckpt = torch.load(tmp_path / "calib" / "best_model.ckpt", weights_only=False)
    (state,) = [v for k, v in ckpt["callbacks"].items() if "ModelCheckpoint" in k]
    assert state["monitor"] == "val_calib_crit" and torch.isfinite(state["best_model_score"])
    assert not any("calib" in k for k in ckpt["state_dict"])


def test_calibration_objective_needs_the_batch(sumstats_config, tmp_path):
    with pytest.raises(ValueError, match="needs a calibration batch"):
        _train(sumstats_config, tmp_path, "nocalib", metrics={"objective": "calib_crit", "objective_mode": "min"})


def test_anchor_variance_correction(sumstats_config):
    """sumstats.anchor_variance_correction: the loss is the MSE minus the mean of
    min(v1, cap·β1²)·φ² over the variants that are not the anchor's own; off by default."""
    from deeprvat2_sumstats.models.base import ANCHOR_VAR_CAP

    plain, *_ = prepare_data_sumstats(sumstats_config, ANNOTATIONS)
    assert "beta1_var" not in plain["train"]
    sumstats_config["sumstats"]["anchor_variance_correction"] = True
    batch_dict, betas, *_ = prepare_data_sumstats(sumstats_config, ANNOTATIONS)
    batch = batch_dict["train"]
    assert "beta1_var" not in batch_dict["val"] and batch["anchor_row"].sum() > 0
    make = lambda: (torch.manual_seed(0), GatedMonoModel(  # noqa: E731
        annotations=ANNOTATIONS, n_genes=len(batch["genes"]), betas=betas, sign_batch=batch,
        **{k: v for k, v in FIXTURE_CONFIG.items() if k != "score_skip"}, score_skip=True).eval())[1]
    model = make()
    model.log = lambda *a, **k: None
    with torch.no_grad():
        model.skip.weight.fill_(0.5)  # a φ that is not ≈ 0
        loss = model.training_step(batch, 0)
        uncorrected = model.training_step({k: v for k, v in batch.items() if k not in ("beta1_var", "anchor_row")}, 0)
        phi = model.score_variants(batch["annotations"])
    g = batch["variant_gene_idx"]
    v1 = torch.minimum(batch["beta1_var"], ANCHOR_VAR_CAP * betas**2)[g]
    w = batch["phenotype_mask"][torch.arange(len(g)), g]
    expected = (w * v1 * phi**2 * (~batch["anchor_row"])).sum() / w.sum()
    assert float(expected) > 0
    assert float(uncorrected - loss) == pytest.approx(float(expected), rel=1e-4)


def test_train_variant_threshold(sumstats_config):
    """The extended table: the same genes, anchors and reference rows, plus the rows up to
    train_variant_threshold, flagged."""
    from deeprvat2_sumstats.sumstats_data import load_sumstats_table

    sumstats_config["sumstats"]["variant_threshold"] = 1
    ref, _ = load_sumstats_table(sumstats_config, ANNOTATIONS)
    sumstats_config["sumstats"]["train_variant_threshold"] = 2
    same, _ = load_sumstats_table(sumstats_config, ANNOTATIONS)
    ext, _ = load_sumstats_table(sumstats_config, ANNOTATIONS, extended=True)
    key = ["id", "gene_id", "phenotype"]
    assert same.sort(key).equals(ref.sort(key))
    assert ext.height > ref.height and set(ext["gene_id"]) == set(ref["gene_id"])
    assert ext.filter(pl.col("is_reference")).drop("is_reference").sort(key).equals(ref.sort(key))
    assert (ext.filter(~pl.col("is_reference"))["AC_proxy"] == 2).all() and not ext.filter(~pl.col("is_reference"))["anchor_row"].any()
