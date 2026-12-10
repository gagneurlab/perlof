"""PerlofBinaryModel and its trainer (scripts/alternate_training_objective): PERLoF's φ on a binary
variant objective, and the class-balanced resamples of make_avi_labels.py. Synthetic data only."""

import importlib.util
import math
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from perlof.models import MODEL_REGISTRY, load_model, score_variants

from conftest import ANNOTATIONS as X_ANNOTATIONS
from conftest import MODEL_CONFIG, SCORE_SIGNS
from conftest import random_annotations as _annotations
from conftest import training_table

OBJECTIVES = Path(__file__).resolve().parents[1] / "scripts" / "alternate_training_objective"
sys.path.insert(0, str(OBJECTIVES))
from binary_objective import PerlofBinaryModel, auroc, average_precision  # noqa: E402
import train_binary  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


make_avi_labels = _load(OBJECTIVES / "avi" / "make_avi_labels.py", "make_avi_labels")

# no genes: no free anchors, no anchor penalty
BINARY = {**MODEL_CONFIG, "score_signs": SCORE_SIGNS, "model_class": "perlof_binary",
          "beta1_free": False, "beta1_warmup_epochs": 0, "anchor_penalty": None}


def _model(seed=0, **overrides):
    torch.manual_seed(seed)
    return PerlofBinaryModel(
        annotations=X_ANNOTATIONS, sign_batch={"annotations": _annotations()}, **{**BINARY, **overrides}
    )


def test_registered():
    assert MODEL_REGISTRY["perlof_binary"] is PerlofBinaryModel


@pytest.mark.parametrize("ties", [False, True])
def test_metrics_match_sklearn(ties):
    g = torch.Generator().manual_seed(1)
    y = (torch.rand(500, generator=g) < 0.4).long()
    s = torch.randn(500, generator=g) + y
    if ties:
        s = s.round()
    assert float(average_precision(s, y)) == pytest.approx(average_precision_score(y, s), abs=1e-9)
    assert float(auroc(s, y)) == pytest.approx(roc_auc_score(y, s), abs=1e-9)
    assert math.isnan(float(auroc(s, torch.ones_like(y))))


def test_needs_signs_and_has_no_genes():
    with pytest.raises(ValueError, match="score_signs"):
        _model(score_signs=None)
    with pytest.raises(ValueError, match="no genes"):
        _model(anchor_penalty=1.0)
    with pytest.raises(ValueError, match="no genes"):
        _model(n_genes=3)


def test_monotone_without_free_part():
    model = _model().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
        model.free_skip[-1].weight.zero_()
        model.free_skip[-1].bias.zero_()
    assert (model.mono_grad(_annotations()) >= 0).all()


def test_consequence_classes():
    model = _model()
    x = _annotations()
    cls = model.consequence_class(x)
    names = [model.class_names[k] for k in cls.tolist()]
    for i, name in enumerate(names):
        if x[i, X_ANNOTATIONS.index("consequence_stop_gained")]:
            assert name == "plof"
        elif x[i, X_ANNOTATIONS.index("consequence_missense_variant")]:
            assert name == "missense"
        else:
            assert name == "synonymous"
    model.validation_step({"annotations": x, "label": (cls == 0).long()}, 0)
    logged = {}
    model.log = lambda name, value, **kw: logged.__setitem__(name, float(value))
    model.on_validation_epoch_end()
    # plof is all label 1: no auroc of its own; free_rms is PerlofModel's
    assert {"val_bce", "val_auprc", "val_auroc", "val_free_rms"} <= set(logged) and "val_auroc_plof" not in logged


def test_loss_is_log_loss_and_lr_schedule():
    model = _model(free_skip={"hidden": [8], "l2": 0.0}).eval()
    x = _annotations()
    y = (x[:, X_ANNOTATIONS.index("am_pathogenicity")] > 0).float()
    loss = model.training_step({"annotations": x, "label": y}, 0)
    with torch.no_grad():
        p = torch.sigmoid(model.score_variants(x)).double().numpy()
    assert float(loss) == pytest.approx(log_loss(y.numpy(), p), rel=1e-5)

    model = _model(warmup_steps=75, optimizer={"lr": 1.0, "weight_decay": 0.0, "lr_decay": 0.99, "lr_decay_every": 300})
    scheduler = model.configure_optimizers()["lr_scheduler"]["scheduler"]
    factor = scheduler.lr_lambdas[0]
    assert factor(0) == pytest.approx(1 / 75) and factor(74) == pytest.approx(1.0)
    assert factor(75) == 1.0 and factor(374) == 1.0 and factor(375) == pytest.approx(0.99)


def _write_table(path, n=1200, seed=0):
    x = _annotations(V=n, seed=seed).numpy()
    rng = np.random.default_rng(seed)
    am = x[:, X_ANNOTATIONS.index("am_pathogenicity")]
    label = (rng.random(n) < 1 / (1 + np.exp(-1.5 * am))).astype(np.int8)
    split = rng.random(n)
    d = pl.DataFrame({a: x[:, i] for i, a in enumerate(X_ANNOTATIONS)}).with_columns(
        pl.Series("id", [f"chr1:{i}:A:G" for i in range(n)]),
        pl.lit("ENSG00000000001").alias("region"),
        pl.Series("label", label),
        pl.Series("a_d0", split < 0.6),
        pl.Series("val_balanced", split >= 0.6),
    )
    d.write_parquet(path)
    return d


def test_train_and_score(tmp_path):
    table = _write_table(tmp_path / "table.parquet")
    # base_config's features are its training table's annotation columns
    training_table(n_genes=2).write_parquet(tmp_path / "training_table.parquet")
    base = {"training_table": str(tmp_path / "training_table.parquet"), "model": {**MODEL_CONFIG, "score_signs": SCORE_SIGNS}}
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    arm = {
        "base_config": str(tmp_path / "base.yaml"),
        "data": {"table": str(tmp_path / "table.parquet"), "label_column": "label",
                 "train_column": "a_d{dataset}", "val_column": "val_balanced"},
        "model": {"model_class": "perlof_binary", "beta1_free": False, "beta1_warmup_epochs": 0,
                  "anchor_penalty": None, "warmup_steps": 5,
                  "optimizer": {"lr": 0.01, "weight_decay": 0.01, "lr_decay": 0.99, "lr_decay_every": 10}},
        "training": {"batch_size": 64, "patience": 3, "monitor": "val_auprc", "mode": "max",
                     "pl_trainer": {"accelerator": "cpu", "devices": 1, "max_epochs": 4, "precision": "32-true"}},
    }
    (tmp_path / "arm.yaml").write_text(yaml.safe_dump(arm))
    train_binary.cmd_train(Namespace(config=str(tmp_path / "arm.yaml"), dataset=0, seed=0,
                                     exp_dir=str(tmp_path / "exp"), overwrite=False))
    run = tmp_path / "exp" / "d0_s0"
    summary = yaml.safe_load(open(run / "summary.yaml"))
    assert summary["n_train"] == int(table["a_d0"].sum()) and summary["best_score"] > 0.5
    metrics = pl.read_csv(run / "logs" / "metrics.csv")
    assert {"val_auprc", "val_auroc", "val_bce", "train_bce_epoch"} <= set(metrics.columns)

    model = load_model(run / "best_model.ckpt")
    assert isinstance(model, PerlofBinaryModel)
    assert model.hparams.warmup_steps == 5 and model.hparams.score_signs == SCORE_SIGNS
    assert set(model.hparams.annotation_standardize_dict) <= set(X_ANNOTATIONS)

    out = tmp_path / "scores.parquet"
    train_binary.cmd_score(Namespace(annotation_file=str(tmp_path / "table.parquet"), model_dir=str(run),
                                     model_name="avi_test", output=str(out)))
    scores = pl.read_parquet(out)
    assert scores.columns == ["id", "region", "avi_test"] and scores.height == table.height
    # the stored scaling is applied: the same scores as scaling by hand and scoring the model
    from perlof.sumstats_data import smart_standardize

    x, _ = smart_standardize(table.select(X_ANNOTATIONS).to_numpy(), X_ANNOTATIONS,
                             model.hparams.annotation_standardize_dict)
    with torch.no_grad():
        direct = score_variants(model.eval(), torch.tensor(x, dtype=torch.float32)).numpy()
    np.testing.assert_allclose(scores["avi_test"].to_numpy(), direct, rtol=1e-5, atol=1e-6)


def test_balanced_resamples():
    rng = np.random.default_rng(0)
    n = 5000
    stratum = rng.choice([f"s{i}" for i in range(12)], n)
    label = (rng.random(n) < 0.8).astype(np.int8)
    mask = rng.random(n) < 0.7
    keep = make_avi_labels.balanced(stratum, label, mask, seed=3)
    assert not keep[~mask].any()
    d = pl.DataFrame({"s": stratum[keep], "y": label[keep]})
    per = d.group_by("s").agg((pl.col("y") == 1).sum().alias("n1"), (pl.col("y") == 0).sum().alias("n0"))
    assert (per["n1"] == per["n0"]).all()
    # the minority class (0) is kept whole; the draw is deterministic and depends on the seed
    assert keep[mask & (label == 0)].all()
    assert (keep == make_avi_labels.balanced(stratum, label, mask, seed=3)).all()
    assert (keep != make_avi_labels.balanced(stratum, label, mask, seed=4)).any()
