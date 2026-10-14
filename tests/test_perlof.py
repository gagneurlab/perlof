"""PerLoFModel (its defaults: p29_permask_balanced_hcz3, configs/genebass_sumstats.yaml; the
earlier releases' monotone skip and fixed anchors) and the training fixes that go with it:
delayed early stopping, the EMA of |W|, the data cache's key."""

import inspect

import polars as pl
from pathlib import Path

import pytest
import pytorch_lightning as lt
import torch
import yaml

from deeprvat2_sumstats.models import PerLoFModel
from deeprvat2_sumstats.models.perlof import FIXED_OPTIONS, PRE_OPTION_VALUES
from deeprvat2_sumstats.sumstats_data import prepare_data_sumstats
from deeprvat2_sumstats.train_wes_hyperopt import (
    DelayedEarlyStopping,
    WeightEMA,
    data_fingerprint,
    train_once,
)

from conftest import ANNOTATIONS
from test_gated_mono import GM_CONFIG, MONO, X_ANNOTATIONS, _annotations

STATS = {"am_pathogenicity": [-2.0, 2.0], "cadd_raw": [-1.0, 3.0], "gpn_score": [-2.5, 1.5]}
# the earlier releases' model (p16_rawema): the monotone skip, fixed anchors, no anchor penalty
PL_CONFIG = {
    **{k: v for k, v in GM_CONFIG.items() if k != "model_class"},
    "score_transform_stats": STATS,
    "score_clamp": [0.0, 1.5],
    **PRE_OPTION_VALUES,
}


def _perlof(seed=0, **overrides):
    torch.manual_seed(seed)
    return PerLoFModel(annotations=X_ANNOTATIONS, n_genes=5, **{**PL_CONFIG, **overrides}).eval()


def test_monotone_and_missing_at_the_floor():
    model = _perlof()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
    x = _annotations()
    assert (model.mono_grad(x) >= 0).all()
    observed = model.mono_observed(x)
    z = model.transform(x[:, model.s_idx][:, model.mono_pos], observed)
    # no observed value below a missing one (0), and the clamp's upper end
    assert (z >= 0).all() and (z <= 1.5).all() and (z[~observed] == 0).all() and (z[observed] > 0).any()
    assert model.b_j.abs().sum() == 0 and not model.b_j.requires_grad


def test_gated_mono_clamp_puts_observed_values_below_missing():
    """What score_clamp [0, .inf] (and [0, 1.5]) removes."""
    model = _perlof(score_clamp=[-0.5, 1.5])
    x = _annotations()
    z = model.transform(x[:, model.s_idx][:, model.mono_pos], model.mono_observed(x))
    assert (z < 0).any()


def test_signs_and_range_from_the_training_batch(sumstats_config):
    batch_dict, betas, *_ = prepare_data_sumstats(sumstats_config, ANNOTATIONS)
    train = batch_dict["train"]
    model = PerLoFModel(
        annotations=ANNOTATIONS, n_genes=len(betas), betas=betas, sign_batch=train,
        consequence_columns=["loftee_"], score_columns=["am_pathogenicity", "cadd_raw"], context_columns=[],
    )
    assert set(model.hparams.score_signs.values()) <= {1.0, -1.0}
    assert all(lo < hi for lo, hi in model.hparams.score_transform_stats.values())
    # a checkpoint's hparams rebuild the model without the batch
    again = PerLoFModel(**model.hparams)
    assert torch.equal(again.r_lo, model.r_lo) and torch.equal(again.mono_sign, model.mono_sign)


def test_open_upper_clamp():
    """score_clamp [0, .inf] (as YAML gives it): z is not capped above, still 0 at the
    bottom, and φ stays finite and non-decreasing in every observed score."""
    capped, open_ = _perlof(score_clamp=[0.0, 1.5]), _perlof(score_clamp=yaml.safe_load("[0, .inf]"))
    x = _annotations()
    s, observed = x[:, open_.s_idx][:, open_.mono_pos], open_.mono_observed(x)
    far = open_.mono_sign * (open_.r_lo + 3.0 * (open_.r_hi - open_.r_lo))  # z = 3
    s = torch.where(observed, far.expand_as(s), s)
    assert torch.allclose(open_.transform(s, observed)[observed], torch.tensor(3.0))
    assert torch.allclose(capped.transform(s, observed)[observed], torch.tensor(1.5))
    assert (open_.transform(x[:, open_.s_idx][:, open_.mono_pos], observed) >= 0).all()
    model = _shaken(open_, scale=1.0)
    with torch.no_grad():
        phi = model.forward_terms(x * 4.0)["phi"]
    assert torch.isfinite(phi).all() and (model.mono_grad(x * 4.0) >= 0).all()


@pytest.mark.parametrize("overrides, match", [
    ({"score_clamp": [0.5, 1.5]}, "score_clamp"),
    ({"score_clamp": [float("-inf"), 1.5]}, "score_clamp"),
    ({"score_signs": {"am_pathogenicity": 1.0}}, "score_signs"),
    ({"head_activation": ["tanh"]}, "head_activation"),
    ({"model_class": "gated_mono"}, "model_class"),
])
def test_invalid_options(overrides, match):
    with pytest.raises(ValueError, match=match):
        _perlof(**overrides)


def test_config_file_builds_the_model():
    """configs/genebass_sumstats.yaml, the default config: every model option is one of PerLoFModel's, and
    early stopping starts with the checkpoint window."""
    config = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "genebass_sumstats.yaml"))
    assert config["model"]["type"] == "perlof" and not config["training"].get("ema_abs_positive", False)
    assert set(config["model"]["config"]) <= set(inspect.signature(PerLoFModel.__init__).parameters)
    training = config["training"]
    assert training["early_stopping"]["start_epoch"] == training["checkpoint"]["start_epoch"]


def test_train_once(sumstats_config, tmp_path):
    """Through `train_once` with the reference's training options; with ema_abs_positive the
    EMA of |W| leaves the positive weights non-negative in the checkpoint."""
    batch_dict, betas, standardize_dict, *_ = prepare_data_sumstats(sumstats_config, ANNOTATIONS)
    sumstats_config["run_name"] = "perlof"
    sumstats_config["model"] = {"type": "perlof", "config": {
        "model_class": "perlof", "consequence_columns": ["loftee_"], "score_columns": ["am_pathogenicity", "cadd_raw"],
        "context_columns": [], "score_hidden": [8], "ctx_hidden": [8, 8], "head_hidden": [8, 8],
        "optimizer": {"lr": 0.001, "weight_decay": 0.01},
        "metrics": {"objective": "avg_correlation", "objective_mode": "max"},
    }}
    training = sumstats_config["training"]
    training["pl_trainer"].update(max_epochs=6, min_epochs=6)
    training.update(gene_batch_size=4, ema_decay=0.9, ema_abs_positive=True, checkpoint={"start_epoch": 2})
    training["early_stopping"] = {**training.get("early_stopping", {"patience": 50, "mode": "max"}), "start_epoch": 2}
    train_once(
        config=sumstats_config, batch_dict_all=batch_dict, betas=betas, anno_cols_all=ANNOTATIONS,
        log_dir=tmp_path / "logs", feature_groups=None, feature_group_sets=None, arch_presets=None,
        standardize_dict=standardize_dict, checkpoint_dir=tmp_path / "perlof", this_run=None,
    )
    model = PerLoFModel.load_from_checkpoint(tmp_path / "perlof" / "best_model.ckpt", weights_only=False)
    assert model.hparams.model_class == "perlof" and model.hparams.annotation_standardize_dict is not None
    assert all((p >= 0).all() for p in model.positive_parameters())


def test_weight_ema_of_positive_parameters():
    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))
            self.free = torch.nn.Parameter(torch.zeros(1))

        def positive_parameters(self):
            return [self.w]

    class T:
        sanity_checking = False

    m, ema = Tiny(), WeightEMA(0.5, abs_positive=True)
    for value in (1.0, -3.0):  # |w|: 1, then 0.5 · 1 + 0.5 · 3 = 2; free: 0.5 · 1 − 0.5 · 3 = −1
        with torch.no_grad():
            m.w.fill_(value)
            m.free.fill_(value)
        ema.on_train_batch_end(T(), m, None, None, 0)
    ema.on_validation_start(T(), m)
    assert float(m.w) == 2.0 and float(m.free) == -1.0
    ema.on_train_batch_start(T(), m, None, 0)
    assert float(m.w) == -3.0
    # the default: the raw weights, as for a model without positive_parameters
    m, ema = Tiny(), WeightEMA(0.5)
    for value in (1.0, -3.0):
        with torch.no_grad():
            m.w.fill_(value)
        ema.on_train_batch_end(T(), m, None, None, 0)
    ema.on_validation_start(T(), m)
    assert float(m.w) == -1.0


class _Scripted(lt.LightningModule):
    """Logs `values[epoch]` as "m" at the end of each training epoch."""

    def __init__(self, values):
        super().__init__()
        self.values = values
        self.w = torch.nn.Parameter(torch.zeros(1))

    def training_step(self, batch, batch_idx):
        return (self.w**2).sum()

    def on_train_epoch_end(self):
        self.log("m", self.values[self.current_epoch])

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.1)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(torch.zeros(1, 1))


def test_delayed_early_stopping_forgets_the_peak_before_start_epoch():
    """A peak at epoch 0, then a rise from start_epoch 2 on that never reaches it: the run
    stops `patience` epochs after the best epoch since start_epoch (4), not at start_epoch
    + patience − 1 (3), where the early peak would still be the reference."""
    values = [10.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0]
    es = DelayedEarlyStopping(start_epoch=2, monitor="m", mode="max", patience=2, check_on_train_epoch_end=True)
    trainer = lt.Trainer(
        max_epochs=len(values), callbacks=[es], logger=False, enable_checkpointing=False,
        enable_progress_bar=False, enable_model_summary=False, accelerator="cpu",
    )
    trainer.fit(_Scripted(values))
    assert es.stopped_epoch == 6 and float(es.best_score) == 3.0


def test_data_fingerprint(sumstats_config):
    base = data_fingerprint(sumstats_config, 0.3)
    assert base != data_fingerprint(sumstats_config, 0.2)
    changed = {**sumstats_config, "sumstats": {**sumstats_config["sumstats"], "min_plof_variants": 5}}
    assert base != data_fingerprint(changed, 0.3)
    # the model, the trainer and the seed do not change the batches
    same = {**sumstats_config, "model": {"type": "perlof"}, "repeat": "rep3", "training": {}}
    assert base == data_fingerprint(same, 0.3)


PERLOF_FIXTURE = {
    "model_class": "perlof", "consequence_columns": ["loftee_"], "score_columns": ["am_pathogenicity", "cadd_raw"],
    "context_columns": [], "score_hidden": [8], "ctx_hidden": [8, 8], "head_hidden": [8, 8],
    "optimizer": {"lr": 0.001, "weight_decay": 0.01},
    "metrics": {"objective": "avg_correlation", "objective_mode": "max"},
}


@pytest.mark.parametrize("with_val", [False, True])
def test_fixed_epochs_keeps_the_weights_at_the_end(sumstats_config, tmp_path, with_val):
    """training.fixed_epochs: exactly that many epochs, no selection, the (EMA) weights at
    the end as best_model.ckpt; also without validation genes, all of them training."""
    from deeprvat2_sumstats.sumstats_data import load_sumstats_table, make_batches_sumstats, split_train_val_genes

    df, _ = load_sumstats_table(sumstats_config, ANNOTATIONS)
    genes = split_train_val_genes(df, sumstats_config, 0.3)
    if not with_val:
        genes = {"train": sorted(df["gene_id"].unique().to_list()), "val": []}
    batch_dict, betas, standardize_dict = make_batches_sumstats(df, genes, sumstats_config, ANNOTATIONS)
    assert ("val" in batch_dict) == with_val and len(betas) == len(genes["train"])
    sumstats_config["run_name"] = "fixed"
    sumstats_config["model"] = {"type": "perlof", "config": dict(PERLOF_FIXTURE)}
    training = sumstats_config["training"]
    # the selection settings of the default config are ignored, whatever they say
    training.update(fixed_epochs=3, gene_batch_size=4, ema_decay=0.9, checkpoint={"start_epoch": 200})
    training["early_stopping"] = {"patience": 1, "mode": "max", "start_epoch": 200}
    train_once(
        config=sumstats_config, batch_dict_all=batch_dict, betas=betas, anno_cols_all=ANNOTATIONS,
        log_dir=tmp_path / "logs", feature_groups=None, feature_group_sets=None, arch_presets=None,
        standardize_dict=standardize_dict, checkpoint_dir=tmp_path / "fixed", this_run=None,
    )
    assert sorted(p.name for p in (tmp_path / "fixed").iterdir()) == ["best_model.ckpt"]
    ckpt = torch.load(tmp_path / "fixed" / "best_model.ckpt", weights_only=False)
    assert ckpt["epoch"] == 3
    model = PerLoFModel.load_from_checkpoint(tmp_path / "fixed" / "best_model.ckpt", weights_only=False)
    assert model.beta1.shape[0] == len(genes["train"]) and model.hparams.annotation_standardize_dict is not None


def test_no_validation_batch_needs_fixed_epochs(sumstats_config, tmp_path):
    from deeprvat2_sumstats.sumstats_data import load_sumstats_table, make_batches_sumstats

    df, _ = load_sumstats_table(sumstats_config, ANNOTATIONS)
    genes = {"train": sorted(df["gene_id"].unique().to_list()), "val": []}
    batch_dict, betas, standardize_dict = make_batches_sumstats(df, genes, sumstats_config, ANNOTATIONS)
    sumstats_config["model"] = {"type": "perlof", "config": dict(PERLOF_FIXTURE)}
    with pytest.raises(ValueError, match="fixed_epochs"):
        train_once(
            config=sumstats_config, batch_dict_all=batch_dict, betas=betas, anno_cols_all=ANNOTATIONS,
            log_dir=tmp_path / "logs", feature_groups=None, feature_group_sets=None, arch_presets=None,
            standardize_dict=standardize_dict, checkpoint_dir=tmp_path / "x", this_run=None,
        )


def test_unit_weights(sumstats_config):
    """sumstats.unit_weights: w_k = 1 for every variant, the anchor the plain mean of the pLoF
    effects; off by default (inverse-variance weights)."""
    from deeprvat2_sumstats.sumstats_data import load_sumstats_table

    ivw, _ = load_sumstats_table(sumstats_config, ANNOTATIONS)
    assert ivw["w"].n_unique() > 1
    sumstats_config["sumstats"]["unit_weights"] = True
    df, _ = load_sumstats_table(sumstats_config, ANNOTATIONS)
    assert (df["w"] == 1.0).all()
    gene = df["gene_id"][0]
    rows = df.filter(pl.col("gene_id") == gene)
    plain_mean = rows.filter(pl.col("loftee_hc") == 1)["beta"].mean()
    assert rows["beta1"][0] == pytest.approx(plain_mean)


# --- the defaults, and the options of earlier rounds -------------------------------------
def _shaken(model, scale=0.3, seed=1):
    """`model` with its weights moved away from the init (where φ ≈ 0 and the gate is 1)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))
    return model


def test_defaults_are_the_default_config():
    """PerLoFModel's defaults are the model of configs/genebass_sumstats.yaml (p29_permask_balanced_hcz3):
    a model built from that config's options is the model built from none."""
    config = yaml.safe_load(open(Path(__file__).parents[1] / "configs" / "genebass_sumstats.yaml"))
    mc = config["model"]["config"]
    params = inspect.signature(PerLoFModel.__init__).parameters
    for name, value in mc.items():
        default = params[name].default
        assert (list(default) if isinstance(default, tuple) else default) == value, name
    annotations = config["rare_variant_annotations"]
    common = dict(annotations=annotations, n_genes=3, score_signs={s: 1.0 for s in mc["score_columns"]},
                  score_transform_stats={s: [0.0, 1.0] for s in mc["score_columns"]})
    torch.manual_seed(0)
    a = PerLoFModel(**common, **{k: v for k, v in mc.items() if k != "score_signs"})
    torch.manual_seed(0)
    b = PerLoFModel(**common)
    assert a.state_dict().keys() == b.state_dict().keys()
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
    assert b.free_skip is not None and b.skip is None and isinstance(b.beta1, torch.nn.Parameter)
    assert b.anchor_cfg == {"weight": 1.0, "mode": "pooled", "column": "loftee_hc"}


def test_fixed_options_are_accepted_with_their_value_only():
    """Options of earlier rounds that a checkpoint or config may still name: only with the one value."""
    x = _annotations()
    a, b = _perlof(), _perlof(**FIXED_OPTIONS)
    with torch.no_grad():
        assert torch.equal(a.score_variants(x), b.score_variants(x))
    for name, value in [("mono_constraint", "none"), ("mono_penalty", {"type": "grad", "weight": 1.0}),
                        ("score_tower", False), ("score_skip", False), ("na_in_gate", False),
                        ("ctx_activation", "leaky_relu"), ("exclude_columns", ["cadd_raw"])]:
        with pytest.raises(ValueError, match="no longer supported"):
            _perlof(**{name: value})
    with pytest.raises(TypeError, match="unknown options"):
        _perlof(phi_layers=2)


def test_checkpoint_without_the_newer_options(tmp_path):
    """A checkpoint written before free_skip / beta1_free / anchor_penalty existed (p16_rawema,
    p19_feat) loads with the values it was trained with, not with today's defaults."""
    model = _shaken(_perlof(betas=torch.randn(5)))
    trainer = lt.Trainer(logger=False, enable_checkpointing=False, enable_progress_bar=False)
    trainer.strategy.connect(model)
    path = tmp_path / "old.ckpt"
    trainer.save_checkpoint(path)
    ckpt = torch.load(path, weights_only=False)
    for key in PRE_OPTION_VALUES:
        del ckpt["hyper_parameters"][key]
    torch.save(ckpt, path)
    loaded = PerLoFModel.load_from_checkpoint(path, weights_only=False).eval()
    assert loaded.free_skip is None and loaded.skip is not None and loaded.anchor_cfg is None
    assert not isinstance(loaded.beta1, torch.nn.Parameter)
    x = _annotations()
    with torch.no_grad():
        assert torch.equal(loaded.score_variants(x), model.score_variants(x))


# --- monotone core plus a free part (free_skip; round 23b) -------------------------------
FREE = {"hidden": [8], "activation": "gelu", "l2": 1.0}


def test_free_skip_replaces_the_skip_and_only_it_can_decrease():
    model = _shaken(_perlof(free_skip=FREE), scale=1.0)
    assert model.skip is None and model.free_skip is not None
    assert all(p is not model.free_skip[-1].weight for p in model.positive_parameters())
    x = _annotations()
    t = model.forward_terms(x)
    assert t["phi_free"] is not None and t["phi_free"].abs().max() > 0
    assert (model.mono_grad(x) < 0).any()  # the free part can go the wrong way
    with torch.no_grad():
        model.free_skip[-1].weight.zero_()
        model.free_skip[-1].bias.zero_()
    assert (model.mono_grad(x) >= 0).all()  # φ_mono alone is monotone


def test_free_skip_penalty_and_metrics():
    model = _shaken(_perlof(free_skip=FREE))
    x = _annotations()
    phi, penalties, extras = model._score(x)
    weight, value = penalties["free_l2"]
    assert weight == 1.0 and torch.isclose(value, extras["phi_free"].pow(2).mean())
    metrics = model._epoch_metrics(lambda k: {**extras, "mono_grad": model.mono_grad(x)}[k], [*extras, "mono_grad"])
    assert 0 < metrics["free_rel_rms"] and "mono_grad_neg_frac_cadd_raw" in metrics
    # off by default: no free part, no penalty
    plain = _perlof()
    assert plain.free_skip is None and plain._score(x)[1] == {}


@pytest.mark.parametrize("overrides, match", [
    ({"free_skip": {"hidden": [8]}, "score_skip": False}, "no longer supported"),
    ({"free_skip": {"activation": "relu"}}, "free_skip.activation"),
    ({"free_skip": {"l2": -1.0}}, "free_skip.l2"),
    ({"free_skip": {"width": 8}}, "free_skip must be"),
])
def test_invalid_free_skip(overrides, match):
    with pytest.raises(ValueError, match=match):
        _perlof(**overrides)


def test_train_once_with_free_skip(sumstats_config, tmp_path):
    batch_dict, betas, standardize_dict, *_ = prepare_data_sumstats(sumstats_config, ANNOTATIONS)
    training = sumstats_config["training"]
    training["pl_trainer"].update(max_epochs=3, min_epochs=3)
    training.update(gene_batch_size=4)
    sumstats_config["run_name"] = "free"
    sumstats_config["model"] = {"type": "perlof", "config": {**PERLOF_FIXTURE, "free_skip": {"hidden": [8], "l2": 10.0}}}
    train_once(
        config=sumstats_config, batch_dict_all=batch_dict, betas=betas, anno_cols_all=ANNOTATIONS,
        log_dir=tmp_path / "logs", feature_groups=None, feature_group_sets=None, arch_presets=None,
        standardize_dict=standardize_dict, checkpoint_dir=tmp_path / "free", this_run=None,
    )
    model = PerLoFModel.load_from_checkpoint(tmp_path / "free" / "best_model.ckpt", weights_only=False)
    assert model.free_cfg == {"hidden": [8], "activation": "gelu", "l2": 10.0} and model.free_skip is not None


def test_train_once_with_open_clamp(sumstats_config, tmp_path):
    """Round 24: score_clamp [0, .inf] from the YAML config survives training, the
    checkpoint and its rebuild."""
    batch_dict, betas, standardize_dict, *_ = prepare_data_sumstats(sumstats_config, ANNOTATIONS)
    training = sumstats_config["training"]
    training["pl_trainer"].update(max_epochs=3, min_epochs=3)
    training.update(gene_batch_size=4)
    sumstats_config["run_name"] = "open"
    clamp = yaml.safe_load("[0, .inf]")
    sumstats_config["model"] = {"type": "perlof", "config": {**PERLOF_FIXTURE, "score_clamp": clamp}}
    train_once(
        config=sumstats_config, batch_dict_all=batch_dict, betas=betas, anno_cols_all=ANNOTATIONS,
        log_dir=tmp_path / "logs", feature_groups=None, feature_group_sets=None, arch_presets=None,
        standardize_dict=standardize_dict, checkpoint_dir=tmp_path / "open", this_run=None,
    )
    model = PerLoFModel.load_from_checkpoint(tmp_path / "open" / "best_model.ckpt", weights_only=False)
    assert list(model.hparams.score_clamp) == [0, float("inf")]


def test_round24_configs_build_the_model():
    """The round 24 configs (notebooks/perlof_search/make_round24.py): every model option is
    one of PerLoFModel's, the new scores are monotone scores with their NA flags among the
    annotations, and the open clamp survives the YAML round trip."""
    import importlib.util
    import math

    spec = importlib.util.spec_from_file_location(
        "make_round24", Path(__file__).parents[1] / "notebooks" / "perlof_search" / "make_round24.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    params = set(inspect.signature(PerLoFModel.__init__).parameters)
    assert len(mod.names()) == 48
    for arm in mod.ARMS:
        if not (mod.S / f"{mod.MODELS[mod.ARMS[arm][0]]}_r0" / "config.yaml").exists():
            pytest.skip("perlof_search experiments not reachable")
        header, cfg = mod.config(arm, 0)
        cfg = yaml.safe_load(yaml.safe_dump(cfg))
        mc = cfg["model"]["config"]
        assert set(mc) - {"model_class", "metrics"} <= params | set(FIXED_OPTIONS), arm
        assert mc["score_clamp"][0] == 0 and math.isinf(mc["score_clamp"][1])
        for s in mod.NEW_SCORES:
            assert s in mc["score_columns"] and {s, f"{s}_is_na"} <= set(cfg["rare_variant_annotations"])


def test_round25_configs_build_the_model():
    """Round 25 (make_round25.py): vesm3b as the only new monotone score, on three candidates."""
    import importlib.util
    import math
    import sys as _sys

    here = Path(__file__).parents[1] / "notebooks" / "perlof_search"
    _sys.path.insert(0, str(here))
    spec = importlib.util.spec_from_file_location("make_round25", here / "make_round25.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    params = set(inspect.signature(PerLoFModel.__init__).parameters)
    assert len(mod.names()) == 36 and mod.NEW_SCORES == ["vesm3b"]
    for arm in mod.ARMS:
        if not (mod.S / f"{mod.MODELS[mod.ARMS[arm][0]]}_r0" / "config.yaml").exists():
            pytest.skip("perlof_search experiments not reachable")
        header, cfg = mod.config(arm, 0)
        cfg = yaml.safe_load(yaml.safe_dump(cfg))
        mc = cfg["model"]["config"]
        assert set(mc) - {"model_class", "metrics"} <= params | set(FIXED_OPTIONS), arm
        assert math.isinf(mc["score_clamp"][1]) and "vesm3b" in mc["score_columns"]
        assert not {"cactus241_phylop", "phastcons470"} & set(mc["score_columns"] + cfg["rare_variant_annotations"])


def test_free_beta1_is_a_parameter_under_the_same_key():
    """beta1_free: β1 is a parameter starting at the anchors, without weight decay, under the
    state-dict key of the fixed buffer (so the checkpoints load the same way)."""
    betas = torch.tensor([0.5, -0.2, 1.0, 0.3, -0.7])
    fixed = _perlof(betas=betas)
    free = _perlof(betas=betas, beta1_free=True, anchor_penalty={"weight": 1.0, "mode": "pooled"})
    assert not isinstance(fixed.beta1, torch.nn.Parameter)
    assert isinstance(free.beta1, torch.nn.Parameter) and free.beta1.requires_grad
    assert torch.equal(free.beta1.detach(), betas) and torch.equal(free.beta1_init, betas)
    assert free.state_dict().keys() == fixed.state_dict().keys()
    no_decay = [p for g in free._param_groups(0.01) if g["weight_decay"] == 0 for p in g["params"]]
    assert any(p is free.beta1 for p in no_decay)
    reloaded = PerLoFModel(annotations=X_ANNOTATIONS, n_genes=5,
                           **{**PL_CONFIG, "beta1_free": True, "anchor_penalty": {"weight": 1.0, "mode": "pooled"}})
    reloaded.load_state_dict(free.state_dict())
    assert torch.equal(reloaded.beta1.detach(), betas)


def test_anchor_penalty_by_hand():
    model = _perlof(anchor_penalty={"weight": 2.0, "mode": "pooled"})
    x = _annotations(V=12)
    hc = X_ANNOTATIONS.index("loftee_hc")
    x[:, hc] = torch.tensor([1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0], dtype=torch.float32)
    gene = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])  # gene 3 has no anchor variant
    w = torch.tensor([1.0, 3.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    phi = torch.tensor([0.5, 1.5, 9.0, 2.0, 9.0, 9.0, 0.0, 1.0, 9.0, 9.0, 9.0, 9.0])
    batch = {"annotations": x, "variant_gene_idx": gene, "weight": w}
    (weight, value), = model._batch_penalties(phi, batch).values()
    # all anchor variants of the batch, weights 1, 3, 2, 1, 1
    pooled = (0.5 + 3 * 1.5 + 2 * 2.0 + 0.0 + 1.0) / 8
    assert weight == 2.0 and torch.isclose(value, torch.tensor((pooled - 1) ** 2))
    # the mode may be left out
    model = _perlof(anchor_penalty={"weight": 2.0})
    assert torch.isclose(model._batch_penalties(phi, batch)["anchor_penalty"][1], torch.tensor((pooled - 1) ** 2))


@pytest.mark.parametrize("overrides, match", [
    ({"anchor_penalty": {"weight": 1.0, "mode": "gene"}}, "anchor_penalty.mode"),
    ({"anchor_penalty": {"weight": -1.0, "mode": "pooled"}}, "anchor_penalty.weight"),
    ({"anchor_penalty": {"weight": 1.0, "mode": "pooled", "lambda": 1}}, "anchor_penalty must be"),
    ({"anchor_penalty": {"weight": 1.0, "mode": "pooled", "column": "loftee_lc"}}, "not among the annotations"),
    ({"beta1_free": "yes"}, "beta1_free must be"),
    ({"beta1_free": True, "beta1_warmup_epochs": -1}, "beta1_warmup_epochs must be"),
])
def test_invalid_anchor_options(overrides, match):
    with pytest.raises(ValueError, match=match):
        _perlof(**overrides)


def test_train_once_with_free_beta1(sumstats_config, tmp_path):
    """Round 26 through `train_once`: β1 moves from the anchors, the checkpoint rebuilds the
    model with both options and the learned β1."""
    batch_dict, betas, standardize_dict, *_ = prepare_data_sumstats(sumstats_config, ANNOTATIONS)
    training = sumstats_config["training"]
    training["pl_trainer"].update(max_epochs=3, min_epochs=3)
    training.update(gene_batch_size=4)
    mode = "pooled"
    sumstats_config["run_name"] = f"free_beta1_{mode}"
    anchor = {"weight": 10.0, "mode": mode}
    sumstats_config["model"] = {"type": "perlof", "config": {
        **PERLOF_FIXTURE, "beta1_free": True, "beta1_warmup_epochs": 0, "anchor_penalty": anchor}}
    train_once(
        config=sumstats_config, batch_dict_all=batch_dict, betas=betas, anno_cols_all=ANNOTATIONS,
        log_dir=tmp_path / "logs", feature_groups=None, feature_group_sets=None, arch_presets=None,
        standardize_dict=standardize_dict, checkpoint_dir=tmp_path / mode, this_run=None,
    )
    model = PerLoFModel.load_from_checkpoint(tmp_path / mode / "best_model.ckpt", weights_only=False)
    assert model.hparams.beta1_free and model.anchor_cfg == {**anchor, "column": "loftee_hc"}
    assert isinstance(model.beta1, torch.nn.Parameter)
    assert model.beta1.shape == betas.shape and not torch.equal(model.beta1.detach(), betas)
    assert torch.allclose(model.beta1.detach(), betas, rtol=0.5, atol=0.05)  # moved, not far


@pytest.mark.parametrize("warmup, moves", [(10, False), (1, True)])
def test_beta1_warmup(sumstats_config, tmp_path, warmup, moves):
    """beta1_warmup_epochs: β1 stays at the anchors for that many epochs (here 3 epochs in all),
    then trains; φ trains throughout."""
    batch_dict, betas, standardize_dict, *_ = prepare_data_sumstats(sumstats_config, ANNOTATIONS)
    training = sumstats_config["training"]
    training["pl_trainer"].update(max_epochs=3, min_epochs=3)
    training.update(gene_batch_size=4)
    sumstats_config["run_name"] = f"warm{warmup}"
    sumstats_config["model"] = {"type": "perlof", "config": {
        **PERLOF_FIXTURE, "beta1_free": True, "beta1_warmup_epochs": warmup,
        "anchor_penalty": {"weight": 10.0, "mode": "pooled"}}}
    train_once(
        config=sumstats_config, batch_dict_all=batch_dict, betas=betas, anno_cols_all=ANNOTATIONS,
        log_dir=tmp_path / "logs", feature_groups=None, feature_group_sets=None, arch_presets=None,
        standardize_dict=standardize_dict, checkpoint_dir=tmp_path / "w", this_run=None,
    )
    model = PerLoFModel.load_from_checkpoint(tmp_path / "w" / "best_model.ckpt", weights_only=False)
    assert model.hparams.beta1_warmup_epochs == warmup
    assert torch.equal(model.beta1.detach(), betas) != moves


def test_round27_configs_build_the_model():
    """Round 27 (make_round27.py): pooled anchor penalty; β1 free / fixed / warm-up; s_het as a context feature."""
    import importlib.util
    import sys as _sys

    here = Path(__file__).parents[1] / "notebooks" / "perlof_search"
    _sys.path.insert(0, str(here))
    spec = importlib.util.spec_from_file_location("make_round27", here / "make_round27.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    params = set(inspect.signature(PerLoFModel.__init__).parameters)
    assert len(mod.names()) == 60
    if not (mod.S / f"{mod.REF}_r0" / "config.yaml").exists():
        pytest.skip("perlof_search experiments not reachable")
    for arm, (beta1, lam, shet) in mod.ARMS.items():
        header, cfg = mod.config(arm, 0)
        cfg = yaml.safe_load(yaml.safe_dump(cfg))
        mc = cfg["model"]["config"]
        assert set(mc) - {"model_class", "metrics"} <= params | set(FIXED_OPTIONS), arm
        if lam:
            assert mc["anchor_penalty"] == {"weight": float(lam), "mode": "pooled", "column": "loftee_hc"}
        else:
            assert "anchor_penalty" not in mc
        assert (cfg["sumstats_file"] == mod.PAIR_FILE) == (arm not in mod.OLD_PAIRS), arm
        assert mc.get("beta1_free", False) == (beta1 != "fixed")
        assert mc.get("beta1_warmup_epochs", 0) == (100 if beta1 == "warm" else 0)
        model = PerLoFModel(annotations=cfg["rare_variant_annotations"], n_genes=3,
                            score_signs={s: 1.0 for s in mc["score_columns"]},
                            score_transform_stats={s: [0.0, 1.0] for s in mc["score_columns"]},
                            **{k: v for k, v in mc.items() if k not in ("score_signs", "score_transform_stats")})
        na = [cfg["rare_variant_annotations"][i] for i in model.m_idx.tolist()]
        assert ("shet_log10_post_mean" in model.free_names) == shet, arm
        assert ("shet_log10_post_mean_is_na" in na) == shet, arm
    # p27_rawema_pairs: p25_rawema_feat's config with only the pair file changed
    _, cfg = mod.config("p27_rawema_pairs", 0)
    ref = yaml.safe_load(open(mod.S / "p25_rawema_feat_r0" / "config.yaml"))
    assert cfg.pop("sumstats_file") == mod.PAIR_FILE and ref.pop("sumstats_file") != mod.PAIR_FILE
    assert cfg == ref
    # the old-pairs warm arms: p25_mfree_l10_feat's pairs, β1 free after 100 epochs, penalty λ 1 / none
    for arm, lam, base in [("p27_mfree_l10_warm100_pooled1_oldpairs", 1, "p25_mfree_l10_feat"),
                           ("p27_mfree_l10_warm100_pooled0_oldpairs", 0, "p25_mfree_l10_feat"),
                           ("p27_rawema_warm100_pooled1_oldpairs", 1, "p25_rawema_feat"),
                           ("p27_rawema_warm100_pooled0_oldpairs", 0, "p25_rawema_feat")]:
        _, cfg = mod.config(arm, 1)
        ref = yaml.safe_load(open(mod.S / f"{base}_r1" / "config.yaml"))
        mc = cfg["model"]["config"]
        assert cfg["sumstats_file"] == ref["sumstats_file"]
        assert mc.pop("beta1_free") is True and mc.pop("beta1_warmup_epochs") == 100
        assert mc.pop("anchor_penalty", None) == ({"weight": 1.0, "mode": "pooled", "column": "loftee_hc"} if lam else None)
        assert cfg == ref
