"""PerlofModel: the monotone core with its gates, the free part, the free anchors and their penalty,
the checks of its options; loading a checkpoint (`load_model`, including the dropped
options of checkpoints of earlier code); and the shipped configs."""

import inspect
from pathlib import Path

import pytest
import pytorch_lightning as lt
import torch
import yaml

from perlof.models import EXPERIMENTAL_HPARAMS, LEGACY_HPARAMS, PerlofModel, load_model
from perlof.models.perlof import LEAKY_TANH_SLOPE, leaky_tanh
from perlof.release import collapse
from perlof.models.base import avg_correlation
from perlof.sumstats_data import load_training_table, make_batches, split_train_val

from conftest import ANNOTATIONS, MODEL_CONFIG, SCORE_SIGNS, random_annotations

REPO = Path(__file__).resolve().parents[1]
STATS = {"am_pathogenicity": [-2.0, 2.0], "cadd_raw": [-1.0, 3.0], "gpn_score": [-2.5, 1.5]}
GIVEN = {**MODEL_CONFIG, "score_signs": SCORE_SIGNS, "score_transform_stats": STATS}


def _perlof(seed=0, n_genes=5, **overrides):
    torch.manual_seed(seed)
    return PerlofModel(annotations=ANNOTATIONS, n_genes=n_genes, **{**GIVEN, **overrides}).eval()


def _shaken(model, scale=0.3, seed=1):
    """`model` with its weights moved away from the init (where φ ≈ 0 and the gate is 1)."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g))
    return model


def _without_free_part(model):
    with torch.no_grad():
        model.free_skip[-1].weight.zero_()
        model.free_skip[-1].bias.zero_()
    return model


# --- the monotone core -------------------------------------------------------------------
def test_monotone_core_and_missing_at_the_floor():
    model = _without_free_part(_shaken(_perlof()))
    x = random_annotations()
    assert (model.mono_grad(x) >= 0).all()
    observed = model.mono_observed(x)
    z = model.transform(x[:, model.s_idx][:, model.mono_pos], observed)
    # no observed value below a missing one (0)
    assert (z >= 0).all() and (z[~observed] == 0).all() and (z[observed] > 0).any()


def test_only_the_free_part_can_decrease():
    model = _shaken(_perlof(), scale=1.0)
    assert all(p is not model.free_skip[-1].weight for p in model.positive_parameters())
    x = random_annotations()
    assert model.forward_terms(x)["phi_free"].abs().max() > 0
    assert (model.mono_grad(x) < 0).any()
    assert (_without_free_part(model).mono_grad(x) >= 0).all()


def test_score_clamp():
    """[0, .inf] (as YAML gives it): z is not capped above and φ stays finite; a lower end below 0
    would put observed values below a missing one."""
    open_, capped = _perlof(score_clamp=yaml.safe_load("[0, .inf]")), _perlof(score_clamp=[0.0, 1.5])
    x = random_annotations()
    s, observed = x[:, open_.s_idx][:, open_.mono_pos], open_.mono_observed(x)
    far = open_.mono_sign * (open_.r_lo + 3.0 * (open_.r_hi - open_.r_lo))  # z = 3
    s = torch.where(observed, far.expand_as(s), s)
    assert torch.allclose(open_.transform(s, observed)[observed], torch.tensor(3.0))
    assert torch.allclose(capped.transform(s, observed)[observed], torch.tensor(1.5))
    model = _shaken(open_, scale=1.0)
    with torch.no_grad():
        assert torch.isfinite(model.forward_terms(x * 4.0)["phi"]).all()
    below = _perlof(score_clamp=[-0.5, 1.5])
    assert (below.transform(x[:, below.s_idx][:, below.mono_pos], below.mono_observed(x)) < 0).any()


def test_signs_and_range_from_the_training_batch(table_path):
    df, annotations = load_training_table(table_path)
    batch_dict, betas, _ = make_batches(df, split_train_val(df), annotations)
    model = PerlofModel(
        annotations=annotations, n_genes=len(betas), betas=betas, sign_batch=batch_dict["train"], **MODEL_CONFIG
    )
    # the synthetic effects rise with am_pathogenicity
    assert model.hparams.score_signs["am_pathogenicity"] == 1.0
    assert set(model.hparams.score_signs.values()) <= {1.0, -1.0}
    assert all(lo < hi for lo, hi in model.hparams.score_transform_stats.values())
    # a checkpoint's hparams rebuild the model without the batch
    again = PerlofModel(**model.hparams)
    assert torch.equal(again.r_lo, model.r_lo) and torch.equal(again.mono_sign, model.mono_sign)


# --- the free part and the free anchors ----------------------------------------------------
def test_free_l2_penalty_and_free_rms():
    model = _shaken(_perlof())
    x = random_annotations()
    phi, penalties, extras = model._score(x)
    weight, value = penalties["free_l2"]
    assert weight == 10.0 and torch.isclose(value, extras["phi_free"].pow(2).mean())
    metrics = model._epoch_metrics(lambda k: extras[k], extras.keys())
    assert torch.isclose(metrics["free_rms"], extras["phi_free"].pow(2).mean().sqrt())


def test_free_beta1_is_a_parameter_under_the_key_of_the_fixed_one():
    """beta1_free: β1 is a parameter starting at the anchors, without weight decay, under the
    state-dict key of the fixed buffer, so that both load the same way."""
    betas = torch.tensor([0.5, -0.2, 1.0, 0.3, -0.7])
    fixed = _perlof(betas=betas, beta1_free=False, anchor_penalty=None)
    free = _perlof(betas=betas)
    assert not isinstance(fixed.beta1, torch.nn.Parameter)
    assert isinstance(free.beta1, torch.nn.Parameter) and torch.equal(free.beta1.detach(), betas)
    assert free.state_dict().keys() == fixed.state_dict().keys()
    no_decay = [p for g in free._param_groups(0.01) if g["weight_decay"] == 0 for p in g["params"]]
    assert any(p is free.beta1 for p in no_decay)
    # val_beta1_rel_change: 0 at the anchors
    with torch.no_grad():
        free.beta1.mul_(1.5)
    assert torch.isclose(free._epoch_metrics(lambda k: torch.zeros(3), ["phi_free"])["beta1_rel_change"], torch.tensor(0.5))


def test_anchor_penalty_by_hand():
    model = _perlof(anchor_penalty=2.0)
    x = random_annotations(V=12)
    x[:, ANNOTATIONS.index("loftee_hc")] = torch.tensor([1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0], dtype=torch.float32)
    w = torch.tensor([1.0, 3.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    phi = torch.tensor([0.5, 1.5, 9.0, 2.0, 9.0, 9.0, 0.0, 1.0, 9.0, 9.0, 9.0, 9.0])
    ((weight, value),) = model._batch_penalties(phi, {"annotations": x, "weight": w}).values()
    # pooled over all LOFTEE HC variants of the batch, whatever their unit: weights 1, 3, 2, 1, 1
    pooled = (0.5 + 3 * 1.5 + 2 * 2.0 + 0.0 + 1.0) / 8
    assert weight == 2.0 and torch.isclose(value, torch.tensor((pooled - 1) ** 2))
    assert _perlof(anchor_penalty=None)._batch_penalties(phi, {"annotations": x, "weight": w}) == {}


def test_anchor_penalty_over_other_anchor_columns():
    """With `anchor_columns`, the anchor variants are those with any of the columns 1; loftee_hc
    then needn't be an annotation."""
    annotations = [a for a in ANNOTATIONS if a != "loftee_hc"]
    columns = ["consequence_stop_gained", "consequence_synonymous_variant"]
    model = PerlofModel(annotations=annotations, n_genes=5, anchor_columns=columns, **{**GIVEN, "consequence_columns": ["consequence_"]})
    x = random_annotations(V=6)[:, [ANNOTATIONS.index(a) for a in annotations]]
    x[:, annotations.index(columns[0])] = torch.tensor([1, 0, 0, 1, 0, 0], dtype=torch.float32)
    x[:, annotations.index(columns[1])] = torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.float32)
    w = torch.tensor([1.0, 2.0, 1.0, 1.0, 1.0, 1.0])
    phi = torch.tensor([0.5, 2.0, 9.0, 1.0, 9.0, 9.0])
    ((_, value),) = model._batch_penalties(phi, {"annotations": x, "weight": w}).values()
    pooled = (0.5 + 2 * 2.0 + 1.0) / 4
    assert torch.isclose(value, torch.tensor((pooled - 1) ** 2))


def test_avg_correlation_by_hand():
    """Pearson r per unit of the effect, sign-aligned with the unit's anchor, and φ; a unit with
    fewer than 2 variants is left out."""
    scores = torch.tensor([[1.0, 0, 0], [2.0, 0, 0], [3.0, 0, 0], [0, 1.0, 0], [0, 2.0, 0], [0, 0, 5.0]])
    y = torch.tensor([[1.0, 0, 0], [3.0, 0, 0], [2.0, 0, 0], [0, 2.0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    mask = scores != 0
    beta1 = torch.tensor([1.0, -1.0, 1.0])
    # unit 0: r = 0.5; unit 1: r(−[2, 1], [1, 2]) = 1
    assert torch.isclose(avg_correlation(scores, y, mask, beta1), torch.tensor(0.75))


@pytest.mark.parametrize("overrides, match", [
    ({"score_clamp": [0.5, 1.5]}, "score_clamp"),
    ({"score_clamp": [float("-inf"), 1.5]}, "score_clamp"),
    ({"score_signs": {"am_pathogenicity": 1.0}}, "score_signs"),
    ({"score_signs": {**SCORE_SIGNS, "cadd_raw": 0.5}}, "score_signs"),
    ({"head_activation": ["tanh"]}, "head_activation"),
    ({"score_columns": [*SCORE_SIGNS, "relative_cds_position"]}, "both score_columns and context_columns"),
    ({"model_class": "gated_mono"}, "model_class"),
    ({"optimizer": {"lr": 0.001, "weight_decay": 0.01}}, "optimizer must set"),
    ({"free_skip": {"hidden": [8], "l2": 1.0, "activation": "gelu"}}, "free_skip must be"),
    ({"free_skip": {"hidden": [8], "l2": -1.0}}, "free_skip.l2"),
    ({"beta1_free": "yes"}, "beta1_free must be"),
    ({"beta1_warmup_epochs": -1}, "beta1_warmup_epochs must be"),
    ({"anchor_penalty": {"weight": 1.0}}, "anchor_penalty must be"),
    ({"anchor_penalty": -1.0}, "anchor_penalty must be"),
    ({"anchor_columns": "loftee_hc"}, "anchor_columns must be"),
    ({"anchor_columns": []}, "anchor_columns must be"),
])
def test_invalid_options(overrides, match):
    with pytest.raises(ValueError, match=match):
        _perlof(**overrides)


def test_anchor_penalty_needs_the_loftee_hc_column():
    annotations = [a for a in ANNOTATIONS if a != "loftee_hc"]
    with pytest.raises(ValueError, match="loftee_hc"):
        PerlofModel(annotations=annotations, n_genes=5, **GIVEN)


# --- load_model ------------------------------------------------------------------------------
def _save(model, path, hparams=None, state=None):
    """A checkpoint of `model`, its hparams and state dict changed as given."""
    trainer = lt.Trainer(logger=False, enable_checkpointing=False, enable_progress_bar=False)
    trainer.strategy.connect(model)
    trainer.save_checkpoint(path)
    ckpt = torch.load(path, weights_only=False)
    ckpt["hyper_parameters"] = {**ckpt["hyper_parameters"], **(hparams or {})}
    ckpt["state_dict"] = {**ckpt["state_dict"], **(state or {})}
    torch.save(ckpt, path)
    return path


def _scores(model, x):
    with torch.no_grad():
        return model.eval().score_variants(x)


def test_load_model(tmp_path):
    model = _shaken(_perlof(betas=torch.randn(5)))
    loaded = load_model(_save(model, tmp_path / "m.ckpt"))
    x = random_annotations()
    assert type(loaded) is PerlofModel and not loaded.training
    assert torch.equal(_scores(loaded, x), _scores(model, x))
    assert torch.equal(loaded.beta1.detach(), model.beta1.detach())


def test_load_a_released_checkpoint(tmp_path):
    """Checkpoints of earlier code carry options PERLoF has since dropped (with their one supported value),
    the full forms of free_skip and anchor_penalty, dropped metric options and a zero b_j."""
    model = _shaken(_perlof(betas=torch.randn(5)))
    released = {
        **LEGACY_HPARAMS,
        "free_skip": {**GIVEN["free_skip"], "activation": "gelu"},
        "anchor_penalty": {"weight": 1.0, "mode": "pooled", "column": "loftee_hc"},
        "metrics": {"objective": "avg_correlation", "objective_mode": "max"},
        "val_top_k": 5,
    }
    path = _save(model, tmp_path / "released.ckpt", released, {"b_j": torch.zeros(5)})
    loaded = load_model(path)
    assert loaded.hparams.anchor_penalty == 1.0 and dict(loaded.hparams.free_skip) == GIVEN["free_skip"]
    assert not set(LEGACY_HPARAMS) & set(loaded.hparams)
    x = random_annotations()
    assert torch.equal(_scores(loaded, x), _scores(model, x))
    # a gene-less model (the binary objectives) has an empty b_j
    assert load_model(_save(_perlof(n_genes=0), tmp_path / "nogenes.ckpt", state={"b_j": torch.zeros(0)})) is not None


@pytest.mark.parametrize("hparams, state, match", [
    ({"mono_constraint": "none"}, None, "mono_constraint"),
    ({"exclude_columns": ["cadd_raw"]}, None, "exclude_columns"),
    ({"free_skip": None}, None, "p16, p19"),
    ({"free_skip": {"hidden": [8], "l2": 10.0, "activation": "relu"}}, None, "gelu"),
    ({"anchor_penalty": {"weight": 1.0, "mode": "gene"}}, None, "pooled"),
    ({"model_class": "deepset"}, None, "unknown model_class"),
    (None, {"b_j": torch.ones(5)}, "b_j"),
])
def test_load_model_refuses(tmp_path, hparams, state, match):
    path = _save(_perlof(), tmp_path / "x.ckpt", hparams, state)
    with pytest.raises((ValueError, KeyError), match=match):
        load_model(path)


def test_load_a_checkpoint_of_the_experiments_code(tmp_path):
    """The experiments code (activation_version 2) saves its options at their values of the released model,
    and calls this PERLoF's mono_gelu mono_softplus: read as this PERLoF's model."""
    model = _shaken(_perlof(betas=torch.randn(5)))
    v2 = {**EXPERIMENTAL_HPARAMS, "zero_columns": ["consequence_synonymous_variant"], "activation_version": 2,
          "head_activation": ["tanh", "mono_softplus"]}
    loaded = load_model(_save(model, tmp_path / "v2.ckpt", v2))
    assert list(loaded.hparams.head_activation) == ["tanh", "mono_gelu"]
    assert not set(EXPERIMENTAL_HPARAMS) & set(loaded.hparams)
    x = random_annotations()
    assert torch.equal(_scores(loaded, x), _scores(model, x))


@pytest.mark.parametrize("hparams, match", [
    ({"zero_penalty": 1.0}, "zero_penalty"),
    ({"anchor_mode": "unit"}, "anchor_mode"),
    ({"mono_init": "center"}, "mono_init"),
    ({"activation_version": 2, "head_activation": ["tanh", "mono_gelu"]}, "activation_version 2"),
])
def test_load_refuses_experimental_options(tmp_path, hparams, match):
    with pytest.raises(ValueError, match=match):
        load_model(_save(_perlof(), tmp_path / "x.ckpt", hparams))


# --- leaky tanh and the collapse check ------------------------------------------------------


def test_leaky_tanh_is_monotone_with_a_least_slope():
    z = torch.linspace(-50, 50, 100001, dtype=torch.float64)
    y = leaky_tanh(z)
    slope = (y[1:] - y[:-1]) / (z[1:] - z[:-1])
    assert float(leaky_tanh(torch.zeros(1))) == 0.0
    assert bool((slope > 0).all()) and float(slope.min()) >= LEAKY_TANH_SLOPE - 1e-4


def _saturated(model, bias=50.0):
    """`model` with its head's hidden biases pushed far up: every unit saturated for every variant."""
    with torch.no_grad():
        for layer in model.head.mono:
            layer.bias.fill_(bias)
    return model


def test_head_dead_fraction_and_collapse():
    x = random_annotations()
    raw = x.numpy().astype("float64")  # no annotation_standardize_dict: used as they are
    tanh = {"head_activation": ["tanh", "tanh"]}  # the softplus pair of mono_gelu is never flat on both sides
    healthy = _shaken(_perlof(**tanh))
    assert healthy.head_dead_fraction(x) < 0.5 and not collapse(healthy, raw)["collapsed"]
    dead = _saturated(_shaken(_perlof(**tanh)))
    assert dead.head_dead_fraction(x) == 1.0 and collapse(dead, raw)["collapsed"]
    # leaky tanh never goes flat
    leaky = _saturated(_shaken(_perlof(score_activation="leaky_tanh", head_activation=["leaky_tanh", "leaky_tanh"])))
    assert leaky.head_dead_fraction(x) == 0.0


# --- the shipped configs -----------------------------------------------------------------------
def test_default_config_is_the_models_arguments():
    """configs/genebass_sumstats.yaml: `model` sets every argument of PerlofModel that has no default
    and that a config can set, and only arguments of it; it builds the model over the annotations of
    its `data` (every one in a class)."""
    config = yaml.safe_load(open(REPO / "configs" / "genebass_sumstats.yaml"))
    params = inspect.signature(PerlofModel.__init__).parameters
    required = {n for n, p in params.items() if p.default is inspect.Parameter.empty} - {"self", "annotations", "n_genes"}
    assert required <= set(config["model"]) <= set(params)
    annotations = config["data"]["annotations"]
    model = PerlofModel(
        annotations=annotations, n_genes=3, **config["model"],
        score_signs={s: 1.0 for s in config["model"]["score_columns"]},
        score_transform_stats={s: [0.0, 1.0] for s in config["model"]["score_columns"]},
    )
    assert set(model.monotone_names) == set(config["model"]["score_columns"])
    training = config["training"]
    assert training["early_stopping"]["start_epoch"] == training["checkpoint"]["start_epoch"]
    assert training["checkpoint"]["start_epoch"] <= training["pl_trainer"]["min_epochs"]
