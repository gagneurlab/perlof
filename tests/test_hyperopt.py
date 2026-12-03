"""The hyperparameter search (src/perlof/hyperopt.py, scripts/hyperopt.py): the search space and the
base config's trial, the metrics a trial is scored on, the selection, and a two-trial study on the
synthetic table."""

import copy
import importlib.util
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import optuna
import polars as pl
import pytest
import torch
import yaml

from perlof import hyperopt
from perlof.models.base import avg_correlation

from conftest import ANNOTATIONS, MODEL_CONFIG, TRAINING_CONFIG, random_annotations, training_table

pytest.importorskip("optuna")
SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"

SPACE = {
    "model.score_hidden": {"type": "layers", "n_layers": [1, 3], "width": [8, 16]},
    "model.ctx_hidden": {"type": "layers", "n_layers": [1, 3], "width": [4, 8]},
    "mono_activation": {
        "type": "categorical",
        "choices": ["tanh", "leaky_tanh"],
        "targets": ["model.score_activation", "model.head_activation"],
    },
    "model.mono_dropout": {"type": "float", "low": 0.0, "high": 0.4},
    "model.optimizer.lr": {"type": "float", "low": 1e-4, "high": 1e-2, "log": True},
    "training.gene_batch_size": {"type": "categorical", "choices": [2, 4, 8]},
}


def _base():
    model = {**copy.deepcopy(MODEL_CONFIG), "head_activation": ["tanh", "tanh"]}
    return {"seed": 1000, "model": model, "training": copy.deepcopy(TRAINING_CONFIG)}


# --- the search space --------------------------------------------------------------------------
def test_base_params_reproduce_the_base_config():
    base = _base()
    params = hyperopt.base_params(base, SPACE)
    assert params["model.ctx_hidden.n_layers"] == 2 and params["model.ctx_hidden.width"] == 8
    assert params["mono_activation"] == "tanh"
    config = hyperopt.apply(base, hyperopt.suggest(optuna.trial.FixedTrial(params), SPACE))
    # the per-layer activation list comes back as the one string, which the model reads the same
    assert config["model"].pop("head_activation") == "tanh"
    base["model"].pop("head_activation")
    assert config == base


def test_suggest_sets_every_target():
    params = {**hyperopt.base_params(_base(), SPACE), "model.score_hidden.n_layers": 3, "model.score_hidden.width": 16,
              "mono_activation": "leaky_tanh"}
    overrides = hyperopt.suggest(optuna.trial.FixedTrial(params), SPACE)
    assert overrides["model.score_hidden"] == [16, 16, 16]
    assert overrides["model.score_activation"] == overrides["model.head_activation"] == "leaky_tanh"


@pytest.mark.parametrize("change, match", [
    (lambda c: c["model"].update(ctx_hidden=[8, 4]), "equal widths"),
    (lambda c: c["model"].update(score_hidden=[32]), "outside"),
    (lambda c: c["model"].update(score_activation="leaky_tanh"), "differ"),
    (lambda c: c["model"]["optimizer"].update(lr=0.5), "outside"),
])
def test_base_params_refuses_a_config_outside_the_space(change, match):
    base = _base()
    change(base)
    with pytest.raises(ValueError, match=match):
        hyperopt.base_params(base, SPACE)


def test_apply_refuses_an_unknown_path():
    with pytest.raises(KeyError):
        hyperopt.apply(_base(), {"model.no_such_option": 1})


# --- the metrics -------------------------------------------------------------------------------
def test_val_metrics_are_the_training_metrics():
    df = training_table(n_genes=6)
    score = np.random.default_rng(0).uniform(0, 1, df.height)
    m = hyperopt.val_metrics(df, score)
    # by hand: per unit Pearson r(β̂ · sign(β1), score) and the w-weighted MSE of β̂ − β1 · score
    d = df.with_columns(s=pl.Series(score))
    r, mse = [], []
    for _, u in d.group_by("unit"):
        y = u["beta"].to_numpy() * np.sign(u["beta1"][0])
        r.append(np.corrcoef(y, u["s"].to_numpy())[0, 1])
        w = u["w"].to_numpy()
        mse.append((w * (u["beta"].to_numpy() - u["beta1"][0] * u["s"].to_numpy()) ** 2).sum() / w.sum())
    assert m["val_pearson"] == pytest.approx(np.mean(r), abs=1e-5)
    assert m["val_mse"] == pytest.approx(np.mean(mse), rel=1e-5)


def _calibration_table(n_units=8, per_unit=60, seed=0):
    """Units whose effects are exactly β1_true · score (+ tiny noise): μ = 1 in every class."""
    rng = np.random.default_rng(seed)
    rows = []
    for j in range(n_units):
        b1 = rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)
        x = random_annotations(per_unit, seed=seed + j).numpy()
        hc = x[:, ANNOTATIONS.index("loftee_hc")]
        syn = x[:, ANNOTATIONS.index("consequence_synonymous_variant")]
        score = np.where(hc == 1, 1.0, np.where(syn == 1, rng.uniform(0.0, 0.1, per_unit), rng.uniform(0.1, 0.9, per_unit)))
        beta = b1 * score + rng.normal(scale=1e-4, size=per_unit)
        for v in range(per_unit):
            rows.append({"id": j * 1000 + v, "region": f"G{j}", "unit": f"G{j}|t", "beta": beta[v], "SE": 0.1, "w": 100.0,
                         "beta1": 0.0, "score": score[v], **{a: float(x[v, i]) for i, a in enumerate(ANNOTATIONS)}})
    return pl.DataFrame(rows)


def test_calibration_of_a_calibrated_score():
    df = _calibration_table()
    m = hyperopt.calibration(df.drop("score"), df["score"].to_numpy(), min_anchor_variants=5)
    for cls in hyperopt.CALIBRATION_CLASSES:
        assert m[f"n_units/{cls}"] > 0
        assert m[f"mu/{cls}"] == pytest.approx(1.0, abs=0.01), cls
    assert m[f"ratio/{hyperopt.SYNONYMOUS}"] == pytest.approx(m[f"score/{hyperopt.SYNONYMOUS}"], abs=0.01)
    # half the score: μ doubles where it is not the anchor
    half = hyperopt.calibration(df.drop("score"), 0.5 * df["score"].to_numpy(), min_anchor_variants=5)
    assert half[f"mu/{hyperopt.MISSENSE}"] == pytest.approx(2.0, abs=0.02)
    assert half[f"mu/{hyperopt.HC}"] == pytest.approx(2.0, abs=0.02)


def test_calibration_drops_units_with_too_few_anchor_variants():
    df = _calibration_table()
    m = hyperopt.calibration(df.drop("score"), df["score"].to_numpy(), min_anchor_variants=1000)
    assert all(m[f"n_units/{cls}"] == 0 and math.isnan(m[f"mu/{cls}"]) for cls in hyperopt.CALIBRATION_CLASSES)


def test_constraint_rho():
    genes = [f"G{g}" for g in range(20)]
    snvs = pl.DataFrame({
        "region": [g for g in genes for _ in range(6)],
        "cls": [hyperopt.MISSENSE, hyperopt.SYNONYMOUS] * 60,
        "shet": [float(g) for g in range(20) for _ in range(6)],
    })
    rising = np.repeat(np.arange(20, dtype=float), 6)
    m = hyperopt.constraint_rho(snvs, rising)
    assert m[f"rho/{hyperopt.ALL_CODING}"] == pytest.approx(1.0) and m[f"n_genes/{hyperopt.ALL_CODING}"] == 20
    assert m[f"rho/{hyperopt.MISSENSE}"] == pytest.approx(1.0)
    assert m[f"n_genes/{hyperopt.HC}"] == 0 and math.isnan(m[f"rho/{hyperopt.HC}"])


def test_constraint_values():
    tol = {"calibration_slope": 0.2, "synonymous": 0.05}
    metrics = {**{f"mu/{c}": 1.1 for c in hyperopt.CALIBRATION_CLASSES}, f"ratio/{hyperopt.SYNONYMOUS}": 0.03,
               f"score/{hyperopt.SYNONYMOUS}": 0.01}
    c = hyperopt.constraint_values(metrics, tol)
    assert list(c) == hyperopt.CONSTRAINTS and all(v <= 0 for v in c.values())
    c = hyperopt.constraint_values({**metrics, f"mu/{hyperopt.MISSENSE}": 1.5, f"mu/{hyperopt.HC}": math.nan}, tol)
    assert c[f"calibration/{hyperopt.MISSENSE}"] == pytest.approx(0.3) and c[f"calibration/{hyperopt.HC}"] == math.inf


def test_unit_stats_pool_to_the_trial_metrics():
    """The per-unit stats, pooled over every unit once, are val_pearson and calibration_error."""
    df = _calibration_table()
    score = df["score"].to_numpy() * np.random.default_rng(1).uniform(0.5, 1.5, df.height)
    df = df.drop("score").with_columns(beta1=pl.col("beta").abs().mean().over("unit"))
    stats = hyperopt.unit_stats(df, score, min_anchor_variants=5)
    metrics = hyperopt.calibration(df, score, min_anchor_variants=5)
    pooled = hyperopt._boot_metrics(stats, np.ones((1, stats.height), dtype=int))
    assert pooled["val_pearson"][0] == pytest.approx(hyperopt.val_metrics(df, score)["val_pearson"], abs=1e-5)
    assert pooled["calibration_error"][0] == pytest.approx(hyperopt.calibration_error(metrics), rel=1e-9)


def _stats(pearson, mu, trial, n_units=40):
    """unit_stats of a trial: each unit's Pearson `pearson` and slope `mu` (× β1), + the units' noise
    (sd 0.05, the same for every trial: the units differ) + the trial's own (sd 0.02)."""
    units, own = np.random.default_rng(0), np.random.default_rng(100 + trial)
    noise = lambda: 0.05 * units.normal(size=n_units) + 0.02 * own.normal(size=n_units)  # noqa: E731
    out = {"unit": [f"G{u}" for u in range(n_units)], "pearson": pearson + noise()}
    for cls in hyperopt.CALIBRATION_ERROR_CLASSES:
        out[f"slope/{cls}"] = mu + noise()
        out[f"slope_se/{cls}"] = np.ones(n_units)
        out[f"beta1/{cls}"] = np.ones(n_units)
    return pl.DataFrame(out)


def _t(number, pearson, mu, rho, feasible=True):
    return {"number": number, "feasible": feasible, "val_pearson": pearson, "calibration_error": abs(mu - 1),
            "shet_abs_rho": rho}


def test_select_ranks_pearson_then_calibration_then_shet():
    spec = {
        0: (0.300, 1.30, 0.30),  # the best Pearson; worse calibrated
        1: (0.299, 1.00, 0.25),  # Pearson indistinguishable from 0, the best calibration
        2: (0.298, 1.01, 0.10),  # indistinguishable in Pearson and calibration, the lowest ρ: selected
        3: (0.200, 1.00, 0.00),  # clearly lower Pearson: out, however good its ρ
        4: (0.400, 1.00, 0.00),  # better than all, but infeasible
    }
    # the paired bootstrap sees through the units' noise, shared by the trials, to the trials' own
    stats = {n: _stats(p, mu, n) for n, (p, mu, _) in spec.items()}
    trials = [_t(n, p, mu, rho, feasible=n != 4) for n, (p, mu, rho) in spec.items()]
    chosen, kept = hyperopt.select(trials, stats, rule="lexicographic", n_boot=500)
    assert kept == {"val_pearson": [0, 1, 2], "calibration_error": [1, 2], "shet_abs_rho": [2]}
    assert chosen["number"] == 2
    # Pearson decides alone when it separates the trials
    stats[1], stats[2] = _stats(0.28, 1.00, 1), _stats(0.27, 1.01, 2)
    trials[1]["val_pearson"], trials[2]["val_pearson"] = 0.28, 0.27
    assert hyperopt.select(trials, stats, rule="lexicographic", n_boot=500)[0]["number"] == 0
    assert hyperopt.select([trials[4]], {4: stats[4]}) == (None, {})
    assert hyperopt.select([trials[4]], {4: stats[4]}, rule="lexicographic") == (None, {})


# --- a study on the synthetic table ------------------------------------------------------------
def test_study(tmp_path):
    """prepare, a worker for two trials (trial 0 the base config, two seeds each), summary."""
    table = tmp_path / "training_table.parquet"
    training_table().write_parquet(table)
    # the gene-constraint genes: other genes than the table's, all their variants coding
    x = random_annotations(40 * 10, seed=99).numpy()
    annotation = pl.DataFrame({"id": np.arange(400), "region": [f"OTHER{g:02d}" for g in range(40) for _ in range(10)],
                               **{a: x[:, i] for i, a in enumerate(ANNOTATIONS)}})
    annotation.write_parquet(tmp_path / "annotation.parquet")
    pl.DataFrame({"ensg": [f"OTHER{g:02d}" for g in range(40)], "post_mean": np.linspace(0, 1, 40)}).write_csv(
        tmp_path / "shet.tsv", separator="\t")

    base = _base()
    base["training"]["pl_trainer"].update(max_epochs=2, min_epochs=2)
    (tmp_path / "base.yaml").write_text(yaml.safe_dump(base))
    hcfg = {
        "study_name": "test", "base_config": str(tmp_path / "base.yaml"), "training_table": str(table),
        "n_trials": 2, "n_seeds": 2, "sampler": {"seed": 0, "n_startup_trials": 5},
        "feasibility": {"calibration_slope": 100.0, "synonymous": 100.0, "min_anchor_variants": 2},
        "constraint_genes": {"shet_file": str(tmp_path / "shet.tsv"), "annotation_file": str(tmp_path / "annotation.parquet"),
                             "n_genes": 30, "max_snvs_per_gene": 8, "seed": 0},
        "wandb": None, "search_space": SPACE,
    }
    (tmp_path / "hyperopt.yaml").write_text(yaml.safe_dump(hcfg))
    study = tmp_path / "study"
    run = lambda *a: subprocess.run([sys.executable, str(SCRIPTS / "hyperopt.py"), *a], check=True,  # noqa: E731
                                    capture_output=True, text=True)
    run("prepare", "--config", str(tmp_path / "hyperopt.yaml"), "--study-dir", str(study))
    snvs = pl.read_parquet(study / "constraint_snvs.parquet")
    assert snvs["region"].n_unique() == 30 and snvs.group_by("region").len()["len"].max() == 8
    run("worker", "--study-dir", str(study))
    run("summary", "--study-dir", str(study))

    trials = pl.read_parquet(study / "trials.parquet")
    assert trials["state"].to_list() == ["COMPLETE", "COMPLETE"] and trials["feasible"].all()
    assert {"val_pearson", "val_mse", "calibration_error", "shet_abs_rho", "seed1/val_mse", f"rho/{hyperopt.ALL_CODING}", f"mu/{hyperopt.ALL}"} <= set(trials.columns)
    # trial 0 is the base config, its seeds base seed + k
    seed1 = yaml.safe_load(open(study / "trials" / "trial_0000" / "seed1" / "config.yaml"))
    assert seed1["seed"] == 1001 and seed1["model"]["ctx_hidden"] == base["model"]["ctx_hidden"]
    units = pl.read_parquet(study / "trials" / "trial_0001" / "val_units.parquet")
    assert {"unit", "pearson", f"slope/{hyperopt.HC}"} <= set(units.columns)
    selected = yaml.safe_load(open(study / "selected_config.yaml"))
    assert set(selected) == set(base)

    # a new study from this one's trials: trial 0 stays the base config, nothing is trained again
    study2 = tmp_path / "study2"
    run("prepare", "--config", str(tmp_path / "hyperopt.yaml"), "--study-dir", str(study2), "--import-from", str(study))
    run("summary", "--study-dir", str(study2))
    imported = pl.read_parquet(study2 / "trials.parquet")
    assert imported["imported_number"].to_list() == [0, 1] and imported["state"].to_list() == ["COMPLETE", "COMPLETE"]
    assert imported["val_pearson"].to_list() == trials["val_pearson"].to_list()
    assert (study2 / "trials" / "trial_0001").resolve() == (study / "trials" / "trial_0001").resolve()


def test_in_space():
    params = {"model.ctx_hidden.n_layers": 2, "model.ctx_hidden.width": 8, "model.ctx_dropout": 0.1}
    space = {"model.ctx_hidden": {"type": "layers", "n_layers": [1, 3], "width": [4, 8]},
             "model.ctx_dropout": {"type": "float", "low": 0.0, "high": 0.4}}
    assert hyperopt.in_space(params, space)
    assert not hyperopt.in_space({**params, "model.ctx_hidden.width": 16}, space)  # not a choice any more
    assert not hyperopt.in_space({**params, "model.ctx_dropout": 0.5}, space)
    assert not hyperopt.in_space({k: v for k, v in params.items() if k != "model.ctx_dropout"}, space)


def test_calibration_from_unit_stats_is_the_trial_calibration():
    df = _calibration_table()
    score = df["score"].to_numpy() * np.random.default_rng(2).uniform(0.5, 1.5, df.height)
    df = df.drop("score")
    stats = hyperopt.unit_stats(df, score, min_anchor_variants=5)
    metrics = hyperopt.calibration(df, score, min_anchor_variants=5)
    for key, mu in hyperopt.calibration_from_unit_stats(stats).items():
        assert mu == pytest.approx(metrics[key], rel=1e-9), key


def test_select_worst_rank():
    """The best worst rank wins over a trial best on one metric and poor on another."""
    trials = [
        _t(0, 0.30, 1.20, 0.40),  # best Pearson, worst calibration and ρ: worst rank 4
        _t(1, 0.29, 1.05, 0.20),  # 2nd on all three: worst rank 2, selected
        _t(2, 0.28, 1.04, 0.30),  # ranks 3, 1, 3
        _t(3, 0.27, 1.10, 0.10),  # ranks 4, 3, 1
        _t(4, 0.31, 1.01, 0.01, feasible=False),  # best on all, infeasible: left out
    ]
    chosen, kept = hyperopt.select(trials, {})
    assert chosen["number"] == 1
    assert kept["worst_rank"] == [1, 2, 3, 0]
    table = hyperopt.worst_rank_table(trials)
    assert table.filter(pl.col("number") == 0)["worst_rank"].item() == 4
    # a tie in worst rank goes to the lower rank sum
    tie = [_t(0, 0.30, 1.05, 0.30), _t(1, 0.29, 1.04, 0.20), _t(2, 0.28, 1.06, 0.10)]
    assert hyperopt.select(tie, {})[0]["number"] == 1
