"""The hyperparameter search of the PERLoF architecture: its search space, and the metrics a trial
is scored on. `scripts/hyperopt.py` runs the search (Optuna); this module holds what it computes, so
that it is tested without a cluster.

A trial is an ensemble of `n_seeds` `full` models of one config: each trains on every unit of the
training table, and the val units of `split_train_val` (30% of the genes, the same for every seed)
early-stop and checkpoint it, as for the released model. The trial's score of a variant is the
mean φ of its seeds, as the release's. It is scored on

metrics
    val_pearson        `val_avg_correlation` (the checkpoint metric) of the ensemble on the val units:
                       higher is better; the sampler's objective
    calibration_error  on the val units' rows, the estimator of
                       analysis/calibration/calibration_data.ipynb: per class the pooled calibration
                       slope μ of the observed effect on PERLoF × β₁ (`calibration`; pooled over
                       units unweighted, Σ γ β₁ / Σ β₁², not by 1 / SE(γ)²); the mean |μ − 1|
                       of All, LOFTEE HC and Missense / inframe: lower is better
    shet_abs_rho       gene constraint: |Spearman ρ| between a gene's mean score over its coding SNVs
                       (all classes) and its GeneBayes s_het, on genes outside the training table
                       (`constraint_rho`, rho/All coding): lower is better
and val_mse, `val_MSE` (the training loss's MSE), reported only.

constraints (`feasibility`: a trial is feasible when every one holds; the sampler's constraints)
    calibration   |μ − 1| for All, LOFTEE HC and Missense / inframe, and for Synonymous, whose scores
                  are near 0 and whose slope is noise, |ratio − score| (the pooled observed fraction
                  of the pLoF effect against the mean score), each within its tolerance

selection (`select`), rule "worst_rank" (default): of the feasible trials, the one whose worst rank
over val_pearson, calibration_error and shet_abs_rho is the best (ties: the lower rank sum, then the
lower number). Rule "lexicographic": of the feasible trials, those whose val_pearson is not
distinguishable from the best one's; of these, those whose calibration_error is not distinguishable
from the best one's; of these, the lowest shet_abs_rho. Two trials are distinguishable when a paired
bootstrap over the val units (`unit_stats`; the same resamples for every trial) finds the better one
better in at least 1 − α of the resamples.

The search space (`search_space` of the hyperopt config) maps a parameter name to its spec:

    {type: float, low, high, log}          a number
    {type: int, low, high, log}            an integer
    {type: categorical, choices: [...]}    one of the choices
    {type: layers, n_layers: [lo, hi], width: [...]}   a list of n_layers equal widths
                                           (two Optuna parameters, <name>.n_layers and <name>.width)

and `targets`: the dotted config paths it sets (default: the name itself), e.g. one activation for
both model.score_activation and model.head_activation.
"""

import copy
import math

import numpy as np
import polars as pl
import torch

from perlof.models import score_variants
from perlof.models.base import avg_correlation, avg_mse
from perlof.sumstats_data import make_batch, smart_standardize

# the sampler's objective
OBJECTIVE, DIRECTION = "val_pearson", "maximize"
# the metrics of the selection and their direction (the lexicographic rule takes them in this order)
RANKING = {"val_pearson": "maximize", "calibration_error": "minimize", "shet_abs_rho": "minimize"}

# the classes of the calibration (analysis/calibration/calibration_data.ipynb, CALIB_CLASSES)
ALL = "All"
HC = "LOFTEE HC"
MISSENSE = "Missense / inframe"
SYNONYMOUS = "Synonymous"
CALIBRATION_CLASSES = [ALL, HC, MISSENSE, SYNONYMOUS]
ALL_CODING = "All coding"
# the constraints of `constraint_values`, in order
CONSTRAINTS = [f"calibration/{c}" for c in CALIBRATION_CLASSES]
# the classes of the gene-constraint diagnostics (analysis/gene_constraint/gene_constraint_bias.ipynb)
CONSTRAINT_CLASSES = [HC, MISSENSE, SYNONYMOUS]


# --------------------------------------------------------------------------
# the search space
# --------------------------------------------------------------------------
def _get(config, path):
    for key in path.split("."):
        config = config[key]
    return config


def _set(config, path, value):
    *parents, last = path.split(".")
    for key in parents:
        config = config[key]
    if last not in config:
        raise KeyError(f"the config has no {path}")
    config[last] = value


def _targets(name, spec):
    return spec.get("targets", [name])


def suggest(trial, space) -> dict:
    """{config path: value} of an Optuna trial in `space`."""
    overrides = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "layers":
            n = trial.suggest_int(f"{name}.n_layers", *spec["n_layers"])
            value = [trial.suggest_categorical(f"{name}.width", spec["width"])] * n
        elif kind == "categorical":
            value = trial.suggest_categorical(name, spec["choices"])
        elif kind == "float":
            value = trial.suggest_float(name, spec["low"], spec["high"], log=spec.get("log", False))
        elif kind == "int":
            value = trial.suggest_int(name, spec["low"], spec["high"], log=spec.get("log", False))
        else:
            raise ValueError(f"search space {name}: unknown type {kind!r}")
        for target in _targets(name, spec):
            overrides[target] = value
    return overrides


def distributions(space) -> dict:
    """{Optuna parameter: its distribution} of `space`, the parameters `suggest` asks for."""
    from optuna.distributions import CategoricalDistribution, FloatDistribution, IntDistribution

    out = {}
    for name, spec in space.items():
        kind = spec["type"]
        if kind == "layers":
            out[f"{name}.n_layers"] = IntDistribution(*spec["n_layers"])
            out[f"{name}.width"] = CategoricalDistribution(spec["width"])
        elif kind == "categorical":
            out[name] = CategoricalDistribution(spec["choices"])
        elif kind == "float":
            out[name] = FloatDistribution(spec["low"], spec["high"], log=spec.get("log", False))
        elif kind == "int":
            out[name] = IntDistribution(spec["low"], spec["high"], log=spec.get("log", False))
        else:
            raise ValueError(f"search space {name}: unknown type {kind!r}")
    return out


def in_space(params, space) -> bool:
    """Whether the Optuna parameters `params` (of a trial of another study) are a point of `space`:
    the same parameters, each value within its distribution (e.g. an activation still among the
    choices)."""
    dists = distributions(space)
    if set(params) != set(dists):
        return False
    for name, dist in dists.items():
        try:
            if not dist._contains(dist.to_internal_repr(params[name])):
                return False
        except ValueError:  # a categorical value that is not a choice
            return False
    return True


def apply(config, overrides) -> dict:
    """A copy of `config` with the `overrides` ({dotted path: value}) set; every path must exist."""
    config = copy.deepcopy(config)
    for path, value in overrides.items():
        _set(config, path, copy.deepcopy(value))
    return config


def _one(value):
    """A list of one repeated value (one activation per layer) as that value."""
    if isinstance(value, list) and value and all(v == value[0] for v in value):
        return value[0]
    return value


def base_params(config, space) -> dict:
    """The Optuna parameters of `config` itself (the trial that reproduces it). Raises if `config`
    is not a point of `space`: a layer list of unequal widths, a value outside the range."""
    params = {}
    for name, spec in space.items():
        values = [_get(config, t) for t in _targets(name, spec)]
        kind = spec["type"]
        if kind == "layers":
            if any(v != values[0] for v in values):
                raise ValueError(f"{name}: its targets differ in the config: {values}")
            layers = values[0]
            if not layers or any(w != layers[0] for w in layers):
                raise ValueError(f"{name}: {layers} is not a list of equal widths")
            lo, hi = spec["n_layers"]
            if not lo <= len(layers) <= hi or layers[0] not in spec["width"]:
                raise ValueError(f"{name}: {layers} is outside the search space {spec}")
            params[f"{name}.n_layers"], params[f"{name}.width"] = len(layers), layers[0]
            continue
        values = [_one(v) for v in values]
        if any(v != values[0] for v in values):
            raise ValueError(f"{name}: its targets differ in the config: {values}")
        value = values[0]
        if kind == "categorical":
            ok = value in spec["choices"]
        else:
            ok = spec["low"] <= value <= spec["high"]
        if not ok:
            raise ValueError(f"{name}: {value!r} is outside the search space {spec}")
        params[name] = value
    return params


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def phi(model, df, chunk_size=200_000) -> np.ndarray:
    """φ of `model` for every row of `df` (raw annotations, the model's columns), float64."""
    cols = list(model.hparams.annotations)
    out = []
    for start in range(0, df.height, chunk_size):
        x_raw = df.slice(start, chunk_size).select(cols).to_numpy()
        x, _ = smart_standardize(x_raw, cols, model.hparams.annotation_standardize_dict)
        with torch.no_grad():
            out.append(score_variants(model, torch.tensor(x, dtype=torch.float32)).double().numpy())
    return np.concatenate(out) if out else np.zeros(0)


# --------------------------------------------------------------------------
# objectives: the val metrics
# --------------------------------------------------------------------------
def val_metrics(val_df, score) -> dict:
    """val_pearson and val_mse (`avg_correlation`, `avg_mse`: the metrics training logs as
    val_avg_correlation and val_MSE) of `score` [rows of `val_df`, the val units' rows of the
    training table], with the units' data anchors as β1."""
    df = val_df.with_columns(_score=pl.Series(np.asarray(score, dtype=np.float64))).sort("unit", "id")
    units = df["unit"].unique(maintain_order=True).to_list()
    batch = make_batch(df, units, [], weighted_mask=False)
    scores = torch.zeros_like(batch["phenotypes"])
    scores[batch["variant_sample_idx"], batch["variant_gene_idx"]] = torch.tensor(df["_score"].to_numpy(), dtype=torch.float32)
    args = (scores, batch["phenotypes"], batch["phenotype_mask"], batch["beta1"])
    return {
        "val_pearson": float(avg_correlation(*args)),
        "val_mse": float(avg_mse(*args, batch["weight"])),
    }


def unit_pearson(val_df, score) -> pl.DataFrame:
    """Per val unit (unit, pearson) the Pearson r of β̂·sign(β₁) and `score` [rows of `val_df`],
    NaN for a unit of fewer than 2 rows: `avg_correlation` (val_pearson) is their mean."""
    df = val_df.select("unit", "beta", "beta1").with_columns(score=pl.Series(np.asarray(score, dtype=np.float64)))
    return (
        df.group_by("unit")
        .agg(pearson=pl.corr(pl.col("beta") * pl.col("beta1").sign(), "score"), n=pl.len())
        .with_columns(pearson=pl.when(pl.col("n") >= 2).then(pl.col("pearson")).otherwise(None).fill_nan(None))
        .select("unit", "pearson")
        .sort("unit")
    )


# --------------------------------------------------------------------------
# calibration
# --------------------------------------------------------------------------
def _has(columns, *cols):
    present = [c for c in cols if c in columns]
    if not present:
        return pl.lit(False)
    return pl.any_horizontal(pl.col(c).cast(pl.Float64).fill_null(0) == 1 for c in present)


def calibration_class(columns) -> pl.Expr:
    """The consequence class of calibration_data.ipynb (first match wins); "missense / inframe" and
    "synonymous" as there, by their labels here."""
    h = lambda *c: _has(columns, *c)  # noqa: E731
    return (
        pl.when(h("loftee_hc")).then(pl.lit(HC))
        .when(h("loftee_lc")).then(pl.lit("LOFTEE LC"))
        .when(h("consequence_stop_gained", "consequence_frameshift_variant",
                "consequence_splice_acceptor_variant", "consequence_splice_donor_variant")).then(pl.lit("PTV, not LOFTEE"))
        .when(h("consequence_missense_variant", "consequence_inframe_deletion", "consequence_inframe_insertion",
                "consequence_protein_altering_variant", "consequence_start_lost", "consequence_stop_lost")).then(pl.lit(MISSENSE))
        .when(h("consequence_splice_region_variant", "consequence_splice_donor_region_variant")).then(pl.lit("splice region"))
        .when(h("consequence_synonymous_variant")).then(pl.lit(SYNONYMOUS))
        .otherwise(pl.lit("other"))
    )


def _anchor(hc_rows, min_anchor_variants):
    """Per unit β₁, the mean β̂ of its HC rows, and its standard error (sd / √n), for the units with
    at least `min_anchor_variants` HC rows (calibration_data.ipynb: `all_hc_anchor`, unweighted; a
    row of the training table is one allele)."""
    return (
        hc_rows.group_by("unit")
        .agg(beta1=pl.col("beta").mean(), beta1_se=pl.col("beta").std(ddof=1) / pl.len().sqrt(), n_hc=pl.len())
        .filter(pl.col("n_hc") >= min_anchor_variants)
    )


def _unit_slopes(rows) -> pl.DataFrame:
    """Per unit of `rows` (unit, slope, slope_se, beta1): γ, the unweighted slope of β̂ on the score
    through the origin, its standard error and the unit's anchor (calibration_data.ipynb: `score_slopes`)."""
    s, b = pl.col("score"), pl.col("beta")
    return rows.group_by("unit").agg(
        slope=(b * s).sum() / (s**2).sum(),
        slope_se=(s**2 * pl.col("SE") ** 2).sum().sqrt() / (s**2).sum(),
        beta1=pl.col("beta1").first(),
    ).filter(pl.col("slope_se") > 0).sort("unit")


def _pooled_mu(rows):
    """μ = Σ γ β₁ / Σ β₁² over the units of `rows`, unweighted: every unit counts the same, not by
    1 / SE(γ)² (calibration_data.ipynb's `mu_with_ci` weights by it); and the number of units."""
    per_unit = _unit_slopes(rows)
    return float((per_unit["slope"] * per_unit["beta1"]).sum() / (per_unit["beta1"] ** 2).sum()), per_unit.height


def _pooled_ratio(rows):
    """(ratio, score): the IVW pooled β̂ / β₁, Σ w β̂ β₁ / Σ w (β₁² − v1), and the mean score
    weighted like its uncorrected denominator (analysis/_shared/calibration_plots.py: `pooled_ratio`)."""
    w = 1 / rows["SE"] ** 2
    b1, v1 = rows["beta1"], rows["beta1_se"].fill_null(0) ** 2
    ratio = (w * rows["beta"] * b1).sum() / (w * (b1**2 - v1)).sum()
    score = (w * b1**2 * rows["score"]).sum() / (w * b1**2).sum()
    return float(ratio), float(score)


def _calibration_rows(val_df, score, min_anchor_variants) -> dict:
    """{class: its rows of `val_df` with `score` and the unit's anchor as beta1 (beta1_se)}, as
    calibration_data.ipynb (`cal_vars_all_hc_anchor`, WEIGHTED = False): Missense / inframe and
    Synonymous against the unit's all-HC anchor; LOFTEE HC and All against the anchor of a random
    half of its HC rows, evaluated on the other half (All: every row but the anchor half)."""
    df = val_df.with_columns(
        score=pl.Series(np.asarray(score, dtype=np.float64)),
        cls=calibration_class(val_df.columns),
        anchor_half=pl.col("id").hash(seed=0) % 2 == 0,
    )
    is_hc = pl.col("cls") == HC
    anchor_all = _anchor(df.filter(is_hc), min_anchor_variants)
    anchor_half = _anchor(df.filter(is_hc & pl.col("anchor_half")), min_anchor_variants)
    # the unit's β1 of the training table is replaced by the anchor of the calibration
    rows = {
        ALL: df.filter(~is_hc | ~pl.col("anchor_half")).drop("beta1").join(anchor_half, on="unit"),
        HC: df.filter(is_hc & ~pl.col("anchor_half")).drop("beta1").join(anchor_half, on="unit"),
        MISSENSE: df.filter(pl.col("cls") == MISSENSE).drop("beta1").join(anchor_all, on="unit"),
        SYNONYMOUS: df.filter(pl.col("cls") == SYNONYMOUS).drop("beta1").join(anchor_all, on="unit"),
    }
    return rows


def calibration(val_df, score, min_anchor_variants=10) -> dict:
    """Calibration of `score` on `val_df` (the val units' rows of the training table) per class
    (`_calibration_rows`): {mu/<class>, ratio/<class>, score/<class>, n_units/<class>}, μ of
    `_pooled_mu`, the pooled ratio and mean score of `_pooled_ratio`."""
    out = {}
    for cls, r in _calibration_rows(val_df, score, min_anchor_variants).items():
        if r.height == 0:
            out.update({f"mu/{cls}": math.nan, f"ratio/{cls}": math.nan, f"score/{cls}": math.nan, f"n_units/{cls}": 0})
            continue
        out[f"mu/{cls}"], out[f"n_units/{cls}"] = _pooled_mu(r)
        out[f"ratio/{cls}"], out[f"score/{cls}"] = _pooled_ratio(r)
    return out


# the classes of calibration_error
CALIBRATION_ERROR_CLASSES = [ALL, HC, MISSENSE]


def calibration_error(metrics) -> float:
    """The mean |μ − 1| of `CALIBRATION_ERROR_CLASSES` (NaN if one is NaN)."""
    return float(np.mean([abs(metrics[f"mu/{cls}"] - 1) for cls in CALIBRATION_ERROR_CLASSES]))


def unit_stats(val_df, score, min_anchor_variants=10) -> pl.DataFrame:
    """Per val unit what val_pearson and calibration_error are pooled from, for the bootstrap of
    `select`: unit, pearson (`unit_pearson`), and per class of `CALIBRATION_ERROR_CLASSES` its
    slope, slope_se and beta1 (`_unit_slopes`; null where the unit has none) as
    slope/<class>, slope_se/<class>, beta1/<class>."""
    out = unit_pearson(val_df, score)
    for cls, rows in _calibration_rows(val_df, score, min_anchor_variants).items():
        if cls not in CALIBRATION_ERROR_CLASSES:
            continue
        slopes = _unit_slopes(rows) if rows.height else pl.DataFrame(
            schema={"unit": out["unit"].dtype, "slope": pl.Float64, "slope_se": pl.Float64, "beta1": pl.Float64})
        out = out.join(slopes.rename({c: f"{c}/{cls}" for c in ("slope", "slope_se", "beta1")}), on="unit", how="left")
    return out


# --------------------------------------------------------------------------
# gene constraint
# --------------------------------------------------------------------------
def constraint_class(columns) -> pl.Expr:
    """The consequence class of gene_constraint_bias.ipynb (first match wins; LOFTEE LC, other PTVs
    and splice region variants are "other", only in All coding)."""
    h = lambda *c: _has(columns, *c)  # noqa: E731
    return (
        pl.when(h("loftee_hc")).then(pl.lit(HC))
        .when(h("loftee_lc", "consequence_stop_gained", "consequence_frameshift_variant",
                "consequence_splice_acceptor_variant", "consequence_splice_donor_variant")).then(pl.lit("other"))
        .when(h("consequence_missense_variant", "consequence_inframe_deletion", "consequence_inframe_insertion",
                "consequence_protein_altering_variant", "consequence_start_lost", "consequence_stop_lost")).then(pl.lit(MISSENSE))
        .when(h("consequence_splice_region_variant", "consequence_splice_donor_region_variant")).then(pl.lit("other"))
        .when(h("consequence_synonymous_variant")).then(pl.lit(SYNONYMOUS))
        .otherwise(pl.lit("other"))
    )


def constraint_rho(snvs, score, min_variants=3) -> dict:
    """Spearman ρ between a gene's mean `score` and its s_het, over the genes of `snvs` (region,
    cls, shet: one row per coding SNV): rho/All coding (every SNV of the gene), and per class
    (a gene with at least `min_variants` SNVs of it), as gene_constraint_bias.ipynb.
    {rho/<class>, n_genes/<class>}."""
    df = snvs.select("region", "cls", "shet").with_columns(score=pl.Series(np.asarray(score, dtype=np.float64)))
    groups = [(ALL_CODING, df)] + [(cls, df.filter(pl.col("cls") == cls)) for cls in CONSTRAINT_CLASSES]
    out = {}
    for cls, d in groups:
        genes = (
            d.group_by("region")
            .agg(mean=pl.col("score").mean(), shet=pl.col("shet").first(), n=pl.len())
            .filter(pl.col("n") >= min_variants)
        )
        out[f"rho/{cls}"] = float(genes.select(pl.corr("mean", "shet", method="spearman")).item()) if genes.height > 2 else math.nan
        out[f"n_genes/{cls}"] = genes.height
    return out


# --------------------------------------------------------------------------
# feasibility and selection
# --------------------------------------------------------------------------
def constraint_values(metrics, feasibility) -> dict:
    """{name: value}, the trial feasible when every value is <= 0 (Optuna's constraints): each
    deviation minus its tolerance in `feasibility` (calibration_slope, synonymous). A
    deviation that could not be computed (NaN) is infeasible."""
    deviations = {
        **{f"calibration/{cls}": (abs(metrics[f"mu/{cls}"] - 1), feasibility["calibration_slope"]) for cls in (ALL, HC, MISSENSE)},
        f"calibration/{SYNONYMOUS}": (abs(metrics[f"ratio/{SYNONYMOUS}"] - metrics[f"score/{SYNONYMOUS}"]), feasibility["synonymous"]),
    }
    assert list(deviations) == CONSTRAINTS
    return {name: (d - tol if math.isfinite(d) else math.inf) for name, (d, tol) in deviations.items()}


def calibration_from_unit_stats(stats) -> dict:
    """{mu/<class>} of `CALIBRATION_ERROR_CLASSES` pooled from `unit_stats` (unweighted, as
    `_pooled_mu`): recomputes the calibration of a trial run when it was pooled otherwise (by
    1 / SE(γ)²), from its val_units.parquet."""
    pooled = _boot_metrics(stats, np.ones((1, stats.height), dtype=int), per_class=True)
    return {f"mu/{cls}": float(pooled[f"mu/{cls}"][0]) for cls in CALIBRATION_ERROR_CLASSES}


def _boot_metrics(stats, counts, per_class=False) -> dict:
    """{val_pearson, calibration_error}: [n_boot] of `stats` (`unit_stats`, the units in the order of
    `counts`) on each bootstrap resample, `counts` [n_boot, units] the times it draws each unit."""
    counts = counts.astype(np.float64)
    r = stats["pearson"].to_numpy().astype(np.float64)
    ok = np.isfinite(r)
    out = {"val_pearson": (counts[:, ok] @ r[ok]) / counts[:, ok].sum(axis=1)}
    errors = []
    for cls in CALIBRATION_ERROR_CLASSES:
        slope, se, b1 = (stats[f"{c}/{cls}"].to_numpy().astype(np.float64) for c in ("slope", "slope_se", "beta1"))
        ok = np.isfinite(slope) & np.isfinite(se) & np.isfinite(b1) & (se > 0)
        with np.errstate(invalid="ignore", divide="ignore"):  # unweighted, as `_pooled_mu`
            mu = (counts[:, ok] @ (slope[ok] * b1[ok])) / (counts[:, ok] @ (b1[ok] ** 2))
        errors.append(np.abs(mu - 1))
        if per_class:
            out[f"mu/{cls}"] = mu
    out["calibration_error"] = np.mean(errors, axis=0)
    return out


def worst_rank_table(trials) -> pl.DataFrame:
    """The feasible `trials` (dicts with number, feasible and the metrics of `RANKING`) ranked on
    each metric of `RANKING` (1 = best; ties share the better rank), with worst_rank, a trial's
    largest rank over the metrics, and rank_sum; sorted by worst_rank, then rank_sum, then number:
    the first row is the trial of `select`'s rule "worst_rank"."""
    pool = [t for t in trials if t["feasible"]]
    df = pl.DataFrame([{"number": t["number"], **{m: float(t[m]) for m in RANKING}} for t in pool],
                      schema={"number": pl.Int64, **{m: pl.Float64 for m in RANKING}})
    df = df.with_columns(
        pl.col(m).rank("min", descending=direction == "maximize").cast(pl.Int64).alias(f"rank/{m}")
        for m, direction in RANKING.items()
    )
    ranks = [f"rank/{m}" for m in RANKING]
    return df.with_columns(worst_rank=pl.max_horizontal(ranks), rank_sum=pl.sum_horizontal(ranks)).sort(
        "worst_rank", "rank_sum", "number")


def select(trials, stats, rule="worst_rank", n_boot=2000, alpha=0.05, seed=0):
    """The selected trial among `trials` (dicts with number, feasible and the metrics of `RANKING`),
    only feasible trials considered:

    rule "worst_rank" (default): the trial whose worst rank over the metrics of `RANKING` is the
        best (`worst_rank_table`; ties: the lower rank sum, then the lower number). A trial must do
        well on every metric; no metric's scale matters. `stats` is not used.
    rule "lexicographic": `_select_lexicographic` (paired bootstrap over the val units, `stats`).

    (selected trial or None if none is feasible, {step: the trial numbers kept after it, in order});
    for "worst_rank" one step, "worst_rank": every feasible trial, best first."""
    pool = [t for t in trials if t["feasible"]]
    if not pool:
        return None, {}
    if rule == "worst_rank":
        order = worst_rank_table(pool)["number"].to_list()
        by_number = {t["number"]: t for t in pool}
        return by_number[order[0]], {"worst_rank": order}
    if rule == "lexicographic":
        return _select_lexicographic(pool, stats, n_boot, alpha, seed)
    raise ValueError(f"unknown selection rule {rule!r}")


def _select_lexicographic(pool, stats, n_boot, alpha, seed):
    """`select` with rule "lexicographic", by `RANKING`: of the feasible trials (`pool`), keep those not distinguishable from the
    best in val_pearson, then of these those not distinguishable from the best in
    calibration_error, then take the lowest shet_abs_rho (ties: the lower number). A trial is
    distinguishable from (worse than) the best when, over `n_boot` bootstrap resamples of the val
    units (seeded; the same for every trial, so the comparison is paired), the best is strictly
    better in at least 1 − `alpha` of them. `stats`: {number: its `unit_stats`}; the units are the
    same for every trial.

    (selected trial or None if none is feasible, {metric: the numbers kept after it})."""
    units = stats[pool[0]["number"]]["unit"]
    for t in pool:
        assert stats[t["number"]]["unit"].equals(units), f"trial {t['number']}: other val units"
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(len(units), np.full(len(units), 1 / len(units)), size=n_boot)
    boot = {t["number"]: _boot_metrics(stats[t["number"]], counts) for t in pool}
    kept = {}
    for metric, direction in RANKING.items():
        sign = 1 if direction == "minimize" else -1
        best = min(pool, key=lambda t: (sign * t[metric], t["number"]))
        if metric in ("val_pearson", "calibration_error"):
            b = sign * boot[best["number"]][metric]
            pool = [t for t in pool if np.mean(b < sign * boot[t["number"]][metric]) < 1 - alpha]
        else:
            pool = [best]
        kept[metric] = [t["number"] for t in pool]
    return pool[0], kept
