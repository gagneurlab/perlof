"""Exact solutions of the summary-statistic objective for a linear phi network.

With ``phi(x) = x.w + b`` and the anchors beta1 fixed (as `DeepSet` keeps them), the
loss `DeepSet.training_step` computes on a `make_batch_sumstats` batch,

    L = 1/G sum_j 1/W_j sum_{k in j} w_k (bhat_k - beta1_j phi(x_k) - bias_j)^2,

is a weighted least-squares problem. With ``t_k = bhat_k / beta1_j``,

    L = sum_k omega_k (t_k - x_k.w - c_j)^2,    omega_k = w_k beta1_j^2 / (G W_j),

and one free intercept ``c_j = b + bias_j / beta1_j`` per gene. Minimising over the
c_j subtracts the omega-weighted gene means from t and x (`sumstat_design`), leaving a
weighted regression without intercept. Adam's coupled weight decay lambda adds
``lambda/2 |w|^2`` (bias terms are not decayed), so `ridge` at lambda is exactly the
optimum an Adam run with ``weight_decay: lambda`` converges to. Elastic net adds an L1
term the training code does not have; it is fitted with sklearn's `enet_path` on the
same objective, whose penalties translate as ``lam2 = 2 S alpha (1 - l1_ratio)`` and
``lam1 = 2 S alpha l1_ratio`` (L + lam2/2 |w|^2 + lam1 |w|_1), ``S = sum omega``.

Within-gene correlations are invariant to the intercepts, so scores from the demeaned
design rank and correlate exactly as the model's phi does.
"""

import warnings

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import enet_path
from sklearn.model_selection import GroupKFold


def sumstat_design(batch):
    """The weighted regression of the module docstring for one batch: demeaned
    features `x` and targets `t`, weights `omega`, and per row the gene index, the
    effect estimate `bhat` and sign(beta1) for the evaluation."""
    gene = batch["variant_gene_idx"].numpy()
    return _design(
        batch["annotations"].numpy().astype(np.float64),
        gene,
        batch["n_genes"],
        batch["target"].numpy().astype(np.float64),
        batch["weight"].numpy().astype(np.float64),
        batch["beta1"].numpy().astype(np.float64)[gene],
    )


def sumstat_design_from_table(df, anno_cols):
    """`sumstat_design` straight from a `load_sumstats_table` frame (`gene_id`, `id`,
    `beta`, `w`, `beta1` and `anno_cols`), without building batch tensors. Rows in
    `make_batch_sumstats`'s order (gene_id, id); `id` and `region` are kept per row."""
    df = df.sort("gene_id", "id")
    genes = df["gene_id"].unique(maintain_order=True).to_list()
    gene = df["gene_id"].replace_strict(
        {g: i for i, g in enumerate(genes)}, return_dtype=pl.Int64
    ).to_numpy()
    design = _design(
        df.select(anno_cols).to_numpy().astype(np.float64),
        gene,
        len(genes),
        df["beta"].to_numpy().astype(np.float64),
        df["w"].to_numpy().astype(np.float64),
        df["beta1"].to_numpy().astype(np.float64),
    )
    return {**design, "id": df["id"].to_numpy(), "region": df["gene_id"].to_numpy()}


def _design(x, gene, n_genes, bhat, w, beta1):
    n = len(gene)
    big_w = np.bincount(gene, weights=w, minlength=n_genes)
    omega = w * beta1**2 / (big_w[gene] * n_genes)
    t = bhat / beta1
    # omega-weighted per-gene means
    agg = sp.csr_matrix((omega, (gene, np.arange(n))), shape=(n_genes, n))
    omega_g = np.asarray(agg.sum(axis=1)).ravel()
    x_mean = np.asarray(agg @ x) / omega_g[:, None]
    t_mean = (agg @ t) / omega_g
    return {
        "x": x - x_mean[gene],
        "t": t - t_mean[gene],
        "omega": omega,
        "gene": gene,
        "bhat": bhat,
        "sign": np.sign(beta1),
    }


def sumstat_loss(design, w):
    """L at weights `w`, the intercepts at their optimum (for checks)."""
    r = design["t"] - design["x"] @ w
    return float((design["omega"] * r**2).sum())


def per_gene_correlation(design, score, name):
    """Per gene corr(bhat, score): the model's validation metric before averaging."""
    return (
        pl.DataFrame(
            {"gene": design["gene"], "bhat": design["bhat"], "s": score, "sign": design["sign"]}
        )
        .group_by("gene")
        .agg(pl.corr("bhat", "s").alias("r"), pl.col("sign").first())
        .filter(pl.col("r").is_not_null() & pl.col("r").is_not_nan())
        .with_columns(score=pl.lit(name))
    )


def summarise(per_gene, by=("score",)):
    """avg_abs_correlation (= val_avg_abs_correlation) and the signed avg_correlation."""
    return per_gene.group_by(*by).agg(
        pl.len().alias("n_genes"),
        pl.col("r").abs().mean().alias("avg_abs_correlation"),
        (pl.col("r") * pl.col("sign")).mean().alias("avg_correlation"),
    )


def _column_scale(x, omega):
    """omega-weighted SD of each (demeaned) column; 1 where a column is constant."""
    sd = np.sqrt((omega[:, None] * x**2).sum(axis=0) / omega.sum())
    return np.where(sd > 1e-12, sd, 1.0)


def _alpha_grid(x, t, omega, l1_ratio, n_alphas, min_ratio):
    """sklearn's alpha grid: from the smallest alpha that zeroes all weights down."""
    alpha_max = np.abs((x * omega[:, None]).T @ t).max() / (omega.sum() * l1_ratio)
    return alpha_max * np.logspace(0, np.log10(min_ratio), n_alphas)


def _fit_all(x, t, omega, lambdas, alphas, lambda_factor=1.0, tol=1e-4):
    """Every ridge and elastic-net fit on one set of rows: [(key, w, rel_gap), ...].

    Ridge lambdas are in the units of the full training data; `lambda_factor` (= S of
    these rows / S of the full data) keeps the penalty's weight relative to the data
    term the same on a CV fold. sklearn's alpha is relative to the mean already.

    Ridge is exact (rel_gap 0). The elastic net stops at a duality gap below
    ``tol * |y'|^2`` (sklearn's criterion, default tol); `rel_gap` is the gap it reached
    relative to ``|y'|^2``, so a fit that ran out of iterations shows rel_gap > tol
    instead of a ConvergenceWarning.
    """
    omega_x = x * omega[:, None]
    gram = omega_x.T @ x
    xy = omega_x.T @ t
    fits = []

    evals, evecs = np.linalg.eigh(gram)
    proj = evecs.T @ xy
    for lam in lambdas:
        w = evecs @ (proj / (evals + lambda_factor * lam / 2))
        fits.append((("ridge", 0.0, lam), w, 0.0))

    if alphas:
        # sklearn minimises 1/(2n) |y' - X'w|^2 + penalty; with X' = sqrt(n omega / S) x
        # (and y' likewise) the data term is L / (2S), the objective above
        n, s = len(t), omega.sum()
        root = np.sqrt(omega * n / s)
        xp, yp = x * root[:, None], t * root
        y_norm2 = yp @ yp
        for l1_ratio, grid in alphas.items():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                _, coefs, gaps = enet_path(
                    xp, yp, l1_ratio=l1_ratio, alphas=grid,
                    precompute=gram * (n / s), Xy=xy * (n / s), max_iter=10_000, tol=tol,
                )
            for alpha, w, gap in zip(grid, coefs.T, gaps):
                fits.append((("elastic_net", l1_ratio, alpha), w, gap / y_norm2))
    return fits


def linear_sumstat_cv(
    design, lambdas, l1_ratios=(), n_alphas=20, alpha_min_ratio=1e-3, n_folds=5,
    standardize=False, tol=1e-4,
):
    """Ridge path over `lambdas` (Adam weight_decay units) and elastic-net paths over
    `l1_ratios`, each scored by gene-grouped K-fold CV, then refitted on all rows.

    `standardize` divides each feature by its omega-weighted SD on these rows first, so
    the penalties treat features alike; weights are returned in the original feature
    units either way. Returns ``(settings, cv_per_gene, weights)``: one row per setting
    (key, method, l1_ratio, alpha, lam2, lam1, n_nonzero of the full fit, and the
    relative duality gap of the full fit and the worst over the CV folds; above `tol`
    the elastic net ran out of iterations), the held-out per-gene correlations of every
    setting, and key -> weight vector.
    """
    x, t, omega, gene = design["x"], design["t"], design["omega"], design["gene"]
    scale = _column_scale(x, omega) if standardize else np.ones(x.shape[1])
    xs = x / scale
    s_full = omega.sum()
    alphas = {
        rho: _alpha_grid(xs, t, omega, rho, n_alphas, alpha_min_ratio) for rho in l1_ratios
    }

    cv, cv_gap = [], {}
    folds = GroupKFold(n_splits=n_folds).split(xs, groups=gene)
    for tr, te in folds:
        held_out = {k: design[k][te] for k in ("gene", "bhat", "sign")}
        for key, w, gap in _fit_all(
            xs[tr], t[tr], omega[tr], lambdas, alphas, omega[tr].sum() / s_full, tol
        ):
            cv.append(per_gene_correlation(held_out, xs[te] @ w, _key(key)))
            cv_gap[_key(key)] = max(cv_gap.get(_key(key), 0.0), gap)
    cv = pl.concat(cv)

    settings, weights = [], {}
    for (method, l1_ratio, value), w, gap in _fit_all(
        xs, t, omega, lambdas, alphas, tol=tol
    ):
        key = _key((method, l1_ratio, value))
        weights[key] = w / scale
        if method == "ridge":
            lam2, lam1, alpha = value, 0.0, None
        else:
            alpha = value
            lam2, lam1 = 2 * s_full * alpha * (1 - l1_ratio), 2 * s_full * alpha * l1_ratio
        settings.append(
            {"score": key, "method": method, "l1_ratio": l1_ratio, "alpha": alpha,
             "lam2": lam2, "lam1": lam1, "n_nonzero": int((np.abs(w) > 1e-10).sum()),
             "rel_gap": gap, "cv_max_rel_gap": cv_gap[key]}
        )
    return pl.DataFrame(settings), cv, weights


def select_best(settings, cv, metric="avg_abs_correlation"):
    """The setting with the best CV `metric` (held-out genes pooled over folds)."""
    return (
        summarise(cv).join(settings, on="score")
        .sort(metric, "score", descending=[True, False])
        .row(0, named=True)
    )


def _key(key):
    method, l1_ratio, value = key
    if method == "ridge":
        return f"ridge lambda={value:g}"
    return f"elastic_net l1_ratio={l1_ratio:g} alpha={value:.3g}"


def paired_bootstrap(per_gene, a, b, n_boot=10_000, seed=0):
    """Difference a - b in avg_abs_correlation and avg_correlation over the genes both
    have, with 95% intervals from resampling genes."""
    wide = (
        per_gene.filter(pl.col("score").is_in([a, b]))
        .pivot(on="score", index=["gene", "sign"], values="r")
        .drop_nulls()
    )
    ra, rb, sign = wide[a].to_numpy(), wide[b].to_numpy(), wide["sign"].to_numpy()
    d_abs, d_signed = np.abs(ra) - np.abs(rb), (ra - rb) * sign
    idx = np.random.default_rng(seed).integers(0, len(wide), (n_boot, len(wide)))
    out = {"a": a, "b": b, "n_genes": len(wide)}
    for name, d in (("abs", d_abs), ("signed", d_signed)):
        boot = d[idx].mean(axis=1)
        out[f"diff_{name}"] = d.mean()
        out[f"ci_{name}_lo"], out[f"ci_{name}_hi"] = np.percentile(boot, [2.5, 97.5])
    return out
