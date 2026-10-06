"""Calibration of the PerLoF score against observed effects: the estimator and the plots shared by
plof_scaling_slimv2.ipynb (quantitative traits) and disease_calibration_genebass.ipynb (binary traits).

Both notebooks hand over one row per evaluated variant with

    region        the gene (genes are the bootstrap unit)
    cls_pub       the class the variant is shown under (a variant can be there several times,
                  e.g. under its consequence class and under "All")
    beta          the variant's effect, weight_beta = 1 / SE²
    beta1, v1     the pLoF anchor of its gene-trait pair and the anchor's sampling variance
    <score_col>   the held-out PerLoF score
"""

import numpy as np
import polars as pl
import scipy.sparse as sp
from plotnine import (
    aes,
    coord_cartesian,
    element_blank,
    element_line,
    element_rect,
    element_text,
    facet_grid,
    facet_wrap,
    geom_abline,
    geom_blank,
    geom_hline,
    geom_line,
    geom_linerange,
    geom_point,
    geom_rect,
    geom_text,
    geom_vline,
    ggplot,
    labs,
    scale_color_identity,
    scale_fill_identity,
    theme,
    theme_bw,
)
from plotnine.composition import Beside, Compose, Stack

# the four bins of the PerLoF score: < 0.25, [0.25, 0.5), [0.5, 0.75), >= 0.75
COARSE_BIN_EDGES = [0.25, 0.5, 0.75]
COARSE_BIN_LABELS = ["< 0.25", "0.25 – 0.5", "0.5 – 0.75", "≥ 0.75"]

EFFECT_ROW = "Observed effect, β̂ / β₁"
COUNT_AXIS_TITLE = "Variants\n(log₁₀)"  # y axis title of the histograms in the grid layout
COUNT_ROW = "Variants, log₁₀(n + 1)"
ROWS = pl.Enum([EFFECT_ROW, COUNT_ROW])
HISTOGRAM_BIN_WIDTH = 0.05
EFFECT_RANGE = (-0.1, 1.2)  # intervals are cut off at these values
SCORE_RANGE = (-0.1, 1.2)  # x axis: a few scores are below 0 or above 1


def theme_pub(**kwargs):
    return theme_bw(base_size=7) + theme(
        panel_grid_minor=element_blank(),
        panel_grid_major=element_line(color="#EBEBEB", size=0.3),
        panel_border=element_rect(color="black", size=0.4),
        strip_background=element_blank(),
        strip_text=element_text(size=7),
        axis_ticks=element_line(color="black", size=0.3),
        axis_text=element_text(color="black", size=6),
        legend_key=element_blank(),
        legend_title=element_text(size=6.5),
        legend_text=element_text(size=6),
        plot_title=element_text(size=9, weight="bold", ha="left"),
    ) + theme(**kwargs)  # per-plot settings on top, so they can override the ones above


# plotnine 0.15 gives the panels of all items of a composition the same size. The two classes below
# take relative panel sizes: they leave them on the composition's gridspec, and the resize step of
# plotnine's layout (patched once, here) uses them instead of equal sizes. This relies on plotnine
# internals (plotnine._mpl.layout_manager._layout_tree), so it is checked against the version.
def _resize_with_ratios(equal_resize, plot_sizes, panel_sizes, set_ratios):
    def resize(self):
        ratios = getattr(self.gridspec, "panel_ratios", None)
        if ratios is None:
            return equal_resize(self)
        plot_size, panel_size = np.array(getattr(self, plot_sizes)), np.array(getattr(self, panel_sizes))
        new_plot_size = panel_size.sum() * np.array(ratios) / np.sum(ratios) + (plot_size - panel_size)
        getattr(self.gridspec, set_ratios)(new_plot_size / new_plot_size.max())
        self.resize_sub_compositions()

    return resize


def _patch_layout():
    from plotnine._mpl.layout_manager import _layout_tree

    if getattr(_layout_tree, "_takes_panel_ratios", False):
        return
    _layout_tree.ColumnsTree.resize = _resize_with_ratios(
        _layout_tree.ColumnsTree.resize, "plot_widths", "panel_widths", "set_width_ratios"
    )
    _layout_tree.RowsTree.resize = _resize_with_ratios(
        _layout_tree.RowsTree.resize, "plot_heights", "panel_heights", "set_height_ratios"
    )
    _layout_tree._takes_panel_ratios = True


_patch_layout()


class BesideRatio(Beside):
    """`Beside` whose items' panels have the relative widths `widths`."""

    def __init__(self, items, widths):
        super().__init__(items)
        self.widths = list(widths)

    def _create_gridspec(self, figure, nest_into):
        super()._create_gridspec(figure, nest_into)
        self.gridspec.panel_ratios = self.widths


class StackRatio(Stack):
    """`Stack` whose items' panels have the relative heights `heights`."""

    def __init__(self, items, heights):
        super().__init__(items)
        self.heights = list(heights)

    def _create_gridspec(self, figure, nest_into):
        super()._create_gridspec(figure, nest_into)
        self.gridspec.panel_ratios = self.heights


def save_panel(p, name, width_mm, height_mm, fig_dir):
    """Saves a plot, or a figure composed of several (plotnine.composition), as pdf and png."""
    for ext in ["pdf", "png"]:
        if isinstance(p, Compose):
            # a composed figure takes its size from the theme, in inches
            (p + theme(figure_size=(width_mm / 25.4, height_mm / 25.4))).save(fig_dir / f"{name}.{ext}", dpi=300)
        else:
            p.save(fig_dir / f"{name}.{ext}", width=width_mm, height=height_mm, units="mm", dpi=300, verbose=False)
    return p


def pooled_ratio(df, by, n_boot=1000, seed=0, score_col="heldout_score"):
    """IVW pooled β̂ / β₁ per group of `by`, pooled over genes.

    ratio = Σ w β̂ β₁ / Σ w (β₁² - v1): the through-origin regression of β̂ on β₁, with
    β₁² corrected for the anchor's own sampling variance v1 (errors in variables; without
    it the ratio is attenuated towards 0). `ratio_naive` keeps the uncorrected Σ w β₁².
    `score` is the group's mean held-out score, weighted like the naive denominator.
    CI: Poisson bootstrap over genes, the same gene weights in every group.
    """
    by = list(by)
    per_gene = df.group_by(*by, "region").agg(
        n=pl.len(),
        num=(pl.col("weight_beta") * pl.col("beta") * pl.col("beta1")).sum(),
        den=(pl.col("weight_beta") * (pl.col("beta1") ** 2 - pl.col("v1"))).sum(),
        den_naive=(pl.col("weight_beta") * pl.col("beta1") ** 2).sum(),
        xs=(pl.col("weight_beta") * pl.col("beta1") ** 2 * pl.col(score_col)).sum(),
    )
    groups = per_gene.select(by).unique().sort(by).with_row_index("k")
    genes = per_gene.select("region").unique().sort("region").with_row_index("g")
    per_gene = per_gene.join(groups, on=by).join(genes, on="region")

    def group_by_gene(col):
        return sp.csr_matrix(
            (per_gene[col].to_numpy(), (per_gene["k"].to_numpy(), per_gene["g"].to_numpy())),
            shape=(groups.height, genes.height),
        )

    boot_w = np.random.default_rng(seed).poisson(1.0, size=(genes.height, n_boot))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio_b = (group_by_gene("num") @ boot_w) / (group_by_gene("den") @ boot_w)
    lo, hi = np.nanquantile(ratio_b, [0.025, 0.975], axis=1)

    return (
        per_gene.group_by("k", *by)
        .agg(
            n_variants=pl.col("n").sum(),
            n_genes=pl.len(),
            ratio=pl.col("num").sum() / pl.col("den").sum(),
            ratio_naive=pl.col("num").sum() / pl.col("den_naive").sum(),
            score=pl.col("xs").sum() / pl.col("den_naive").sum(),
        )
        .join(pl.DataFrame({"k": groups["k"], "lo": lo, "hi": hi}), on="k")
        .drop("k")
        .sort(by)
    )


def coarse_bin_calibration(calibration_variants, score_col="heldout_score"):
    """`pooled_ratio` per class (`cls_pub`) and bin of `COARSE_BIN_EDGES` of `score_col`, and the
    calibration slope μ per class: Σ w β̂ β₁ s / Σ w (β₁² - v1) s², i.e. `pooled_ratio` with
    β₁ -> β₁ s and v1 -> v1 s². Returns ``(bins, slopes)``."""
    score = pl.col(score_col)
    bins = pooled_ratio(
        calibration_variants.with_columns(
            # left-closed: [0.25, 0.5), [0.5, 0.75), [0.75, ...
            coarse_bin=score.cut(COARSE_BIN_EDGES, labels=COARSE_BIN_LABELS, left_closed=True)
            .cast(pl.String)
            .cast(pl.Enum(COARSE_BIN_LABELS))
        ),
        ["cls_pub", "coarse_bin"],
        score_col=score_col,
    )
    slopes = pooled_ratio(
        calibration_variants.with_columns(beta1=pl.col("beta1") * score, v1=pl.col("v1") * score**2),
        ["cls_pub"],
        score_col=score_col,
    )
    return bins, slopes


def calibration_with_counts(bins, variants, figure_size, sparse=None, score_col="heldout_score"):
    """The calibration curve of `bins` (one row per panel and bin: panel, color, score, ratio, lo,
    hi) over a histogram of the `score_col` of `variants` (panel, color, `score_col`), one
    column of panels per `panel`. `sparse` bins are drawn open, faded and not connected."""
    in_effect_row = [
        pl.lit(EFFECT_ROW).cast(ROWS).alias("row"),
        pl.col("lo").clip(*EFFECT_RANGE),
        pl.col("hi").clip(*EFFECT_RANGE),
    ]
    bins = bins.with_columns(in_effect_row)
    panels = bins.select("panel").unique()
    histogram = (
        variants.join(panels, on="panel", how="semi")
        .with_columns(histogram_bin=(pl.col(score_col) / HISTOGRAM_BIN_WIDTH).floor())
        .group_by("panel", "color", "histogram_bin")
        .agg(n_variants=pl.len())
        .with_columns(
            row=pl.lit(COUNT_ROW).cast(ROWS),
            xmin=pl.col("histogram_bin") * HISTOGRAM_BIN_WIDTH,
            xmax=(pl.col("histogram_bin") + 1) * HISTOGRAM_BIN_WIDTH,
            log_count=(pl.col("n_variants") + 1).log10(),
        )
    )
    # the number of variants in each of the four bins, written above the histogram at the middle
    # of the bin (the outer bins end at the limits of the x axis)
    bin_limits = [SCORE_RANGE[0], *COARSE_BIN_EDGES, SCORE_RANGE[1]]
    bin_middle = {str(i): (bin_limits[i] + bin_limits[i + 1]) / 2 for i in range(len(bin_limits) - 1)}
    text_height = histogram["log_count"].max() * 1.2
    bin_counts = (
        variants.join(panels, on="panel", how="semi")
        .with_columns(
            bin_index=pl.col(score_col).cut(COARSE_BIN_EDGES, labels=list(bin_middle), left_closed=True).cast(pl.String)
        )
        .group_by("panel", "bin_index")
        .agg(n_variants=pl.len())
        .with_columns(
            row=pl.lit(COUNT_ROW).cast(ROWS),
            x=pl.col("bin_index").replace_strict(bin_middle, return_dtype=pl.Float64),
            y=pl.lit(text_height),
            text=pl.col("n_variants").map_elements(lambda n: f"{n:,}", return_dtype=pl.String),
        )
    )
    # room for the numbers above the bars
    count_range = panels.with_columns(row=pl.lit(COUNT_ROW).cast(ROWS), x=pl.lit(0.0), y=pl.lit(text_height * 1.15))

    # only in the effect row: the diagonal, the zero line, and the y range
    effect_row = panels.with_columns(row=pl.lit(EFFECT_ROW).cast(ROWS), slope=1.0, intercept=0.0)
    effect_range = effect_row.join(pl.DataFrame({"ratio": list(EFFECT_RANGE), "score": [0.0, 0.0]}), how="cross")

    plot = (
        ggplot(bins, aes("score", "ratio", color="color"))
        + geom_vline(xintercept=COARSE_BIN_EDGES, linetype="dotted", color="grey", size=0.3)
        + geom_abline(aes(slope="slope", intercept="intercept"), data=effect_row, linetype="dashed", color="grey", size=0.4)
        + geom_hline(aes(yintercept="intercept"), data=effect_row, color="grey", size=0.3)
        + geom_blank(data=effect_range, inherit_aes=False, mapping=aes("score", "ratio"))
        + geom_rect(
            aes(xmin="xmin", xmax="xmax", ymin=0, ymax="log_count", fill="color"),
            data=histogram, inherit_aes=False, alpha=0.6,
        )
        + geom_text(aes("x", "y", label="text"), data=bin_counts, inherit_aes=False, size=5, color="#333333")
        + geom_blank(aes("x", "y"), data=count_range, inherit_aes=False)
        + geom_linerange(aes(ymin="lo", ymax="hi"), size=0.4)
        + geom_line(size=0.5)
        + geom_point(size=1.2)
        + facet_grid("row ~ panel", scales="free_y", space={"x": [1] * panels.height, "y": [3, 1]})
        + scale_color_identity(guide=None)
        + scale_fill_identity(guide=None)
        + coord_cartesian(xlim=SCORE_RANGE)
        + labs(x="PerLoF score", y="")
        + theme_pub(figure_size=figure_size)
    )
    if sparse is not None and sparse.height:
        sparse = sparse.with_columns(in_effect_row)
        plot = (
            plot
            + geom_linerange(aes(ymin="lo", ymax="hi"), data=sparse, size=0.4, alpha=0.35, show_legend=False)
            + geom_point(data=sparse, size=1.2, fill="white", stroke=0.4, alpha=0.6, show_legend=False)
        )
    return plot


def calibration_grid(bins, variants, figure_size, sparse=None, score_col="heldout_score", ncol=2, theme=None,
                     score_range=(-0.1, 1.25), count_text_size=5, axis_title_size=6):
    """As `calibration_with_counts`, with the panels in a grid of `ncol` columns instead of one row:
    per row of the grid the calibration curves over the histograms of their variants. The panel
    title is above each curve; the y axis titles are on the left, once per row; all curves share
    one y range and all histograms another. Returns a plotnine composition. `theme`: the theme of
    its plots (a function of theme settings, default `theme_pub`). `count_text_size`: of the numbers
    of variants above the histograms; `axis_title_size`: of the y axis titles."""
    theme = theme or theme_pub
    bins = bins.with_columns(pl.col("lo").clip(*EFFECT_RANGE), pl.col("hi").clip(*EFFECT_RANGE))
    if sparse is not None:
        sparse = sparse.with_columns(pl.col("lo").clip(*EFFECT_RANGE), pl.col("hi").clip(*EFFECT_RANGE))
    panel_names = bins.schema["panel"].categories.to_list()
    variants = variants.filter(pl.col("panel").is_in(panel_names))
    histogram = (
        variants.with_columns(histogram_bin=(pl.col(score_col) / HISTOGRAM_BIN_WIDTH).floor())
        .group_by("panel", "color", "histogram_bin")
        .agg(n_variants=pl.len())
        .with_columns(
            xmin=pl.col("histogram_bin") * HISTOGRAM_BIN_WIDTH,
            xmax=(pl.col("histogram_bin") + 1) * HISTOGRAM_BIN_WIDTH,
            log_count=(pl.col("n_variants") + 1).log10(),
        )
    )
    bin_limits = [score_range[0], *COARSE_BIN_EDGES, score_range[1]]
    bin_middle = {str(i): (bin_limits[i] + bin_limits[i + 1]) / 2 for i in range(len(bin_limits) - 1)}
    text_height = histogram["log_count"].max() * 1.2
    bin_counts = (
        variants.with_columns(
            bin_index=pl.col(score_col).cut(COARSE_BIN_EDGES, labels=list(bin_middle), left_closed=True).cast(pl.String)
        )
        .group_by("panel", "bin_index")
        .agg(n_variants=pl.len())
        .with_columns(
            x=pl.col("bin_index").replace_strict(bin_middle, return_dtype=pl.Float64),
            y=pl.lit(text_height),
            text=pl.col("n_variants").map_elements(lambda n: f"{n:,}", return_dtype=pl.String),
        )
    )
    width, height = figure_size
    n_rows = -(-len(panel_names) // ncol)
    plots = []
    for row in range(n_rows):
        row_panels = panel_names[row * ncol : (row + 1) * ncol]
        in_row = pl.col("panel").is_in(row_panels)
        last_row = row == n_rows - 1

        def of_row(df):
            return df.filter(in_row).with_columns(pl.col("panel").cast(pl.String).cast(pl.Enum(row_panels)))

        curves = (
            ggplot(of_row(bins), aes("score", "ratio", color="color"))
            + geom_vline(xintercept=COARSE_BIN_EDGES, linetype="dotted", color="grey", size=0.3)
            + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey", size=0.4)
            + geom_hline(yintercept=0, color="grey", size=0.3)
            + geom_linerange(aes(ymin="lo", ymax="hi"), size=0.4)
            + geom_line(size=0.5)
            + geom_point(size=1.2)
            + facet_wrap("panel", ncol=ncol, drop=False)
            + scale_color_identity(guide=None)
            + coord_cartesian(xlim=score_range, ylim=EFFECT_RANGE)
            + labs(x="", y=EFFECT_ROW)
            # no space between a row of curves and its histograms
            + theme(figure_size=(width, height / n_rows * 0.7), axis_text_x=element_blank(), axis_title_x=element_blank(),
                    axis_title_y=element_text(size=axis_title_size), plot_margin_bottom=0)
        )
        if sparse is not None and of_row(sparse).height:
            curves = (
                curves
                + geom_linerange(aes(ymin="lo", ymax="hi"), data=of_row(sparse), size=0.4, alpha=0.35)
                + geom_point(data=of_row(sparse), size=1.2, fill="white", stroke=0.4, alpha=0.6)
            )
        counts = (
            ggplot(of_row(histogram))
            + geom_vline(xintercept=COARSE_BIN_EDGES, linetype="dotted", color="grey", size=0.3)
            + geom_rect(aes(xmin="xmin", xmax="xmax", ymin=0, ymax="log_count", fill="color"), alpha=0.6)
            + geom_text(aes("x", "y", label="text"), data=of_row(bin_counts), size=count_text_size, color="#333333")
            + facet_wrap("panel", ncol=ncol, drop=False)
            + scale_fill_identity(guide=None)
            + coord_cartesian(xlim=score_range, ylim=(0, text_height * 1.15))
            + labs(x="PerLoF score" if last_row else "", y=COUNT_AXIS_TITLE)
            + theme(
                figure_size=(width, height / n_rows * 0.3), strip_text=element_blank(), axis_title_y=element_text(size=axis_title_size),
                plot_margin_top=0, **({} if last_row else {"axis_text_x": element_blank(), "axis_title_x": element_blank()}),
            )
        )
        plots += [curves, counts]
    return StackRatio(plots, [2.6, 1] * n_rows)


def coarse_bin_calibration_plot(
    calibration_variants, score_col, class_colors, min_genes, min_variants, figure_size=(180 / 25.4, 85 / 25.4),
    layout="row", theme=None, title_separator="\n", min_genes_connected=0, count_text_size=5, axis_title_size=6,
):
    """One panel per class of `calibration_variants` (`cls_pub`, in the order of its Enum): the
    four-bin calibration curve by `score_col` with the slope μ in the panel title, over the
    histogram of the scores of the class's variants (`calibration_with_counts`).

    Bins with fewer than `min_genes` genes are left out; bins with fewer than `min_variants`
    variants (or `min_genes_connected` genes) are drawn open, faded and not connected: their
    estimate rests on a few genes.

    `layout`: "row" has the classes side by side (`calibration_with_counts`); "2x2" has them in a
    grid of two columns (`calibration_grid`, a composition), with `theme` for its plots.
    `title_separator`: between the class and its slope in the panel title."""
    bins, slopes = coarse_bin_calibration(calibration_variants, score_col)
    slope_text = {
        row["cls_pub"]: f"μ = {row['ratio']:.2f} [{row['lo']:.2f}, {row['hi']:.2f}]" for row in slopes.iter_rows(named=True)
    }
    class_dtype = calibration_variants.schema["cls_pub"]
    classes = class_dtype.categories.to_list() if isinstance(class_dtype, pl.Enum) else sorted(slope_text)
    # the title of each panel: the class and its slope
    class_panel = {name: f"{name}{title_separator}{slope_text[name]}" for name in classes if name in slope_text}
    in_panel = [
        pl.col("cls_pub").cast(pl.String).replace_strict(class_panel).cast(pl.Enum(list(class_panel.values()))).alias("panel"),
        pl.col("cls_pub").cast(pl.String).replace_strict(class_colors).alias("color"),
    ]
    bins = bins.filter(pl.col("n_genes") >= min_genes).with_columns(in_panel)
    well_populated = (pl.col("n_variants") >= min_variants) & (pl.col("n_genes") >= min_genes_connected)
    if layout == "2x2":
        return calibration_grid(
            bins.filter(well_populated), calibration_variants.select(score_col, *in_panel), figure_size,
            sparse=bins.filter(~well_populated), score_col=score_col, theme=theme, count_text_size=count_text_size,
            axis_title_size=axis_title_size,
        )
    return calibration_with_counts(
        bins.filter(well_populated),
        calibration_variants.select(score_col, *in_panel),
        figure_size,
        sparse=bins.filter(~well_populated),
        score_col=score_col,
    )
