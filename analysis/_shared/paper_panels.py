"""The panels of the paper figures: one function per panel, each from the tidy table its source
notebook writes to paper_figures/data/<panel_id>.parquet (section "Paper panels") to a plotnine
plot in the paper style. The source notebooks and paper_figures/paper_figures.ipynb call the same
functions.

    fig1b, fig2b   plof_scaling_slimv2.ipynb, disease_calibration_genebass.ipynb
    fig1c, fig2a   perlof_benchmarks.ipynb
    fig1d          plof_scaling_slimv2.ipynb
    fig2c, fig2d   zanti_brca/brca_calibration.ipynb
"""

import polars as pl
from plotnine import *

from mizani.breaks import breaks_extended
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from mizani.transforms import trans
from scipy.special import expit, logit

from calibration_plots import (
    COARSE_BIN_EDGES,
    COUNT_AXIS_TITLE,
    calibration_with_counts,
    coarse_bin_calibration,
    coarse_bin_calibration_plot,
)
from paper_style import (
    relabel,
    CLASS_COLORS,
    DOUBLE_COLUMN_MM,
    FONT_FAMILY,
    ONE_AND_HALF_COLUMN_MM,
    PERLOF,
    PERLOF_COLOR,
    SCORE_COLORS,
    SCORE_GROUPS,
    SINGLE_COLUMN_MM,
    StackRatio,
    mm,
    theme_paper,
)

AM_PLUS_LOFTEE = "am_plus_loftee"  # the baseline: 1 for LOFTEE HC, AlphaMissense for missense, 0 otherwise


class _logit_trans(trans):
    """The logit axis transform. mizani 0.14.6's own (trans='logit') never sets its breaks and label
    functions (its __init__ skips the dataclass one) and fails when the axis is drawn."""

    domain = (0, 1)
    transform = staticmethod(logit)
    inverse = staticmethod(expit)


def _logit(x):
    return (x / (1 - x)).log()


def _expit(z):
    return 1 / (1 + (-z).exp())


def _with_fill(df, score_col="annotation"):
    """`fill`: the score's color; the AlphaMissense color for AlphaMissense + LOFTEE, whose
    outline keeps the LOFTEE color (it has none of its own in configs/benchmarks.yaml, and would
    look like LOFTEE HC)."""
    return df.with_columns(
        fill=pl.when(pl.col(score_col) == AM_PLUS_LOFTEE).then(pl.lit(SCORE_COLORS["am_pathogenicity"]))
        .otherwise(pl.col("color"))
    )


# ── Calibration: Fig 1b (quantitative traits), Fig 2b (disease) ───────────


ALL_CLASS = "All"
CALIBRATION_SCORE_RANGE = (-0.1, 1.4)  # x axis of both calibration panels: PERLoF scores reach 1.38
FADED_CLASS_WEIGHT = 0.45  # share of its own color a class other than "All" keeps in the overlay layout


def _faded(color, weight=FADED_CLASS_WEIGHT):
    """`color` (#RRGGBB) mixed with white."""
    channels = [int(color[i : i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(weight * channel + (1 - weight) * 255):02X}" for channel in channels)


GRID_CLASS_ORDER = ["All", "Missense / inframe", "LOFTEE HC", "Synonymous"]  # 2 x 2, row by row


def _calibration_panel(calibration_variants, min_genes, min_variants, figure_size, layout, class_order=None):
    """The four-bin calibration of `calibration_variants` (region, cls_pub, beta, weight_beta,
    beta1, v1, score) over the histogram of the scores, in the paper style, classes in the order
    of CLASS_COLORS. Bins with fewer than `min_genes` genes are left out, those with fewer than
    `min_variants` variants are drawn open.

    `layout`: "2x2" has one subpanel per class in a 2 x 2 grid (All, Missense / inframe; LOFTEE HC,
    Synonymous), each with the histogram of its own variants and its slope μ in the title (a
    composition); "facets" has one facet per class with its slope μ in the strip
    (`coarse_bin_calibration_plot`); "overlay" has all classes in one facet, "All" in front and
    the other classes faded, the slopes in the legend, and the histogram of all variants.
    `class_order`: the classes shown, in this order (default: those of CLASS_COLORS)."""
    if layout not in ("2x2", "facets", "overlay"):
        raise ValueError(f"layout must be '2x2', 'facets' or 'overlay', not {layout!r}")
    if layout == "2x2":
        class_order = class_order or GRID_CLASS_ORDER
    classes = [name for name in (class_order or CLASS_COLORS) if name in calibration_variants["cls_pub"].unique().to_list()]
    calibration_variants = calibration_variants.filter(pl.col("cls_pub").cast(pl.String).is_in(classes)).with_columns(pl.col("cls_pub").cast(pl.String).cast(pl.Enum(classes)))
    if layout == "2x2":
        # the class and its slope on one line where the panels are wide enough for it
        return coarse_bin_calibration_plot(
            calibration_variants, "score", CLASS_COLORS, min_genes, min_variants, figure_size, layout="2x2",
            theme=lambda **settings: theme_paper(**{"strip_text": element_text(size=6), **settings}),
            title_separator=", " if figure_size[0] >= mm(115, 0)[0] else "\n",
            min_genes_connected=10,  # a bin of fewer genes is drawn as sparse, whatever its number of variants
            count_text_size=5 if figure_size[0] >= mm(115, 0)[0] else 4,
            # a one-column panel: the y axis titles have to fit next to short panels
            axis_title_size=6 if figure_size[0] >= mm(115, 0)[0] else 5,
        )
    if layout == "facets":
        return (
            coarse_bin_calibration_plot(calibration_variants, "score", CLASS_COLORS, min_genes, min_variants, figure_size)
            + coord_cartesian(xlim=CALIBRATION_SCORE_RANGE)
            + theme_paper(figure_size=figure_size, strip_text=element_text(size=6))
        )
    bins, slopes = coarse_bin_calibration(calibration_variants, "score")
    overlay_colors = {name: CLASS_COLORS[name] if name == ALL_CLASS else _faded(CLASS_COLORS[name]) for name in classes}
    slope_text = {
        row["cls_pub"]: f"{row['cls_pub']}   μ = {row['ratio']:.2f} [{row['lo']:.2f}, {row['hi']:.2f}]"
        for row in slopes.iter_rows(named=True)
    }
    # "All" last: drawn on top of the other classes
    draw_order = [*[name for name in classes if name != ALL_CLASS], *[name for name in classes if name == ALL_CLASS]]
    one_panel = [
        pl.lit("").alias("panel"),
        pl.col("cls_pub").cast(pl.String).replace_strict(overlay_colors).cast(pl.Enum([overlay_colors[name] for name in draw_order])).alias("color"),
    ]
    bins = bins.filter(pl.col("n_genes") >= min_genes).with_columns(one_panel).sort("color", "coarse_bin")
    return (
        calibration_with_counts(
            bins.filter(pl.col("n_variants") >= min_variants),
            # every variant once: the histogram and the counts are those of "All"
            calibration_variants.filter(pl.col("cls_pub") == ALL_CLASS).select("score", *one_panel),
            figure_size,
            sparse=bins.filter(pl.col("n_variants") < min_variants),
            score_col="score",
        )
        + scale_color_identity(
            guide="legend", name="", breaks=[overlay_colors[name] for name in classes], labels=[slope_text[name] for name in classes]
        )
        + guides(color=guide_legend(ncol=1))
        + coord_cartesian(xlim=CALIBRATION_SCORE_RANGE)
        + theme_paper(figure_size=figure_size, legend_position="bottom", legend_title=element_blank(), strip_text_x=element_blank(),
                      strip_text_y=element_text(size=6))
    )


def panel_1b(calibration_variants, min_genes=25, min_variants=50, figure_size=mm(SINGLE_COLUMN_MM, 75), layout="2x2"):
    """Calibration on held-out genes, quantitative traits, AC > 1: observed effect by PERLoF score
    in four bins per variant class, over the histogram of the scores (`_calibration_panel`)."""
    return _calibration_panel(calibration_variants, min_genes, min_variants, figure_size, layout)


def panel_2b(calibration_variants, min_genes=10, min_variants=50, figure_size=mm(SINGLE_COLUMN_MM, 75), layout="2x2"):
    """As `panel_1b` on the Genebass binary traits (log odds ratios)."""
    return _calibration_panel(calibration_variants, min_genes, min_variants, figure_size, layout)


# ── Fig 1c: variance explained ────────────────────────────────────────────

VARIANCE_STRATUM_LABELS = {"coding": "Coding", "missense": "Missense"}
VARIANCE_BASELINES = ["loftee_hc", AM_PLUS_LOFTEE]


def variance_rows(variance, n_other=6):
    """The scores of the main panel: PERLoF, the baselines, and the `n_other` other scores with
    the largest share in any stratum."""
    fixed = [PERLOF, *VARIANCE_BASELINES]
    best_others = (
        variance.filter(~pl.col("annotation").is_in(fixed))
        .group_by("annotation")
        .agg(best_share=pl.col("share").max())
        .sort("best_share", descending=True)
        .head(n_other)["annotation"]
        .to_list()
    )
    return [*fixed, *best_others]


def panel_1c(variance, rows=None, variant_set=None, ncol=None, figure_size=mm(ONE_AND_HALF_COLUMN_MM, 70), theme=theme_paper):
    """Share of the detectable variance of singleton effects each score captures within gene-trait
    pairs, per stratum of `variance` (stratum, annotation, label, color, share, share_low,
    share_high, V_detect, n_units). `rows`: the scores shown (default: `variance_rows`). PERLoF
    and the baselines are on top, above a line, the other scores below it; each group is
    sorted by its coding value, in the same order in every facet. `variant_set`: the variants the
    table is of (e.g. "SNVs"), named in the axis title. `ncol`: facets per row (default: all). `theme`: the
    plot's theme (a function of theme settings)."""
    variance = relabel(variance)  # tables exported before the renaming say "PerLoF"
    rows = variance_rows(variance) if rows is None else rows
    shown = variance.filter(pl.col("annotation").is_in(rows))
    order_stratum = "coding" if "coding" in shown["stratum"].unique().to_list() else shown["stratum"][0]
    is_reference = pl.col("annotation").is_in([PERLOF, *VARIANCE_BASELINES])
    # bottom to top: the other scores, then PERLoF and the baselines
    ordered = shown.filter(pl.col("stratum") == order_stratum).sort(is_reference, "share")
    label_order = [*[lab for lab in shown["label"].unique().sort().to_list() if lab not in ordered["label"].to_list()], *ordered["label"].to_list()]
    n_below_line = len(label_order) - ordered.filter(is_reference).height
    title_break = "\n" if (ncol or 2) == 1 else " "
    strata = [st for st in VARIANCE_STRATUM_LABELS if st in shown["stratum"].unique().to_list()]
    facet_title = {
        row["stratum"]: f"{VARIANCE_STRATUM_LABELS[row['stratum']]}\n{row['n_units']:,} gene–trait pairs\n"
        f"detectable variance {row['V_detect']:.3f}"
        for row in shown.select("stratum", "n_units", "V_detect").unique().iter_rows(named=True)
    }
    shown = _with_fill(shown).with_columns(
        pl.col("label").cast(pl.Enum(label_order)),
        facet=pl.col("stratum").replace_strict(facet_title).cast(pl.Enum([facet_title[st] for st in strata])),
        percent=pl.col("share") * 100,
        percent_low=pl.col("share_low") * 100,
        percent_high=pl.col("share_high") * 100,
    )
    return (
        ggplot(shown, aes("percent", "label", color="color"))
        + geom_vline(xintercept=0, color="grey", size=0.3)
        + geom_segment(aes(x="percent_low", xend="percent_high", yend="label"), size=0.4)
        + geom_point(aes(fill="fill"), size=1.4, stroke=0.5)
        # after the layers with the discrete y axis, on which it is placed
        + geom_hline(yintercept=n_below_line + 0.5, color="#4D4D4D", size=0.3)
        + facet_wrap("facet", ncol=ncol or len(strata))
        + scale_color_identity(guide=None)
        + scale_fill_identity(guide=None)
        + labs(x=f"Captured variance{'' if variant_set is None else ', ' + variant_set}{title_break}(% of detectable)", y="")
        + theme(figure_size=figure_size, strip_text=element_text(size=6), axis_title_x=element_text(linespacing=1.4),
                plot_margin_top=0.02, plot_margin_right=0.02)
    )


# ── Fig 1d: PERLoF refines LOFTEE ─────────────────────────────────────────

LOFTEE_CELL_LABELS = {
    "HC, kept HC": "LOFTEE HC, PERLoF high",
    "HC, demoted": "LOFTEE HC, PERLoF low",
    "LC, rescued": "LOFTEE LC, PERLoF high",
    "LC, kept LC": "LOFTEE LC, PERLoF low",
}
LOFTEE_OUTCOME_LABELS = {"effect": "Observed effect,\nβ̂ / β₁ (AC > 1)", "clinvar": "ClinVar\nfraction P/LP"}


DISCORDANT_CELLS = ["HC, demoted", "LC, rescued"]  # PERLoF and LOFTEE disagree
LC_BAND_COLOR = "#F0F0F0"  # background of the LOFTEE LC rows


def panel_1d(cell_outcomes, figure_size=mm(SINGLE_COLUMN_MM, 55)):
    """Observed effect and ClinVar fraction P/LP of the four cells of LOFTEE HC/LC x PERLoF
    high/low: `cell_outcomes` (cell [key of LOFTEE_CELL_LABELS], outcome [effect, clinvar], value,
    lo, hi, n_variants). The LOFTEE LC rows have a grey background, the two cells where PERLoF
    disagrees with LOFTEE are in the PERLoF color, and the effect facet has a dashed line at 1."""
    outcomes = list(LOFTEE_OUTCOME_LABELS.values())
    cell_outcomes = cell_outcomes.with_columns(
        color=pl.when(pl.col("cell").cast(pl.String).is_in(DISCORDANT_CELLS)).then(pl.lit(PERLOF_COLOR)).otherwise(pl.lit("#000000")),
        cell=pl.col("cell").cast(pl.String).replace_strict(LOFTEE_CELL_LABELS)
        .cast(pl.Enum(list(LOFTEE_CELL_LABELS.values())[::-1])),  # first cell on top
        outcome=pl.col("outcome").cast(pl.String).replace_strict(LOFTEE_OUTCOME_LABELS).cast(pl.Enum(outcomes)),
        count_text=pl.col("n_variants").map_elements(lambda n: f"n = {n:,}", return_dtype=pl.String),
    )
    full_effect = pl.DataFrame({"outcome": [outcomes[0]], "value": [1.0]}).with_columns(pl.col("outcome").cast(pl.Enum(outcomes)))
    return (
        ggplot(cell_outcomes, aes("value", "cell", color="color"))
        + geom_blank()  # the discrete y axis first, so the band below can be placed on it
        # the two LOFTEE LC rows (the two lowest)
        + annotate("rect", xmin=float("-inf"), xmax=float("inf"), ymin=0.5, ymax=2.5, fill=LC_BAND_COLOR, color="none")
        + geom_vline(aes(xintercept="value"), data=full_effect, linetype="dashed", color="grey", size=0.4)
        + geom_segment(aes(x="lo", xend="hi", yend="cell"), size=0.4)
        + geom_point(size=1.4)
        + geom_text(aes(x="hi", label="count_text"), nudge_y=0.32, size=5, ha="right", color="#4D4D4D")
        + facet_wrap("outcome", scales="free_x")
        + scale_color_identity(guide=None)
        + labs(x="", y="")
        + theme_paper(figure_size=figure_size, panel_spacing_x=0.02, axis_title_x=element_blank(), strip_text=element_text(size=6),
                      panel_grid_major_y=element_blank())
    )


# ── Fig 2a: ProteinGym vs. ClinVar ────────────────────────────────────────

# adjustText settings: labels only move vertically, away from each other
LABEL_SPREAD = {"only_move": {"text": "y", "static": "y", "explode": "y", "pull": "y"}, "expand": (1.0, 1.25),
                "arrowprops": {"arrowstyle": "-", "color": "#B3B3B3", "lw": 0.3}}


def _spread_labels(labels, gap, x_window):
    """`labels` (label_left, label_x, proteingym_rho) with label_y: per side, the labels whose x lie within `x_window`
    (logit units) of each other form a crowd, aligned in one column (the outermost label_x) and spread in y to at least
    `gap` apart, centred on their points; `moved`: a label away from its point (drawn with a leader line)."""
    rows = []
    for left in (True, False):
        side = labels.filter(pl.col("label_left") == left).sort("clinvar_auroc").to_dicts()
        crowds = []
        for row in side:  # crowds by x
            z = float(logit(row["clinvar_auroc"]))
            if crowds and z - crowds[-1][-1]["_z"] < x_window:
                crowds[-1].append({**row, "_z": z})
            else:
                crowds.append([{**row, "_z": z}])
        for crowd in crowds:
            crowd.sort(key=lambda r: r["proteingym_rho"])
            ys = [r["proteingym_rho"] for r in crowd]
            # 1D spread: merge overlapping groups, each centred on the mean of its points
            groups = [[i] for i in range(len(ys))]
            pos = list(ys)
            changed = True
            while changed:
                changed = False
                for g in range(len(groups) - 1):
                    a, b = groups[g], groups[g + 1]
                    if pos[b[0]] - pos[a[-1]] < gap - 1e-12:
                        merged = a + b
                        centre = sum(ys[i] for i in merged) / len(merged)
                        for k, i in enumerate(merged):
                            pos[i] = centre + (k - (len(merged) - 1) / 2) * gap
                        groups[g:g + 2] = [merged]
                        changed = True
                        break
            column = (min if left else max)(r["label_x"] for r in crowd) if len(crowd) > 1 else crowd[0]["label_x"]
            for r, y in zip(crowd, pos):
                rows.append({**{k: v for k, v in r.items() if k != "_z"}, "label_x": column, "label_y": y,
                             "moved": abs(y - r["proteingym_rho"]) > gap / 4 or column != r["label_x"]})
    return pl.DataFrame(rows, schema_overrides=labels.schema) if rows else labels.with_columns(label_y=pl.lit(None), moved=pl.lit(False))


def panel_2a(benchmark_means, figure_size=mm(SINGLE_COLUMN_MM, 75), theme=theme_paper,
             xlab="ClinVar coding, mean per-gene AUROC", ylab="ProteinGym, mean Spearman ρ", label_missense_only=True,
             text_size=8.5, label_gap=None):
    """One point per score: ClinVar coding mean per-gene AUROC (x) vs. ProteinGym mean Spearman ρ
    (y) with both CIs, from `benchmark_means` (annotation, label, color, missense_only,
    clinvar_auroc, clinvar_low, clinvar_high, proteingym_rho, proteingym_low, proteingym_high).
    PERLoF's label is set off from its marker with a leader line. `theme`: the plot's theme (a function of
    theme settings). `label_missense_only`: a "missense only" note above the scores defined only for missense
    variants. `text_size`: of the score labels. `label_gap`: the least distance between two labels in ProteinGym ρ (about
    a line of `text_size` on the panel): crowded labels are then spread into columns with leader lines
    (_spread_labels); None: placed by adjust_text."""
    benchmark_means = relabel(benchmark_means)  # tables exported before the renaming say "PerLoF"
    benchmark_means = _with_fill(benchmark_means)
    labels = benchmark_means
    # the x offsets in logit units, as the axis draws them (a step in AUROC is much wider near 1)
    low, high = logit(benchmark_means["clinvar_low"].min()), logit(benchmark_means["clinvar_high"].max())
    auroc_range = high - low
    if "label_left" not in labels.columns:  # the side of each label; a given label_left column overrides it
        labels = labels.with_columns(label_left=_logit(pl.col("clinvar_auroc")) > low + auroc_range / 2)
    labels = labels.with_columns(
        label_x=pl.when("label_left")
        .then(_expit(_logit(pl.col("clinvar_low")) - 0.05 * auroc_range))
        .otherwise(_expit(_logit(pl.col("clinvar_high")) + 0.05 * auroc_range))
    )
    # the PERLoF label: further left and up, with a leader line to its marker
    rho_range = benchmark_means["proteingym_high"].max() - benchmark_means["proteingym_low"].min()
    perlof_label = labels.filter(pl.col("annotation") == PERLOF).with_columns(
        label_x=_expit(_logit(pl.col("clinvar_auroc")) - 0.07 * auroc_range), label_y=pl.col("proteingym_rho") + 0.11 * rho_range
    )
    labels = labels.filter(pl.col("annotation") != PERLOF)
    if label_gap is not None:
        labels = _spread_labels(labels, label_gap, x_window=0.15 * auroc_range)
        spread = dict()  # no adjust_text: the positions are final
    else:
        labels = labels.with_columns(label_y=pl.col("proteingym_rho"), moved=pl.lit(False))
        spread = dict(adjust_text=LABEL_SPREAD)
    plot = (
        ggplot(benchmark_means, aes("clinvar_auroc", "proteingym_rho"))
        + geom_linerange(aes(ymin="proteingym_low", ymax="proteingym_high"), color="#B3B3B3", size=0.3)
        + geom_segment(aes(x="clinvar_low", xend="clinvar_high", yend="proteingym_rho"), color="#B3B3B3", size=0.3)
        + geom_point(aes(color="color", fill="fill"), size=1.6, stroke=0.4)
        + geom_segment(aes(x="clinvar_auroc", y="proteingym_rho", xend="label_x", yend="label_y"), data=labels.filter("moved"),
                       color="#B3B3B3", size=0.25)  # leader lines of the spread labels
        + geom_text(aes(x="label_x", y="label_y", label="label"), data=labels.filter("label_left"), size=text_size, ha="right", **spread)
        + geom_text(aes(x="label_x", y="label_y", label="label"), data=labels.filter(~pl.col("label_left")), size=text_size, ha="left", **spread)
        + geom_segment(aes(x="label_x", y="label_y", xend="clinvar_auroc", yend="proteingym_rho"), data=perlof_label, color="#808080", size=0.3)
        + geom_text(aes(x="label_x", y="label_y", label="label"), data=perlof_label, size=text_size, ha="right", va="bottom")
        + scale_y_continuous(expand=(0.08, 0))
        + scale_x_continuous(trans=_logit_trans(), breaks=[0.7, 0.9, 0.95, 0.99])
        + scale_color_identity(guide=None)
        + scale_fill_identity(guide=None)
        + labs(x=xlab, y=ylab)
        + theme(figure_size=figure_size, axis_title_x=element_text(linespacing=1.4))
    )
    missense_only = benchmark_means.filter("missense_only")
    if label_missense_only and missense_only.height:
        plot += annotate(
            "text", x=missense_only["clinvar_low"].min(), y=missense_only["proteingym_high"].max() + 0.015,
            label="missense only", size=text_size, fontstyle="italic", color="#666666", ha="left", va="bottom",
        )
    return plot


# ── Fig 2c: BRCA1/2 fraction pathogenic ───────────────────────────────────

# not the missense blue for "Not LOFTEE HC": that group is not only missense
BRCA_SERIES_COLORS = {"Not LOFTEE HC": CLASS_COLORS["Synonymous"], "LOFTEE HC": CLASS_COLORS["LOFTEE HC"]}
PI_AXIS_TITLE = "Fraction of pathogenic variants, π"
PI_SCORE_RANGE = (-0.1, 1.25)


def _brca_histogram(variants, show_bin_edges, figure_size):
    """Histogram (log₁₀(n + 1)) of the PERLoF scores of `variants` (score, series), LOFTEE HC and the
    other variants on top of each other."""
    histogram = (
        variants.with_columns(histogram_bin=(pl.col("score") / BRCA_HISTOGRAM_BIN_WIDTH).floor())
        .group_by("series", "histogram_bin")
        .agg(n_variants=pl.len())
        .with_columns(
            pl.col("series").cast(pl.String).cast(pl.Enum(list(BRCA_SERIES_COLORS))),
            xmin=pl.col("histogram_bin") * BRCA_HISTOGRAM_BIN_WIDTH,
            xmax=(pl.col("histogram_bin") + 1) * BRCA_HISTOGRAM_BIN_WIDTH,
            log_count=(pl.col("n_variants") + 1).log10(),
        )
        .sort("series")
    )
    plot = ggplot(histogram)
    if show_bin_edges:
        plot += geom_vline(xintercept=COARSE_BIN_EDGES, linetype="dotted", color="grey", size=0.3)
    return (
        plot
        + geom_rect(aes(xmin="xmin", xmax="xmax", ymin=0, ymax="log_count", fill="series"), alpha=0.6)
        + scale_fill_manual(values=BRCA_SERIES_COLORS, name="")
        + coord_cartesian(xlim=PI_SCORE_RANGE)
        + labs(x="PERLoF score", y=COUNT_AXIS_TITLE)
        + theme_paper(figure_size=(figure_size[0], figure_size[1] * 0.3), legend_position="bottom", legend_title=element_blank(),
                      axis_title_y=element_text(size=6), plot_margin_top=0, legend_key_size=6)
    )


def panel_2c(fraction_by_bin, variants, show_bin_edges=True, figure_size=mm(SINGLE_COLUMN_MM, 75)):
    """Fraction of pathogenic BRCA1/2 variants π by PERLoF score bin over the histogram of the
    scores, in the layout of the calibration panels (a composition): `fraction_by_bin` (score, pi,
    lo, hi, sparse [drawn open, faded and not connected]) and `variants` (score, series [key of
    BRCA_SERIES_COLORS]). `show_bin_edges`: dotted lines at the four coarse bins."""
    bins = fraction_by_bin.sort("score")
    curve = ggplot(bins.filter(~pl.col("sparse")), aes("score", "pi"))
    if show_bin_edges:
        curve += geom_vline(xintercept=COARSE_BIN_EDGES, linetype="dotted", color="grey", size=0.3)
    curve = (
        curve
        + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey", size=0.4)
        + geom_hline(yintercept=0, color="grey", size=0.3)
        + geom_linerange(aes(ymin="lo", ymax="hi"), size=0.4)
        + geom_line(size=0.5)
        + geom_point(size=1.2)
        + geom_linerange(aes(ymin="lo", ymax="hi"), data=bins.filter("sparse"), size=0.4, alpha=0.35)
        + geom_point(data=bins.filter("sparse"), size=1.2, fill="white", stroke=0.4, alpha=0.6)
        + coord_cartesian(xlim=PI_SCORE_RANGE, ylim=(-0.05, 1.05))
        + labs(x="", y=PI_AXIS_TITLE)
        + theme_paper(figure_size=(figure_size[0], figure_size[1] * 0.7), axis_text_x=element_blank(), axis_title_x=element_blank(),
                      axis_title_y=element_text(size=6), plot_margin_bottom=0)
    )
    return StackRatio([curve, _brca_histogram(variants, show_bin_edges, figure_size)], [2.6, 1])


def panel_2c_smooth(smooth_fit, variants, figure_size=mm(SINGLE_COLUMN_MM, 75)):
    """As `panel_2c` with a smooth fit of π over the score instead of bins: `smooth_fit` (score, pi,
    lo, hi: the fit and its bootstrap band on a grid of scores)."""
    curve = (
        ggplot(smooth_fit.sort("score"), aes("score", "pi"))
        + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey", size=0.4)
        + geom_hline(yintercept=0, color="grey", size=0.3)
        + geom_ribbon(aes(ymin="lo", ymax="hi"), fill="#000000", alpha=0.15)
        + geom_line(size=0.5)
        + coord_cartesian(xlim=PI_SCORE_RANGE, ylim=(-0.05, 1.05))
        + labs(x="", y=PI_AXIS_TITLE)
        + theme_paper(figure_size=(figure_size[0], figure_size[1] * 0.7), axis_text_x=element_blank(), axis_title_x=element_blank(),
                      axis_title_y=element_text(size=6), plot_margin_bottom=0)
    )
    return StackRatio([curve, _brca_histogram(variants, False, figure_size)], [2.6, 1])


# ── Fig 2d: BRCA1/2 AUROC ─────────────────────────────────────────────────


def panel_2d(auroc, figure_size=mm(SINGLE_COLUMN_MM, 70)):
    """AUROC of pathogenic vs. benign case-control evidence per score and stratum of `auroc`
    (stratum, score, label, color, value, ci_low, ci_high, n_pos, n_neg, mark [text next to the
    row, or null]); strata in their order in the table, scores sorted by their value in the first.
    A score can be missing from a stratum (e.g. LOFTEE HC among missense variants)."""
    auroc = relabel(auroc)  # tables exported before the renaming say "PerLoF"
    strata = auroc["stratum"].unique(maintain_order=True).to_list()
    label_order = auroc.filter(pl.col("stratum") == strata[0]).sort("value")["label"].to_list()
    label_order = [*[lab for lab in auroc["label"].unique().sort().to_list() if lab not in label_order], *label_order]
    facet_title = {
        row["stratum"]: f"{row['stratum']}\n{row['n_pos']:,} pathogenic, {row['n_neg']:,} benign"
        for row in auroc.select("stratum", "n_pos", "n_neg").unique().iter_rows(named=True)
    }
    auroc = _with_fill(auroc, "score").with_columns(
        pl.col("label").cast(pl.Enum(label_order)),
        facet=pl.col("stratum").replace_strict(facet_title).cast(pl.Enum([facet_title[st] for st in strata])),
    )
    return (
        ggplot(auroc, aes("value", "label", color="color"))
        + geom_vline(xintercept=0.5, linetype="dashed", color="grey", size=0.4)
        + geom_segment(aes(x="ci_low", xend="ci_high", yend="label"), size=0.4)
        + geom_point(aes(fill="fill"), size=1.2, stroke=0.5)
        + geom_text(aes(x=1.03, label="mark"), data=auroc.drop_nulls("mark"), ha="left", size=4.5, color="black")
        + facet_wrap("facet", ncol=len(strata))
        + scale_color_identity(guide=None)
        + scale_fill_identity(guide=None)
        + scale_x_continuous(breaks=[0.5, 1])
        # the axis runs on to the right of 1, for the marks
        + coord_cartesian(xlim=(0.4, 1.95))
        + labs(x="AUROC, pathogenic vs. benign", y="")
        + theme_paper(figure_size=figure_size, strip_text=element_text(size=6))
    )


# ── Fig 2e: structured vs. unstructured protein regions ───────────────────

STRUCTURE_ROWS = [PERLOF, "am_pathogenicity", "cpt1_llr", "esmc_llr", "alphagenome_avi", "cadd_raw"]
REGION_OFFSET = 0.14  # the two regions of a score are drawn this far above and below its row


def panel_2e(plddt_means, rows=STRUCTURE_ROWS, figure_size=mm(DOUBLE_COLUMN_MM, 60)):
    """Per score, its value on missense variants inside (filled, upper) and outside (open, lower)
    structured protein regions with their CIs, joined by a line, one facet per benchmark:
    `plddt_means` (benchmark [facet title], annotation, label, color, inside_mean, inside_ci_low,
    inside_ci_high, outside_mean, outside_ci_low, outside_ci_high). `rows`: the scores shown, sorted
    by their value outside structured regions in the first facet."""
    plddt_means = relabel(plddt_means)  # tables exported before the renaming say "PerLoF"
    df = _facet_enum(plddt_means.filter(pl.col("annotation").is_in(rows)), "benchmark")
    first = df.filter(pl.col("facet") == df["facet"].dtype.categories[0]).sort("outside_mean")["label"].to_list()
    label_order = [*[lab for lab in df["label"].unique().sort().to_list() if lab not in first], *first]
    df = df.with_columns(row=pl.col("label").replace_strict({label: i for i, label in enumerate(label_order)}, return_dtype=pl.Float64))
    df = df.with_columns(inside_y=pl.col("row") + REGION_OFFSET, outside_y=pl.col("row") - REGION_OFFSET)
    return (
        ggplot(df, aes(color="color"))
        + geom_segment(aes(x="outside_mean", xend="inside_mean", y="outside_y", yend="inside_y"), size=0.3, alpha=0.6)
        + geom_segment(aes(x="inside_ci_low", xend="inside_ci_high", y="inside_y", yend="inside_y"), size=0.4)
        + geom_segment(aes(x="outside_ci_low", xend="outside_ci_high", y="outside_y", yend="outside_y"), size=0.4)
        + geom_point(aes("inside_mean", "inside_y", fill="color"), size=1.3, stroke=0.4)
        + geom_point(aes("outside_mean", "outside_y"), fill="white", size=1.3, stroke=0.4)
        + facet_wrap("facet", ncol=df["facet"].n_unique(), scales="free_x")
        + scale_color_identity(guide=None)
        + scale_fill_identity(guide=None)
        + scale_y_continuous(breaks=list(range(len(label_order))), labels=label_order, expand=(0, 0.6))
        + labs(x="●  structured (pLDDT > 70)        ○  unstructured (pLDDT ≤ 70)", y="")
        + theme_paper(figure_size=figure_size, strip_text=element_text(size=6), panel_grid_major_y=element_blank())
    )


# ══ Supplementary figures ═════════════════════════════════════════════════

# ── Shared: one row per score ─────────────────────────────────────────────


NOTE_COLOR = "#808080"  # the grey of the notes inside a panel


def _note(x, y, text, va="top", size=7, ha="left"):
    """Grey text inside a panel at (x, y), its left edge there (or `ha`)."""
    return annotate("text", x=x, y=y, label=text, color=NOTE_COLOR, size=size, family=FONT_FAMILY, ha=ha, va=va)


# the score groups of configs/benchmarks.yaml (the scores' colours), as the legend names them, in its order; "deeprvat"
# is PERLoF's colour; RovHer (trained on association significance) has its own group, "heritability"
SCORE_GROUP_LABELS = {
    "deeprvat": "Phenotype objective", "heritability": "Heritability objective", "plof": "pLoF (LOFTEE)", "missense": "Missense", "genetic_diversity": "Genetic diversity",
    "conservation": "Conservation", "splicing": "Splicing", "expression": "Expression",
}


def panel_score_legend(annotations, ncol=None, figure_size=mm(DOUBLE_COLUMN_MM, 8), text_pt=7, align="center"):
    """The colour legend of the panels that colour scores by their group: a dot and the group's name for each colour
    of `annotations` (the scores in PERLoF's colour are "Phenotype objective", whatever their group),
    `ncol` per row (default: one row), as a plot of its own, to place once under a figure. The keys are laid out in
    points (the labels' widths measured in the paper's font, `text_pt`): equal gaps between them. `align`: the keys "center"ed
    in the figure or flush "right"."""
    colors = {}
    for annotation in annotations:
        if annotation in SCORE_GROUPS:
            group = "deeprvat" if SCORE_COLORS[annotation] == PERLOF_COLOR else SCORE_GROUPS[annotation]
            colors.setdefault(group, SCORE_COLORS[annotation])
    groups = [group for group in SCORE_GROUP_LABELS if group in colors]
    labels = [SCORE_GROUP_LABELS[g] for g in groups]
    ncol = ncol or len(groups)
    dot_gap, key_gap, row_pt = 6, 14, 1.7 * text_pt  # dot to label, label to next dot; row spacing (pt)
    font = FontProperties(family=FONT_FAMILY, size=text_pt)
    width = [TextPath((0, 0), label, prop=font).get_extents().width for label in labels]
    column = [max(width[k] for k in range(col, len(labels), ncol)) + dot_gap + key_gap for col in range(ncol)]
    keys = pl.DataFrame({
        "label": labels, "color": [colors[g] for g in groups],
        "x": [float(sum(column[: k % ncol])) for k in range(len(labels))],
        "y": [-row_pt * float(k // ncol) for k in range(len(labels))],
    })
    width_pt, height_pt = figure_size[0] * 72, figure_size[1] * 72
    n_rows = -(-len(labels) // ncol)
    return (
        ggplot(keys, aes("x", "y"))
        + geom_point(aes(y=f"y + {0.35 * text_pt}", color="color"), size=1.6)  # at mid x-height
        + geom_text(aes(x=f"x + {dot_gap}", label="label"), size=text_pt, family=FONT_FAMILY, ha="left", va="baseline")
        + scale_color_identity(guide=None)
        # one data unit per point, the keys centred or flush right
        + scale_x_continuous(limits=((-(width_pt - sum(column) + key_gap) / 2, (width_pt + sum(column) - key_gap) / 2) if align == "center"
                                     else (sum(column) - key_gap - width_pt, sum(column) - key_gap)), expand=(0, 0))
        + scale_y_continuous(limits=(-row_pt * (n_rows - 1) / 2 - height_pt / 2 + text_pt * 0.35, -row_pt * (n_rows - 1) / 2 + height_pt / 2 + text_pt * 0.35), expand=(0, 0))
        + theme_void()
        + theme(figure_size=figure_size, plot_background=element_rect(fill="white", color="white"))
    )


def _facet_enum(df, facet_col, facet_titles=None):
    """`facet`: `facet_col` as an Enum in its order in `df`, renamed with `facet_titles`."""
    values = df[facet_col].unique(maintain_order=True).to_list()
    titles = {value: (facet_titles or {}).get(value, value) for value in values}
    return df.with_columns(facet=pl.col(facet_col).replace_strict(titles).cast(pl.Enum([titles[value] for value in values])))


def panel_score_points(summary, xlab, ref=None, facet_col=None, facet_titles=None, free_x=False, ncol=None,
                       bracket=None, bracket_over=None, note=None, figure_size=mm(SINGLE_COLUMN_MM, 80), theme=theme_paper,
                       text_size=None, order=None, split=None, split_gap=0.05, bracket_room=0.08,
                       bracket_label_va="center"):
    """One row per score with its value and CI: `summary` (annotation, label, color, mean, ci_low,
    ci_high, and `facet_col` if given). Scores are sorted by their value in the first facet, in the
    same order in every facet, or in `order` (annotations, top to bottom). `ref`: a dashed reference line. `bracket`: a label (e.g. the
    p-value of PERLoF against each of them) for a bracket on the right spanning every score
    but PERLoF (or the scores of `bracket_over`, a list of annotations: adjacent rows); one facet only. `note`: grey text in the bottom right, in the bottom row (the lowest scores: empty
    there; e.g. the variants and the number of genes). `theme`: the plot's theme (a function of theme settings). `text_size`: of the note and the
    bracket's label (default: 7 and 6 pt). `split`: annotations shown in a block of their own below the others, the y axis
    broken between the two (e.g. the missense-only scores); one facet only, and the bracket's scores all in the top block.
    `split_gap`: the space between the blocks, as a fraction of the figure width (plotnine's panel_spacing_y).
    `bracket_room`: the room right of the bracket for its label, as a fraction of the x range of the CIs (raise it for a
    larger or multi-line label). `bracket_label_va`: where the label sits along the bracket: "center" (on its middle),
    "bottom" (from its lower end upwards: for a short bracket at the bottom of the panel, with rows above it) or "top"
    (from its upper end downwards)."""
    summary = relabel(summary)  # tables exported before the renaming say "PerLoF"
    summary = summary.with_columns(facet_value=pl.lit("") if facet_col is None else pl.col(facet_col))
    summary = _with_fill(_facet_enum(summary, "facet_value", facet_titles))
    first = summary.filter(pl.col("facet") == summary["facet"].dtype.categories[0]).sort("mean")["label"].to_list()
    if order is not None:  # bottom to top on the discrete axis
        to_label = dict(summary.select("annotation", "label").unique().iter_rows())
        first = [to_label[a] for a in order[::-1] if a in to_label]
    label_order = [*[lab for lab in summary["label"].unique().sort().to_list() if lab not in first], *first]
    summary = summary.with_columns(pl.col("label").cast(pl.Enum(label_order)))
    top_order = label_order  # the rows of the block the bracket is in, bottom to top
    settings = {}
    if split is not None:
        if facet_col is not None:
            raise ValueError("split: one facet only")
        summary = summary.with_columns(
            block=pl.when(pl.col("annotation").is_in(split)).then(pl.lit(BLOCKS[1])).otherwise(pl.lit(BLOCKS[0])).cast(pl.Enum(BLOCKS))
        )
        top_labels = set(summary.filter(pl.col("block") == BLOCKS[0])["label"].cast(pl.String))
        top_order = [lab for lab in label_order if lab in top_labels]
        settings = dict(strip_text_y=element_blank(), strip_background_y=element_blank(), panel_spacing_y=split_gap)
    plot = ggplot(summary, aes("mean", "label", color="color"))
    if ref is not None:
        plot += geom_vline(xintercept=ref, linetype="dashed", color="grey", size=0.4)
    plot = (
        plot
        + geom_segment(aes(x="ci_low", xend="ci_high", yend="label"), size=0.4)
        + geom_point(aes(fill="fill"), size=1.3, stroke=0.4)
        + scale_color_identity(guide=None)
        + scale_fill_identity(guide=None)
        + labs(x=xlab, y="")
        + theme(figure_size=figure_size, strip_text=element_text(size=6), **settings)
    )
    if facet_col is not None:
        plot += facet_wrap("facet", ncol=ncol or summary["facet"].n_unique(), scales="free_x" if free_x else "fixed")
    if split is not None:  # each block as tall as its rows
        rows = [summary.filter(pl.col("block") == block).height for block in BLOCKS]
        plot += facet_grid("block ~ .", scales="free_y", space={"x": [1], "y": rows})
    if note is not None:
        plot += _annotate("text", None if split is None else BLOCKS[1], x=summary["ci_high"].max(), y=1, label=note,
                          color=NOTE_COLOR, size=text_size or 7, family=FONT_FAMILY, ha="right", va="center")
    if bracket is not None:
        if facet_col is not None:
            raise ValueError("bracket: one facet only")
        plot += _bracket(summary, top_order, bracket, size=text_size or 6, over=bracket_over,
                         block=None if split is None else BLOCKS[0], room=bracket_room, label_va=bracket_label_va)
    return plot


BLOCKS = ["top", "bottom"]  # the two blocks of a split panel_score_points, top to bottom
_ANNOTATE_POSITIONS = ("x", "xend", "y", "yend", "label")
_ANNOTATE_GEOMS = {"segment": geom_segment, "text": geom_text, "blank": geom_blank}


def _annotate(geom, block=None, **values):
    """annotate(geom, **values), or, in a split panel_score_points, the same in `block` (of BLOCKS) only."""
    if block is None:
        return annotate(geom, **values)
    positions = {key: [value] for key, value in values.items() if key in _ANNOTATE_POSITIONS}
    params = {key: value for key, value in values.items() if key not in _ANNOTATE_POSITIONS}
    data = pl.DataFrame(positions).with_columns(block=pl.lit(block).cast(pl.Enum(BLOCKS)))
    return _ANNOTATE_GEOMS[geom](aes(**{key: key for key in positions}), data=data, inherit_aes=False, **params)


def _bracket(summary, label_order, label, size=6, over=None, block=None, room=0.08, label_va="center"):
    """The layers of a bracket right of the CIs over the rows of every score but PERLoF (or of the
    annotations `over`), with `label` beside it, running along it. `label_order`: the rows of its panel (or of `block`
    of a split panel), bottom to top."""
    rows_of = pl.col("annotation") != PERLOF if over is None else pl.col("annotation").is_in(over)
    others = summary.filter(rows_of)["label"].cast(pl.String).to_list()
    rows = [label_order.index(lab) + 1 for lab in others]  # positions on the discrete y axis
    low, high = min(rows) - 0.3, max(rows) + 0.3
    span = summary["ci_high"].max() - min(summary["ci_low"].min(), 0)
    x = summary["ci_high"].max() + 0.06 * span
    tick = 0.02 * span
    label_y = {"center": (low + high) / 2, "bottom": low, "top": high}[label_va]
    return [
        _annotate("segment", block, x=x, xend=x, y=low, yend=high, color="black", size=0.4),
        _annotate("segment", block, x=x - tick, xend=x, y=low, yend=low, color="black", size=0.4),
        _annotate("segment", block, x=x - tick, xend=x, y=high, yend=high, color="black", size=0.4),
        # its left edge a gap right of the bracket, whatever the text size
        _annotate("text", block, x=x + 0.015 * span, y=label_y, label=label, angle=-90, size=size, va=label_va, ha="left"),
        _annotate("blank", block, x=x + room * span, y=high),  # room for the label
    ]


# ── S1: calibration per model ────────────────────────────────────────────

S1_CLASS_ORDER = ["All", "Missense / inframe", "LOFTEE HC", "Synonymous"]


def panels_s1(calibration_variants, trait_type, min_genes, min_variants, figure_size=mm(DOUBLE_COLUMN_MM, 90)):
    """One calibration row (four class facets, `_calibration_panel` in the "facets" layout) per
    model of `calibration_variants` (as for `panel_1b`, with `model`), titled "<model>,
    <trait_type>"; PERLoF first. Returns {model: plot}."""
    models = calibration_variants["model"].unique().sort().to_list()
    return {
        model: _calibration_panel(
            calibration_variants.filter(pl.col("model") == model), min_genes, min_variants, figure_size, "facets", S1_CLASS_ORDER
        )
        + labs(title=f"{model}, {trait_type}")
        for model in models
    }


# ── S2: calibration across genes ──────────────────────────────────────────


def panel_s2a(gene_slopes, slope_summary, figure_size=mm(SINGLE_COLUMN_MM, 80)):
    """Per gene, the effect implied for a PERLoF score of 1 (γ, with its standard error) against the
    gene's pLoF effect β₁: `gene_slopes` (beta1, gamma, gamma_se). `slope_summary` (one row: mu,
    mu_lo, mu_hi, tau, tau_lo, tau_hi, n_genes): the mean slope μ (solid) and μ ± τ (dotted), next to
    the identity (dashed)."""
    summary = slope_summary.row(0, named=True)
    limit = gene_slopes.select(pl.max_horizontal(pl.col("beta1").abs().max(), pl.col("gamma").abs().quantile(0.99))).item() * 1.05
    lines = pl.DataFrame({
        "slope": [1.0, summary["mu"], summary["mu"] - summary["tau"], summary["mu"] + summary["tau"]],
        "linetype": ["dashed", "solid", "dotted", "dotted"],
        "color": ["#808080", PERLOF_COLOR, PERLOF_COLOR, PERLOF_COLOR],
    })
    text = (f"μ = {summary['mu']:.2f} [{summary['mu_lo']:.2f}, {summary['mu_hi']:.2f}]\n"
            f"τ = {summary['tau']:.2f} [{summary['tau_lo']:.2f}, {summary['tau_hi']:.2f}]\n{summary['n_genes']:,} genes")
    gene_slopes = gene_slopes.with_columns(lo=pl.col("gamma") - pl.col("gamma_se"), hi=pl.col("gamma") + pl.col("gamma_se"))
    return (
        ggplot(gene_slopes, aes("beta1", "gamma"))
        + geom_hline(yintercept=0, color="grey", size=0.3)
        + geom_vline(xintercept=0, color="grey", size=0.3)
        + geom_linerange(aes(ymin="lo", ymax="hi"), size=0.2, color="#B3B3B3", alpha=0.6)
        + geom_point(size=0.5, alpha=0.6, stroke=0)
        + geom_abline(aes(slope="slope", intercept=0, linetype="linetype", color="color"), data=lines, size=0.4)
        + scale_color_identity(guide=None)
        + scale_linetype_identity(guide=None)
        + annotate("text", x=-limit * 0.95, y=limit * 0.95, label=text, ha="left", va="top", size=5.5)
        + coord_cartesian(xlim=(-limit, limit), ylim=(-limit, limit))
        + labs(x="Gene pLoF effect, β₁ (trait SD)", y="Effect at PERLoF score 1, γ (trait SD)")
        + theme_paper(figure_size=figure_size)
    )


def panel_s2b(ratio_by_pval, figure_size=mm(DOUBLE_COLUMN_MM, 55)):
    """Observed effect β̂ / β₁ by bin of the gene burden p-value, per variant class:
    `ratio_by_pval` (variant_class, pval_bin, ratio, lo, hi), classes and bins in their order."""
    ratio_by_pval = _facet_enum(ratio_by_pval.with_columns(pl.col("variant_class").cast(pl.String)), "variant_class").with_columns(
        pl.col("pval_bin").cast(pl.String).str.strip_chars()
    )
    return (
        ggplot(ratio_by_pval, aes("pval_bin", "ratio", group=1))
        + geom_hline(yintercept=0, color="grey", size=0.3)
        + geom_linerange(aes(ymin="lo", ymax="hi"), size=0.4)
        + geom_line(size=0.5)
        + geom_point(size=1.3)
        + facet_wrap("facet", scales="free_y", ncol=4)
        + labs(x="Gene burden p-value bin (1 = weakest, 5 = strongest association)", y="Observed effect, β̂ / β₁")
        + theme_paper(figure_size=figure_size, panel_spacing_x=0.04)
    )


ANCHOR_LABELS = {"naive": "uncorrected", "mle": "conditional MLE", "mse": "MSE combination"}
ANCHOR_COLORS = {"uncorrected": "#4D4D4D", "conditional MLE": "#D55E00", "MSE combination": "#0072B2"}


def panel_s2c(ratio_by_pval_corrected, figure_size=mm(DOUBLE_COLUMN_MM, 62)):
    """As `panel_s2b` with the anchor β₁ uncorrected and after the two winner's-curse corrections:
    `ratio_by_pval_corrected` (variant_class, pval_bin, anchor [naive, mle, mse], ratio, lo, hi)."""
    df = _facet_enum(ratio_by_pval_corrected.with_columns(pl.col("variant_class").cast(pl.String)), "variant_class").with_columns(
        pl.col("pval_bin").cast(pl.String).str.strip_chars(),
        anchor=pl.col("anchor").cast(pl.String).replace_strict(ANCHOR_LABELS).cast(pl.Enum(list(ANCHOR_COLORS))),
    )
    dodge = position_dodge(width=0.5)
    return (
        ggplot(df, aes("pval_bin", "ratio", color="anchor", group="anchor"))
        + geom_hline(yintercept=0, color="grey", size=0.3)
        + geom_linerange(aes(ymin="lo", ymax="hi"), position=dodge, size=0.4)
        + geom_line(position=dodge, size=0.5)
        + geom_point(position=dodge, size=1.2)
        + facet_wrap("facet", scales="free_y", ncol=4)
        + scale_color_manual(values=ANCHOR_COLORS, name="Anchor β₁")
        + labs(x="Gene burden p-value bin (the two weakest bins are left out)", y="Observed effect, β̂ / β₁")
        + theme_paper(figure_size=figure_size, panel_spacing_x=0.04, legend_position="bottom")
    )


# ── S3: where PERLoF and LOFTEE disagree ──────────────────────────────────

DISCORDANT_COLORS = {"LC, rescued": "#0072B2", "HC, demoted": "#D55E00"}
DISCORDANT_LABELS = {
    "LC, rescued": "LOFTEE LC, PERLoF high vs. LOFTEE LC, PERLoF low",
    "HC, demoted": "LOFTEE HC, PERLoF low vs. LOFTEE HC, PERLoF high",
}


def _loftee_cells(df):
    """`cell` in words (LOFTEE_CELL_LABELS), the first cell on top of a y axis."""
    return df.with_columns(
        cell=pl.col("cell").cast(pl.String).replace_strict(LOFTEE_CELL_LABELS).cast(pl.Enum(list(LOFTEE_CELL_LABELS.values())[::-1]))
    )


def panel_s3a(cell_composition, figure_size=mm(DOUBLE_COLUMN_MM, 55)):
    """Share of the variants of each LOFTEE x PERLoF cell with each consequence or annotation:
    `cell_composition` (cell, feature, share, n_variants), features in their order."""
    features = cell_composition["feature"].unique(maintain_order=True).to_list()
    cell_label = {
        row["cell"]: f"{LOFTEE_CELL_LABELS[row['cell']]}\n(n = {row['n_variants']:,})"
        for row in cell_composition.select(pl.col("cell").cast(pl.String), "n_variants").unique().iter_rows(named=True)
    }
    df = cell_composition.with_columns(
        cell=pl.col("cell").cast(pl.String).replace_strict(cell_label).cast(pl.Enum([cell_label[c] for c in list(LOFTEE_CELL_LABELS)[::-1] if c in cell_label])),
        feature=pl.col("feature").cast(pl.Enum(features)),
        percent=pl.col("share") * 100,
        text=(pl.col("share") * 100).round(0).cast(pl.Int64).cast(pl.String),
    )
    return (
        ggplot(df, aes("feature", "cell", fill="percent"))
        + geom_tile(color="white", size=0.4)
        + geom_text(aes(label="text"), size=5.5)
        + scale_fill_gradient2(low="#FFFFFF", mid="#FFFFFF", high=PERLOF_COLOR, midpoint=0, limits=(0, 100), name="% of the cell's variants")
        + labs(x="", y="")
        + theme_paper(figure_size=figure_size, axis_text_x=element_text(rotation=30, ha="right"), panel_grid_major=element_blank(),
                      axis_text_y=element_text(linespacing=1.4), legend_position="right")
    )


def panel_s3b(outcomes_by_type, figure_size=mm(SINGLE_COLUMN_MM, 105)):
    """As `panel_1d` within variant type: `outcomes_by_type` (variant_type, cell, outcome [effect,
    clinvar], value, lo, hi, n_variants)."""
    variant_types = outcomes_by_type["variant_type"].cast(pl.String).unique(maintain_order=True).to_list()
    df = _loftee_cells(outcomes_by_type).with_columns(
        pl.col("variant_type").cast(pl.String).cast(pl.Enum(variant_types)),
        outcome=pl.col("outcome").cast(pl.String).replace_strict(LOFTEE_OUTCOME_LABELS).cast(pl.Enum(list(LOFTEE_OUTCOME_LABELS.values()))),
        count_text=pl.col("n_variants").map_elements(lambda n: f"n = {n:,}", return_dtype=pl.String),
    )
    return (
        ggplot(df, aes("value", "cell"))
        + geom_segment(aes(x="lo", xend="hi", yend="cell"), size=0.4)
        + geom_point(size=1.3)
        + geom_text(aes(x="hi", label="count_text"), nudge_y=0.35, size=4.5, ha="right", color="#4D4D4D")
        + facet_grid("variant_type ~ outcome", scales="free_x")
        + scale_x_continuous(breaks=breaks_extended(3))
        + labs(x="", y="")
        + theme_paper(figure_size=figure_size, panel_spacing_x=0.02, axis_title_x=element_blank(), strip_text=element_text(size=6))
    )


FEATURE_KIND_TITLES = {
    "Variant type: Δ % of variants": "Variant type (difference in % of variants)",
    "Within variant type: Δ % of variants": "Within variant type (difference in % of variants)",
    "Within variant type: standardised mean difference": "Within variant type (standardised mean difference)",
}


def panel_s3c(feature_effects, figure_size=mm(SINGLE_COLUMN_MM, 125)):
    """Annotation differences between each discordant cell and its concordant neighbour:
    `feature_effects` (feature, kind, contrast [LC, rescued; HC, demoted], effect, lo, hi), features
    and kinds in their order. One plot per kind, each as tall as its number of features (a
    composition), with the legend under the last one."""
    kinds = feature_effects["kind"].cast(pl.String).unique(maintain_order=True).to_list()
    dodge = position_dodge(width=0.6)
    plots, n_features = [], []
    for kind in kinds:
        of_kind = feature_effects.filter(pl.col("kind").cast(pl.String) == kind)
        features = of_kind["feature"].cast(pl.String).unique(maintain_order=True).to_list()
        of_kind = of_kind.with_columns(
            pl.col("feature").cast(pl.String).cast(pl.Enum(features[::-1])),  # the first one on top
            pl.col("contrast").cast(pl.String).cast(pl.Enum(list(DISCORDANT_COLORS))),
        )
        last = kind == kinds[-1]
        plots.append(
            # features on x and flipped: position_dodge only dodges along x
            ggplot(of_kind, aes("feature", "effect", color="contrast"))
            + geom_hline(yintercept=0, color="grey", size=0.3)
            + geom_linerange(aes(ymin="lo", ymax="hi"), position=dodge, size=0.4)
            + geom_point(position=dodge, size=1.1)
            + coord_flip()
            + scale_color_manual(values=DISCORDANT_COLORS, labels=DISCORDANT_LABELS, name="", drop=False)
            + guides(color=guide_legend(ncol=1))
            + labs(x="", y="Discordant − concordant\n(higher = more damaging)" if last else "", title=FEATURE_KIND_TITLES.get(kind, kind))
            + theme_paper(
                figure_size=(figure_size[0], figure_size[1] / len(kinds)), plot_title=element_text(size=6, weight="normal", ha="left"),
                legend_position="bottom" if last else "none", legend_title=element_blank(),
                **({} if last else {"axis_title_x": element_blank()}),
            )
        )
        n_features.append(len(features))
    return StackRatio(plots, n_features)


def panel_s3d(splice_score_bins, figure_size=mm(SINGLE_COLUMN_MM, 65)):
    """Observed effect of LOFTEE HC splice-site variants by PERLoF score quintile:
    `splice_score_bins` (score, ratio, lo, hi)."""
    return (
        ggplot(splice_score_bins.sort("score"), aes("score", "ratio"))
        + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey", size=0.4)
        + geom_hline(yintercept=0, color="grey", size=0.3)
        + geom_linerange(aes(ymin="lo", ymax="hi"), size=0.4, color=PERLOF_COLOR)
        + geom_line(size=0.5, color=PERLOF_COLOR)
        + geom_point(size=1.3, color=PERLOF_COLOR)
        + labs(x="PERLoF score (quintile mean)", y="Observed effect, β̂ / β₁")
        + theme_paper(figure_size=figure_size)
    )


CALLED_COLORS = {"HC": CLASS_COLORS["LOFTEE HC"], "LC": CLASS_COLORS["Missense / inframe"]}


def panel_s3e(cutoff_sweep, figure_size=mm(SINGLE_COLUMN_MM, 75)):
    """Observed effect of the LoF variants PERLoF calls LC (the lowest-scoring share) and HC, over
    the share called LC, with LOFTEE's own split as diamonds: `cutoff_sweep` (method [PERLoF,
    LOFTEE], called [HC, LC], lc_share, ratio, lo, hi)."""
    cutoff_sweep = relabel(cutoff_sweep)  # tables exported before the renaming say "PerLoF"
    sweep, loftee = cutoff_sweep.filter(pl.col("method") == "PERLoF").sort("lc_share"), cutoff_sweep.filter(pl.col("method") == "LOFTEE")
    return (
        ggplot(sweep, aes("lc_share", "ratio", color="called", shape="method"))
        + geom_hline(yintercept=1.0, linetype="dashed", color="grey", size=0.4)
        + geom_vline(xintercept=loftee["lc_share"].to_list()[:1], linetype="dotted", color="grey", size=0.4)
        + geom_linerange(aes(ymin="lo", ymax="hi"), size=0.4)
        + geom_line(size=0.5)
        + geom_point(size=1.3)
        + geom_linerange(aes(ymin="lo", ymax="hi"), data=loftee, size=0.4)
        + geom_point(data=loftee, size=1.6, fill="white", stroke=0.5)
        + scale_shape_manual(values={"PERLoF": "o", "LOFTEE": "D"}, name="Split by")
        + scale_color_manual(values=CALLED_COLORS, name="Called")
        + guides(color=guide_legend(order=1), shape=guide_legend(order=2))
        + labs(x="Share of LoF variants called LC\n(lowest PERLoF scores)", y="Observed effect, β̂ / β₁")
        + theme_paper(figure_size=figure_size, legend_position="bottom", legend_box="vertical", legend_key_size=7,
                      axis_title_x=element_text(linespacing=1.4))
    )


def panel_s3f(lof_roc, figure_size=mm(SINGLE_COLUMN_MM, 80)):
    """ROC of ClinVar P/LP vs. B/LB among LoF variants: `lof_roc` (series [PERLoF: the curve;
    LOFTEE HC call: one point], fpr, tpr, auc)."""
    lof_roc = relabel(lof_roc)  # tables exported before the renaming say "PerLoF"
    curve, point = lof_roc.filter(pl.col("series") == "PERLoF"), lof_roc.filter(pl.col("series") != "PERLoF")
    text = f"AUC\nPERLoF {curve['auc'][0]:.3f}\nLOFTEE HC call {point['auc'][0]:.3f}"
    return (
        ggplot(curve, aes("fpr", "tpr"))
        + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey", size=0.4)
        + geom_path(color=PERLOF_COLOR, size=0.6)
        + geom_point(data=point, shape="D", size=2, fill="white", color="black", stroke=0.5)
        + annotate("text", x=0.97, y=0.04, label=text, ha="right", va="bottom", size=5)
        + coord_cartesian(xlim=(0, 1), ylim=(0, 1))
        + scale_x_continuous(breaks=[0, 0.5, 1])
        + labs(x="False positive rate\n(ClinVar B/LB)", y="True positive rate (ClinVar P/LP)")
        + theme_paper(figure_size=figure_size, axis_title_x=element_text(linespacing=1.4))
    )


# ── S4: UKBBGym pairwise heatmap ──────────────────────────────────────────


def panel_s4e(pairwise, figure_size=mm(SINGLE_COLUMN_MM + 20, 105)):
    """Paired comparison of all scores on shared gene-trait pairs: `pairwise` (x, y [labels],
    x_rank, y_rank [0 = best], mean_diff [y − x], p_value [Wilcoxon, null on the diagonal])."""
    order = pairwise.select("x", "x_rank").unique().sort("x_rank")["x"].to_list()
    df = pairwise.with_columns(
        pl.col("x").cast(pl.Enum(order)),
        pl.col("y").cast(pl.Enum(order[::-1])),
        stars=pl.when(pl.col("p_value") < 0.001).then(pl.lit("***")).when(pl.col("p_value") < 0.01).then(pl.lit("**"))
        .when(pl.col("p_value") < 0.05).then(pl.lit("*")).otherwise(pl.lit("")),
    )
    return (
        ggplot(df, aes("x", "y", fill="mean_diff"))
        + geom_tile(color="white", size=0.3)
        + geom_text(aes(label="stars"), size=5, va="center")
        + scale_fill_gradient2(low="#2C7BB6", mid="#FFFFFF", high="#D7191C", midpoint=0, name="Score Y − X\n(mean Spearman ρ)")
        + labs(x="Score X", y="Score Y")
        + theme_paper(figure_size=figure_size, axis_text_x=element_text(rotation=45, ha="right"), panel_grid_major=element_blank(),
                      legend_position="bottom")
    )


# ── S6: structured vs. unstructured regions ───────────────────────────────

REGION_SHAPES = {"pLDDT high (structured)": "o", "pLDDT low": "^"}


def panel_s6(plddt_means, figure_size=mm(DOUBLE_COLUMN_MM, 95)):
    """Per score, its value inside (circle) and outside (triangle) structured protein regions,
    joined by a line, one facet per benchmark: `plddt_means` (benchmark [facet title], annotation,
    label, color, inside_mean, outside_mean). Scores sorted by their inside value in the first facet."""
    plddt_means = relabel(plddt_means)  # tables exported before the renaming say "PerLoF"
    df = _with_fill(_facet_enum(plddt_means, "benchmark"))
    first = df.filter(pl.col("facet") == df["facet"].dtype.categories[0]).sort("inside_mean")["label"].to_list()
    label_order = [*[lab for lab in df["label"].unique().sort().to_list() if lab not in first], *first]
    df = df.with_columns(pl.col("label").cast(pl.Enum(label_order)))
    inside, outside = list(REGION_SHAPES)
    points = pl.concat([
        df.select("facet", "label", "color", "fill", value="inside_mean", region=pl.lit(inside)),
        df.select("facet", "label", "color", "fill", value="outside_mean", region=pl.lit(outside)),
    ]).with_columns(pl.col("region").cast(pl.Enum(list(REGION_SHAPES))))
    return (
        ggplot(df, aes(y="label", color="color"))
        + geom_segment(aes(x="outside_mean", xend="inside_mean", yend="label"), size=0.4)
        + geom_point(aes("value", shape="region", fill="fill"), data=points, size=1.4, stroke=0.4)
        + facet_wrap("facet", ncol=df["facet"].n_unique(), scales="free_x")
        + scale_color_identity(guide=None)
        + scale_fill_identity(guide=None)
        + scale_shape_manual(values=REGION_SHAPES, name="")
        + labs(x="", y="")
        + theme_paper(figure_size=figure_size, legend_position="bottom", legend_title=element_blank(), axis_title_x=element_blank(),
                      strip_text=element_text(size=6))
    )


# adjustText settings of the scatter of many scores: labels move freely, with a leader line when moved
SCATTER_LABEL_SPREAD = {"expand": (1.1, 1.3), "force_text": (0.6, 1.2), "force_static": (0.4, 0.8), "force_explode": (0.3, 1.0),
                        "arrowprops": {"arrowstyle": "-", "color": "#B3B3B3", "lw": 0.3}}
# stronger: the labels of a dense cluster in a small panel (Figure 1f) pushed further apart, with leader lines
SCATTER_LABEL_SPREAD_STRONG = {"expand": (1.4, 1.9), "force_text": (2.5, 4.0), "force_static": (0.8, 1.5), "force_explode": (1.5, 3.0),
                               "force_pull": (0.002, 0.002), "iter_lim": 3000, "time_lim": 3, "ensure_inside_axes": True,
                               "arrowprops": {"arrowstyle": "-", "color": "#B3B3B3", "lw": 0.3}}


def _placed_labels(df, label_place, spans, text_size, x="inside_mean", y="outside_mean"):
    """geom_text layers of the score labels of `df` at the fixed positions of `label_place` (see panel_plddt_scatter)."""
    place = [(label, *label_place.get(label, ("right", "bottom", -0.01, 0.01))) for label in df["label"]]
    d = df.with_columns(
        ha=pl.Series([p[1] for p in place]), va=pl.Series([p[2] for p in place]),
        label_x=pl.col(x) + pl.Series([p[3] for p in place]) * spans[0],
        label_y=pl.col(y) + pl.Series([p[4] for p in place]) * spans[1],
    )
    return [geom_text(g, aes("label_x", "label_y", label="label"), ha=ha, va=va, size=text_size, inherit_aes=False)
            for (ha, va), g in d.partition_by("ha", "va", as_dict=True).items()]


def _expanded(low, high, expand):
    """The limits of a continuous scale over [low, high] with plotnine's `expand` ((mult, add) or (mult, add, mult, add))."""
    mult_low, add_low, mult_high, add_high = expand if len(expand) == 4 else (*expand, *expand)
    return low - (high - low) * mult_low - add_low, high + (high - low) * mult_high + add_high


NOTE_INSET = 0.025  # of a panel's width and height: the gap between a corner note and the panel's edges


def panel_plddt_scatter(plddt_means, metric, title=None, subtitle=None, inside="pLDDT > 70", outside="pLDDT ≤ 70", show_ci=True, note=None, figure_size=mm(SINGLE_COLUMN_MM, 80), theme=theme_paper, text_size=7,
                        note_corner="top left", note_size=None, x_expand=(0.05, 0), y_expand=(0.05, 0), adjust=None,
                        label_place=None):
    """Per score its mean inside (x) vs. outside (y) structured regions; `note`: grey text in the top left corner of the
    panel (e.g. the variants and the number of genes; `note_corner`: "top left" or "bottom right", the empty one);
    `theme`: the plot's theme (a function of theme settings); `text_size`: of the score labels and the note (`note_size`:
    the note's, if given); `x_expand`, `y_expand`: the scales' `expand` (the room for the labels), the panel's limits
    set from them, so that the note is in the corner. `adjust`: adjustText's settings for the labels (default
    SCATTER_LABEL_SPREAD; stronger forces separate dense clusters in small panels). `label_place`: fixed label positions
    instead of adjustText (a dense cluster in a small panel), {label: (ha, va, dx, dy)} with dx, dy fractions of the axis
    ranges from the point; labels not in it sit above left of their point ("right", "bottom", -0.01, 0.01)."""
    note_size = note_size or text_size
    df = _with_fill(relabel(plddt_means))  # tables exported before the renaming say "PerLoF"
    x_low, x_high = _expanded(df["inside_ci_low" if show_ci else "inside_mean"].min(), df["inside_ci_high" if show_ci else "inside_mean"].max(), x_expand)
    y_low, y_high = _expanded(df["outside_ci_low" if show_ci else "outside_mean"].min(), df["outside_ci_high" if show_ci else "outside_mean"].max(), y_expand)
    dx, dy = NOTE_INSET * (x_high - x_low), NOTE_INSET * (y_high - y_low)
    plot = (
        ggplot(df, aes("inside_mean", "outside_mean")) 
        # + geom_abline(intercept=0, slope=1, linetype="dashed", color="grey", size=0.4)
    )
    if note is not None and note_corner == "bottom right":
        plot += _note(x_high - dx, y_low + dy, note, va="bottom", ha="right", size=note_size)
    elif note is not None:
        plot += _note(x_low + dx, y_high - dy, note, size=note_size)
    if show_ci:
        plot += geom_linerange(aes(ymin="outside_ci_low", ymax="outside_ci_high"), color="#B3B3B3", size=0.3)
        plot += geom_segment(aes(x="inside_ci_low", xend="inside_ci_high", yend="outside_mean"), color="#B3B3B3", size=0.3)
    return (
        plot
        + geom_point(aes(color="color", fill="fill"), size=1.6, stroke=0.4)
        + (geom_text(aes(label="label"), size=text_size, adjust_text=adjust or SCATTER_LABEL_SPREAD, ha="right", va="bottom")
           if label_place is None else _placed_labels(df, label_place, (x_high - x_low, y_high - y_low), text_size))
        + scale_x_continuous(limits=(x_low, x_high), expand=(0, 0))
        + scale_y_continuous(limits=(y_low, y_high), expand=(0, 0))
        + scale_color_identity(guide=None)
        + scale_fill_identity(guide=None)
        + labs(x=f"{metric}, {inside}", y=f"{metric}, {outside}", title=title, subtitle=subtitle)
        + theme(figure_size=figure_size, plot_subtitle=element_text(size=9))
    )


# ── S7: BRCA1/2 in full ───────────────────────────────────────────────────

PI_ROW, BRCA_COUNT_ROW = "π", "log₁₀(n + 1)"
BRCA_HISTOGRAM_BIN_WIDTH = 0.05


def panel_s7a(fraction_by_bin, variants, figure_size=mm(DOUBLE_COLUMN_MM, 130)):
    """Fraction of pathogenic variants π by PERLoF score in four bins, per gene (columns) and study
    set (rows), over the histogram of the scores: `fraction_by_bin` (dataset, gene, series, score,
    pi, lo, hi) and `variants` (dataset, gene, series, score), both in the order of their datasets
    and genes."""
    datasets = fraction_by_bin["dataset"].cast(pl.String).unique(maintain_order=True).to_list()
    genes = fraction_by_bin["gene"].cast(pl.String).unique(maintain_order=True).to_list()
    rows = [f"{dataset}\n{row}" for dataset in datasets for row in (PI_ROW, BRCA_COUNT_ROW)]

    def placed(df, row):
        return df.with_columns(
            row=pl.format("{}\n{}", pl.col("dataset").cast(pl.String), pl.lit(row)).cast(pl.Enum(rows)),
            gene=pl.col("gene").cast(pl.String).cast(pl.Enum(genes)),
            series=pl.col("series").cast(pl.String).cast(pl.Enum(list(BRCA_SERIES_COLORS))),
        )

    bins = placed(fraction_by_bin, PI_ROW)
    histogram = placed(
        variants.with_columns(histogram_bin=(pl.col("score") / BRCA_HISTOGRAM_BIN_WIDTH).floor())
        .group_by("dataset", "gene", "series", "histogram_bin")
        .agg(n_variants=pl.len()),
        BRCA_COUNT_ROW,
    ).with_columns(
        xmin=pl.col("histogram_bin") * BRCA_HISTOGRAM_BIN_WIDTH,
        xmax=(pl.col("histogram_bin") + 1) * BRCA_HISTOGRAM_BIN_WIDTH,
        log_count=(pl.col("n_variants") + 1).log10(),
    )
    panels = bins.select("row", "gene").unique()
    return (
        ggplot(bins, aes("score", "pi", color="series"))
        + geom_vline(xintercept=COARSE_BIN_EDGES, linetype="dotted", color="grey", size=0.3)
        + geom_abline(aes(slope="slope", intercept="intercept"), data=panels.with_columns(slope=1.0, intercept=0.0), linetype="dashed", color="grey", size=0.4)
        + geom_rect(aes(xmin="xmin", xmax="xmax", ymin=0, ymax="log_count", fill="series"), data=histogram, inherit_aes=False, alpha=0.6)
        + geom_linerange(aes(ymin="lo", ymax="hi"), size=0.4)
        + geom_line(size=0.5)
        + geom_point(size=1.2)
        + facet_grid("row ~ gene", scales="free_y", space={"x": [1] * len(genes), "y": [3, 1] * len(datasets)})
        + scale_color_manual(values=BRCA_SERIES_COLORS, name="")
        + scale_fill_manual(values=BRCA_SERIES_COLORS, guide=None)
        + coord_cartesian(xlim=(-0.1, 1.2))
        + labs(x="PERLoF score", y="Fraction of pathogenic variants, π  |  variants, log₁₀(n + 1)")
        + theme_paper(figure_size=figure_size, legend_position="bottom", legend_title=element_blank(), strip_text=element_text(size=6))
    )


def panel_s7b(odds_ratios, figure_size=mm(DOUBLE_COLUMN_MM, 95)):
    """Breast cancer odds ratio by PERLoF score bin (line) and of all LOFTEE HC variants (single
    point), per gene and study set: `odds_ratios` (dataset, gene, series [PERLoF bin, LOFTEE HC
    (all)], score, odds_ratio, lo, hi)."""
    odds_ratios = relabel(odds_ratios)  # tables exported before the renaming say "PerLoF"
    series_colors = {"PERLoF bin": PERLOF_COLOR, "LOFTEE HC (all)": CLASS_COLORS["LOFTEE HC"]}
    datasets = odds_ratios["dataset"].cast(pl.String).unique(maintain_order=True).to_list()
    genes = odds_ratios["gene"].cast(pl.String).unique(maintain_order=True).to_list()
    df = odds_ratios.with_columns(
        pl.col("dataset").cast(pl.String).cast(pl.Enum(datasets)), pl.col("gene").cast(pl.String).cast(pl.Enum(genes)),
        pl.col("series").cast(pl.String).cast(pl.Enum(list(series_colors))),
    ).sort("score")
    return (
        ggplot(df, aes("score", "odds_ratio", color="series"))
        + geom_hline(yintercept=1, color="grey", size=0.3)
        + geom_linerange(aes(ymin="lo", ymax="hi"), size=0.4)
        + geom_line(data=df.filter(pl.col("series") == "PERLoF bin"), size=0.5)
        + geom_point(size=1.2)
        + facet_grid("dataset ~ gene")
        + scale_y_log10()
        + scale_color_manual(values=series_colors, name="")
        + coord_cartesian(xlim=(-0.05, 1.05))
        + labs(x="PERLoF score (group mean)", y="Breast cancer odds ratio")
        + theme_paper(figure_size=figure_size, legend_position="bottom", legend_title=element_blank(), strip_text=element_text(size=6))
    )


def panel_s7d(roc_curves, figure_size=mm(DOUBLE_COLUMN_MM, 85)):
    """ROC curves on the case-control evidence labels, one facet per stratum: `roc_curves`
    (stratum, score, label, color, false_positive_rate, true_positive_rate), in curve order."""
    roc_curves = relabel(roc_curves)  # tables exported before the renaming say "PerLoF"
    labels = roc_curves.select("label", "color").unique(maintain_order=True)
    df = _facet_enum(roc_curves.with_columns(pl.col("stratum").cast(pl.String)), "stratum").with_columns(
        pl.col("label").cast(pl.Enum(labels["label"].to_list()))
    )
    return (
        ggplot(df, aes("false_positive_rate", "true_positive_rate", color="label", linetype="label"))
        + geom_abline(slope=1, intercept=0, linetype="dashed", color="grey", size=0.4)
        + geom_path(size=0.5)
        + facet_wrap("facet", ncol=df["facet"].n_unique())
        + scale_color_manual(values=dict(labels.iter_rows()), name="")
        # scores of one category share a color in configs/benchmarks.yaml: the line type tells them apart
        + scale_linetype_manual(values=dict(zip(labels["label"].to_list(), ["solid", "dashed", "dotted", "dashdot"] * 3)), name="")
        + labs(x="False positive rate (benign evidence)", y="True positive rate (pathogenic evidence)")
        + theme_paper(figure_size=figure_size, legend_position="bottom", legend_title=element_blank())
    )
