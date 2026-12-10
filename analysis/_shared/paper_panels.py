"""The panels of the paper figures in the paper style: one function per panel type, called by the figure notebooks
(`paper_style.FIGURE_LAYOUTS` names the notebook of every panel)."""

import polars as pl
from plotnine import *

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from mizani.transforms import trans
from scipy.special import expit, logit

from paper_style import (
    relabel,
    DOUBLE_COLUMN_MM,
    FONT_FAMILY,
    PERLOF,
    PERLOF_COLOR,
    SCORE_COLORS,
    SCORE_GROUPS,
    SINGLE_COLUMN_MM,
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


# ── Fig 1c: variance explained ────────────────────────────────────────────


# ── Fig 1d: PERLoF refines LOFTEE ─────────────────────────────────────────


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


# ── Fig 2d: BRCA1/2 AUROC ─────────────────────────────────────────────────


# ── Fig 2e: structured vs. unstructured protein regions ───────────────────


# ══ Supplementary figures ═════════════════════════════════════════════════

# ── Shared: one row per score ─────────────────────────────────────────────


NOTE_COLOR = "#808080"  # the grey of the notes inside a panel


def _note(x, y, text, va="top", size=7, ha="left"):
    """Grey text inside a panel at (x, y), its left edge there (or `ha`)."""
    return annotate("text", x=x, y=y, label=text, color=NOTE_COLOR, size=size, family=FONT_FAMILY, ha=ha, va=va)


# the score groups of configs/benchmarks.yaml (the scores' colours), as the legend names them, in its order; "perlof"
# is PERLoF's colour; RovHer (trained on association significance) has its own group, "heritability"
SCORE_GROUP_LABELS = {
    "perlof": "Phenotype objective", "heritability": "Heritability objective", "plof": "pLoF (LOFTEE)", "missense": "Missense", "genetic_diversity": "Genetic diversity",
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
            group = "perlof" if SCORE_COLORS[annotation] == PERLOF_COLOR else SCORE_GROUPS[annotation]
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


# ── S2: calibration across genes ──────────────────────────────────────────


# ── S3: where PERLoF and LOFTEE disagree ──────────────────────────────────


# ── S4: UKBBGym pairwise heatmap ──────────────────────────────────────────


# ── S6: structured vs. unstructured regions ───────────────────────────────


# adjustText settings of the scatter of many scores: labels move freely, with a leader line when moved
SCATTER_LABEL_SPREAD = {"expand": (1.1, 1.3), "force_text": (0.6, 1.2), "force_static": (0.4, 0.8), "force_explode": (0.3, 1.0),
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


