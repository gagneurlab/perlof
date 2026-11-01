"""Style of the paper figures: the themes, the sizes, the colors and labels of the scores, the
compositions with relative panel sizes, saving figures, and where the panels' tables and the
figures are written. Used by paper_panels.py, calibration_plots.py, the figure notebooks and
paper_figures/paper_figures.ipynb.

Colors and labels of the scores are those of configs/benchmarks.yaml, unchanged.
"""

import copy
import os
import re
from pathlib import Path

import matplotlib as mpl
import numpy as np
import polars as pl
import yaml
from matplotlib import font_manager
from plotnine import *
from plotnine.composition import Beside, Compose, Stack

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA_DIR = HERE.parent / "paper_figures" / "data"  # <panel_id>.parquet, written by the source notebooks
OUTPUT_DIR = HERE.parent / "paper_figures" / "output"  # <name>.{pdf,png,svg}

# figure sizes in mm
SINGLE_COLUMN_MM = 89
ONE_AND_HALF_COLUMN_MM = 120
DOUBLE_COLUMN_MM = 183
MAX_HEIGHT_MM = 240
MM_PER_INCH = 25.4

# The first of these that is installed. Nimbus Sans (the Helvetica clone of Linux systems) is not
# among them: it has no combining circumflex or subscript digits (β̂ / β₁).
FONT_FAMILIES = ["Arial", "Helvetica", "DejaVu Sans"]
_installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
FONT_FAMILY = next(family for family in FONT_FAMILIES if family in _installed_fonts)

# PERLOF = "p29_permask_balanced_hcz3_ens4"  # the one PERLoF model (PERLoF+ is dropped)
PERLOF = "perlof_leakyt"

_variant_scores = yaml.safe_load((REPO / "configs" / "benchmarks.yaml").read_text())["variant_scores"]
# score (column name) -> color / label, as in configs/benchmarks.yaml
SCORE_COLORS = {score: settings["color"] for scores in _variant_scores.values() for score, settings in scores.items()}
SCORE_LABELS = {score: settings["label"] for scores in _variant_scores.values() for score, settings in scores.items()}
SCORE_GROUPS = {score: group for group, scores in _variant_scores.items() for score in scores}  # score -> its group (colour)
PERLOF_COLOR = SCORE_COLORS[PERLOF]
PERLOF_LABEL = SCORE_LABELS[PERLOF]  # "PERLoF": how every figure writes the model's name


OLD_PERLOF_SPELLING = "PerLoF"  # how tables exported before the renaming write the model


def relabel(frame):
    """`frame` with "PerLoF" written as PERLOF_LABEL in every string column and every column name: the tables
    exported before the model was renamed (and their data keys, such as the LOFTEE x PerLoF cell names, or a
    "PerLoF" score column) carry the old spelling. Apply it to every table a notebook reads from an earlier
    export."""
    frame = frame.rename(lambda name: name.replace(OLD_PERLOF_SPELLING, PERLOF_LABEL))
    return frame.with_columns(pl.col(pl.String).str.replace_all(OLD_PERLOF_SPELLING, PERLOF_LABEL, literal=True))

# variant classes of the calibration panels, as in the calibration notebooks
CLASS_COLORS = {"Missense / inframe": "#0072B2", "Synonymous": "#999999", "LOFTEE HC": "#D55E00", "All": "#000000"}


def theme_pub(**kwargs):
    """The base theme of all figures: 7 pt, light major grid, black border; `theme_paper` sets the paper's font."""
    return theme_bw(base_size=7) + theme(
        panel_grid_minor=element_blank(),
        panel_grid_major=element_line(color="#EBEBEB", size=0.3),
        panel_border=element_rect(color="black", size=0.4),
        strip_background=element_blank(),
        strip_text=element_text(size=9),
        axis_ticks=element_line(color="black", size=0.3),
        axis_text=element_text(color="black", size=9),
        legend_key=element_blank(),
        legend_title=element_text(size=9),
        legend_text=element_text(size=9),
        plot_title=element_text(size=11, weight="bold", ha="left"),
    ) + theme(**kwargs)  # per-plot settings on top, so they can override the ones above


def theme_paper(**kwargs):
    """`theme_pub` in the paper's font and sizes: 7 pt text, 6 pt axis and legend text, an 8 pt
    bold panel letter (`labs(tag=...)`) at the top left, white background."""
    return theme_pub(
        text=element_text(family=FONT_FAMILY, size=9),
        axis_title=element_text(size=9),
        axis_text=element_text(color="black", size=8),
        axis_ticks=element_line(color="black", size=0.4),
        strip_text=element_text(size=9),
        legend_title=element_text(size=8),
        legend_text=element_text(size=8),
        plot_title=element_text(size=9, weight="bold", ha="left"),
        plot_tag=element_text(size=10, weight="bold"),
        plot_tag_location="margin",
        plot_tag_position="topleft",
        panel_background=element_rect(fill="white"),
        plot_background=element_rect(fill="white", color="white"),
        panel_border=element_rect(color="black", size=0.4),
        panel_grid_major=element_line(color="#EBEBEB", size=0.3),
        panel_grid_minor=element_blank(),
    ) + theme(**kwargs)



# a value grid more visible than theme_panel's, still behind the data: for theme_panel(panel_grid_major_x=PANEL_GRID, ...)
PANEL_GRID = element_line(color="#D9D9D9", size=0.35)


def theme_panel(**kwargs):
    """`theme_paper` as fig_calibration's scatter panels and fig_perlof_atlas: no border, axis lines, a very light grid,
    no legend, a 7 pt bold title."""
    return theme_paper(panel_border=element_blank(), axis_line=element_line(color="black", size=0.4),
                       panel_grid_major=element_line(color="#F2F2F2", size=0.3), panel_grid_minor=element_blank(),
                       legend_position="none", plot_title=element_text(size=7, weight="bold", ha="left")) + theme(**kwargs)

def mm(width_mm, height_mm):
    """A `figure_size` (inches) from mm."""
    return (width_mm / MM_PER_INCH, height_mm / MM_PER_INCH)


def panel_letter(plot, letter):
    """`plot` with its panel letter; a composed panel has it on its first plot."""
    if isinstance(plot, Compose):
        lettered = copy.copy(plot)
        lettered.items = [panel_letter(plot.items[0], letter), *plot.items[1:]]
        return lettered
    return plot + labs(tag=letter)


def empty_panel(letter):
    """An empty panel that only has its letter: the place of a panel drawn elsewhere."""
    return ggplot() + labs(tag=letter) + theme_void() + theme(
        text=element_text(family=FONT_FAMILY),
        plot_tag=element_text(size=8, weight="bold"),
        plot_tag_location="margin",
        plot_tag_position="topleft",
        plot_background=element_rect(fill="white", color="white"),
    )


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


def save_figure(p, name, width_mm, height_mm, fig_dir=None):
    """Writes a plot, or a figure composed of several (plotnine.composition), to
    <fig_dir>/<name>.{pdf,png,svg} (fig_dir: OUTPUT_DIR if not given); png at 300 dpi, text kept
    as text in pdf and svg."""
    fig_dir = OUTPUT_DIR if fig_dir is None else Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    sized = p + theme(figure_size=mm(width_mm, height_mm))  # a composed figure takes its size from the theme
    with mpl.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        for ext in ["pdf", "png", "svg"]:
            if isinstance(p, Compose):
                sized.save(fig_dir / f"{name}.{ext}", dpi=300)
            else:
                sized.save(fig_dir / f"{name}.{ext}", dpi=300, verbose=False)
    return p


LETTER_OFFSET_MM = (0.5, 3.2)  # of a panel letter's baseline from the top left corner of its panel
_SVG_ROOT = re.compile(r"<svg\b[^>]*>")


def assemble_figure(name, placements, width_mm, height_mm):
    """Writes OUTPUT_DIR/<name>.{svg,pdf,png}: the panels of `placements` ((panel name, x, y in mm
    from the top left, letter or None)), each as `save_figure` wrote its svg, at its own size, with
    its letter at the same offset from its corner in every panel.

    For figures whose panels differ in size or are compositions themselves: plotnine.composition
    (0.15) aligns the axis titles of all plots of a figure with each other, which pulls such panels
    apart. The panels stay vector graphics; the png is rendered from the svg at 300 dpi."""
    # cairosvg loads the cairo library at import; on macOS, Homebrew's lib dir is not searched by default
    if Path("/opt/homebrew/lib").is_dir():
        os.environ.setdefault("DYLD_FALLBACK_LIBRARY_PATH", "/opt/homebrew/lib")
    import cairosvg

    parts = []
    for index, (panel, x_mm, y_mm, letter) in enumerate(placements):
        svg = (OUTPUT_DIR / f"{panel}.svg").read_text()
        root = _SVG_ROOT.search(svg)
        view_box = re.search(r'viewBox="([^"]*)"', root.group(0)).group(1)
        panel_width, panel_height = (float(v) * MM_PER_INCH / 72 for v in view_box.split()[2:])  # pt -> mm
        body = svg[root.end() : svg.rindex("</svg>")]
        # the ids of a panel (clip paths, glyphs) are only unique within its own file
        body = re.sub(r'id="([^"]+)"', rf'id="p{index}-\1"', body)
        body = re.sub(r'url\(#([^)]+)\)', rf'url(#p{index}-\1)', body)
        body = re.sub(r'href="#([^"]+)"', rf'href="#p{index}-\1"', body)
        parts.append(
            f'<svg x="{x_mm}mm" y="{y_mm}mm" width="{panel_width:.3f}mm" height="{panel_height:.3f}mm" viewBox="{view_box}">{body}</svg>'
        )
        if letter:
            parts.append(
                f'<text x="{x_mm + LETTER_OFFSET_MM[0]}mm" y="{y_mm + LETTER_OFFSET_MM[1]}mm" '
                f'style="font-family: \'{FONT_FAMILY}\'; font-size: 8pt; font-weight: bold">{letter}</text>'
            )
    figure = (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'width="{width_mm}mm" height="{height_mm}mm" viewBox="0 0 {width_mm} {height_mm}">'
        f'<rect width="100%" height="100%" fill="white"/>' + "".join(parts) + "</svg>"
    )
    # positions in mm are user units of the figure's viewBox
    figure = re.sub(r'(x|y|width|height)="([0-9.]+)mm"', r'\1="\2"', figure).replace(
        f'width="{width_mm}" height="{height_mm}" viewBox', f'width="{width_mm}mm" height="{height_mm}mm" viewBox', 1
    )
    figure = figure.replace("font-size: 8pt", f"font-size: {8 * MM_PER_INCH / 72:.3f}px")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f"{name}.svg").write_text(figure)
    cairosvg.svg2pdf(bytestring=figure.encode(), write_to=str(OUTPUT_DIR / f"{name}.pdf"))
    cairosvg.svg2png(bytestring=figure.encode(), write_to=str(OUTPUT_DIR / f"{name}.png"), dpi=300, background_color="white")
    return OUTPUT_DIR / f"{name}.png"
