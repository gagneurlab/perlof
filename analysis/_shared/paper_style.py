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
DATA_DIR = HERE.parent / "data"  # all tables the notebooks share: panel tables, data-notebook exports (one folder each), downloads
# the data root (as perlof.paths, without importing perlof): PERLOF_DATA, else data/ in the repository; the inputs of
# the data notebooks (annotations, experiments, Genebass tables, third-party files under external/)
DATA_ROOT = Path(os.environ.get("PERLOF_DATA") or REPO / "data")
OUTPUT_DIR = HERE.parent / "paper_figures" / "output"  # <name>.{pdf,png,svg}
DEFAULT_OUTPUT_DIR = OUTPUT_DIR
# PAPER_OUTPUT_DIR overrides it (paper_figures_for_models.py: one output folder per model)
if os.environ.get("PAPER_OUTPUT_DIR"):
    OUTPUT_DIR = Path(os.environ["PAPER_OUTPUT_DIR"])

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

PERLOF = "perlof"
PERLOF = os.environ.get("PERLOF_MODEL") or PERLOF
# the model's experiment directory (under DATA_ROOT/experiments): the released model was trained as perlof_leakyt
PERLOF_EXPERIMENT = {"perlof": "perlof_leakyt"}.get(PERLOF, PERLOF)

print('using PERLoF model', PERLOF)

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
    """`theme_paper` as variant_effects_figure.ipynb's scatter panels and fig_perlof_atlas: no border, axis lines, a very light grid,
    no legend, a 7 pt bold title."""
    return theme_paper(panel_border=element_blank(), axis_line=element_line(color="black", size=0.4),
                       panel_grid_major=element_line(color="#F2F2F2", size=0.3), panel_grid_minor=element_blank(),
                       legend_position="none", plot_title=element_text(size=7, weight="bold", ha="left")) + theme(**kwargs)

# the larger text of the benchmarks, ClinVar, model-objective and gene-constraint figures; it replaces the text sizes
# the panel functions set (theme_panel's own, for the other figures, is unchanged)
LARGE_TEXT = dict(
    axis_text=element_text(color="black", size=9.5), axis_title=element_text(size=10.5),
    strip_text=element_text(size=10, weight="normal"), legend_text=element_text(size=9.5), legend_title=element_text(size=9.5),
    plot_title=element_text(size=10.5, weight="normal", ha="left"), plot_subtitle=element_text(size=9.5),
)
LARGE_TEXT_PT = 9  # the text inside their panels (score labels, notes, ρ, asterisks), for geom_text / annotate


def theme_figure(text_scale=1, **kwargs):
    """theme_panel with LARGE_TEXT (over the text sizes in `kwargs`), its sizes times `text_scale`."""
    scaled = {name: element_text(**{**el.properties, "size": el.properties["size"] * text_scale}) for name, el in LARGE_TEXT.items()}
    return theme_panel(**{**kwargs, **scaled})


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
    # a composed figure takes its size from the theme; `&` gives it to every plot (`+` only to the last, whose margins,
    # scaled by its own width / height, then differ from the others')
    sized = (p & theme(figure_size=mm(width_mm, height_mm))) if isinstance(p, Compose) else p + theme(figure_size=mm(width_mm, height_mm))
    with mpl.rc_context({"pdf.fonttype": 42, "svg.fonttype": "none"}):
        for ext in ["pdf", "png", "svg"]:
            if isinstance(p, Compose):
                sized.save(fig_dir / f"{name}.{ext}", dpi=300)
            else:
                sized.save(fig_dir / f"{name}.{ext}", dpi=300, verbose=False)
    return p


LETTER_OFFSET_MM = (0.5, 3.2)  # of a panel letter's baseline from the top left corner of its panel
_SVG_ROOT = re.compile(r"<svg\b[^>]*>")


def assemble_figure(name, placements, width_mm, height_mm, letter_size=8):
    """Writes OUTPUT_DIR/<name>.{svg,pdf,png}: the panels of `placements` ((panel name, x, y in mm
    from the top left, letter or None)), each as `save_figure` wrote its svg, at its own size, with
    its letter at the same offset from its corner in every panel (letter_size: in pt).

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
                f'style="font-family: \'{FONT_FAMILY}\'; font-size: {letter_size}pt; font-weight: bold">{letter}</text>'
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
    figure = figure.replace(f"font-size: {letter_size}pt", f"font-size: {letter_size * MM_PER_INCH / 72:.3f}px")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f"{name}.svg").write_text(figure)
    cairosvg.svg2pdf(bytestring=figure.encode(), write_to=str(OUTPUT_DIR / f"{name}.pdf"))
    cairosvg.svg2png(bytestring=figure.encode(), write_to=str(OUTPUT_DIR / f"{name}.png"), dpi=300, background_color="white")
    return OUTPUT_DIR / f"{name}.png"


_TEXT_WITH_TSPANS = re.compile(r"<text([^>]*)>((?:(?!</text>).)*?<tspan(?:(?!</text>).)*)</text>", re.S)
_TSPAN = re.compile(r'<tspan x="([-\d.e]+)" y="([-\d.e]+)" style="([^"]*)">([^<]*)</tspan>')


def _outline_math(svg):
    """The mathtext labels (a <text> of positioned <tspan>s: β̂, β_pLoF, ...) as glyph outlines: Figma's svg import
    collapses the tspans' own positions and sizes. Plain text stays text (editable in Figma)."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.path import Path
    from matplotlib.textpath import TextPath

    def glyphs(match):
        paths = []
        for x, y, style, char in _TSPAN.findall(match.group(2)):
            css = dict(item.split(":", 1) for item in style.replace(" ", "").split(";") if ":" in item)
            prop = FontProperties(family=css.get("font-family", FONT_FAMILY).strip("'"), style=css.get("font-style", "normal"),
                                  weight="bold" if css.get("font-weight", "400") in ("bold", "700") else "normal")
            char = char.replace("&#x2061;", "").replace("\u0302", "\u02c6")  # the hat of β̂: a spacing circumflex
            if not char.strip():
                continue
            tp = TextPath((0, 0), char, size=float(css["font-size"].rstrip("px")), prop=prop)
            x0, y0, d = float(x), float(y), []
            if char == "\u02c6":  # mathtext places the combining accent; the spacing one sits to its right
                x0 -= 0.2 * float(css["font-size"].rstrip("px"))
            for verts, code in tp.iter_segments(simplify=False):
                pts = " ".join(f"{x0 + verts[i]:.2f} {y0 - verts[i + 1]:.2f}" for i in range(0, len(verts), 2))
                d.append({Path.MOVETO: "M", Path.LINETO: "L", Path.CURVE3: "Q", Path.CURVE4: "C"}.get(code, "Z") + (" " + pts if code != Path.CLOSEPOLY else ""))
            if d:
                paths.append(f'<path d="{" ".join(d)}" style="fill: {css.get("fill", "#000000")}"/>')
        return f"<g{match.group(1)}>{''.join(paths)}</g>"

    return _TEXT_WITH_TSPANS.sub(glyphs, svg)


def figma_figure(name, placements, width_mm, height_mm, letter_size=8, layer_names=None):
    """Writes OUTPUT_DIR/<name>_figma.svg: the figure of `assemble_figure` (the same placements) as one flat svg for
    Figma: user units are pt (open it at 100 %: 1 px = 1 pt, the fonts at their printed sizes), each panel a named
    group (a layer in Figma; layer_names: panel -> name, else the panel's file name) moved into place instead of a
    nested <svg>, the letters as text layers, plain text kept as text (Arial), formulas (mathtext) as outlines."""
    pt = 72 / MM_PER_INCH
    layer_names = layer_names or {}
    parts = []
    for index, (panel, x_mm, y_mm, letter) in enumerate(placements):
        svg = (OUTPUT_DIR / f"{panel}.svg").read_text()
        root = _SVG_ROOT.search(svg)
        body = svg[root.end() : svg.rindex("</svg>")]
        body = re.sub(r"<style[^>]*>.*?</style>", "", body, flags=re.S)  # the panels' global style, set below once
        body = re.sub(r"<metadata>.*?</metadata>", "", body, flags=re.S)
        body = re.sub(r'id="([^"]+)"', rf'id="p{index}-\1"', body)
        body = re.sub(r'url\(#([^)]+)\)', rf'url(#p{index}-\1)', body)
        body = re.sub(r'href="#([^"]+)"', rf'href="#p{index}-\1"', body)
        label = layer_names.get(panel, panel)
        parts.append(f'<g id="{label}" transform="translate({x_mm * pt:.3f} {y_mm * pt:.3f})">{body}</g>')
        if letter:
            parts.append(
                f'<text id="letter {letter}" x="{(x_mm + LETTER_OFFSET_MM[0]) * pt:.3f}" y="{(y_mm + LETTER_OFFSET_MM[1]) * pt:.3f}" '
                f'style="font-family: \'{FONT_FAMILY}\'; font-size: {letter_size}px; font-weight: bold">{letter}</text>'
            )
    width, height = width_mm * pt, height_mm * pt
    figure = (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" version="1.1" '
        f'width="{width:.3f}" height="{height:.3f}" viewBox="0 0 {width:.3f} {height:.3f}">'
        f'<style type="text/css">*{{stroke-linejoin: round; stroke-linecap: butt}}</style>'
        f'<rect id="background" width="{width:.3f}" height="{height:.3f}" fill="white"/>' + "".join(parts) + "</svg>"
    )
    path = OUTPUT_DIR / f"{name}_figma.svg"
    # no clip groups around single labels: in Figma each would be a masked group, so the label is not directly clickable
    figure = re.sub(r'<g clip-path="url\(#[^)]+\)">\s*(<text\b(?:(?!</text>).)*</text>)\s*</g>', r"\1", figure, flags=re.S)
    path.write_text(_tidy_for_figma(_outline_math(figure)))
    return path


def _tidy_for_figma(svg):
    """Fewer layers for Figma, the same picture: no hidden backgrounds (matplotlib's white figure and axes patches), no
    zero-length tick stubs (Figma draws them as black squares), no empty texts or groups, no bookkeeping groups (only
    an id); circle markers as <circle>, tick marks (<use>) as paths, the tiles of a colour bar as one gradient rect,
    clip paths only on what crosses its clip box."""
    import xml.etree.ElementTree as ET

    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    q = lambda tag: f"{{{ns}}}{tag}"  # noqa: E731
    href = "{http://www.w3.org/1999/xlink}href"
    root = ET.fromstring(svg)
    defs = {el.get("id"): el for d in root.iter(q("defs")) for el in d if el.get("id")}
    num = lambda d: [float(v) for v in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", d)]  # noqa: E731
    clip_box = {}
    for cid, el in defs.items():
        rect = el.find(q("rect")) if el.tag == q("clipPath") else None
        if rect is not None:
            x, y = float(rect.get("x", 0)), float(rect.get("y", 0))
            clip_box[cid] = (x, y, x + float(rect.get("width")), y + float(rect.get("height")))
    white = re.compile(r"^fill: #ffffff(; stroke: #ffffff(; stroke-linejoin: miter)?)?$")
    circle = re.compile(r"^M (\S+) (\S+)(?: C(?: \S+){6}){8} z$")

    def bbox(el):
        if el.tag == q("circle"):
            cx, cy, r = (float(el.get(k)) for k in ("cx", "cy", "r"))
            return cx - r, cy - r, cx + r, cy + r
        v = num(el.get("d", ""))
        return (min(v[0::2]), min(v[1::2]), max(v[0::2]), max(v[1::2])) if len(v) >= 2 else None

    def clean(parent, depth):
        i = 0
        while i < len(parent):
            el = parent[i]
            tag = el.tag.split("}")[1]
            if tag in ("defs", "metadata", "style", "clipPath", "linearGradient"):
                i += 1
                continue
            if tag == "use" and el.get(href, "").lstrip("#") in defs:  # a tick mark: its path, moved
                src = defs[el.get(href).lstrip("#")]
                dx, dy = float(el.get("x", 0)), float(el.get("y", 0))
                v = num(src.get("d", ""))
                if src.tag == q("path") and len(v) == 4:
                    el = ET.Element(q("path"), {"d": f"M {v[0] + dx:.2f} {v[1] + dy:.2f} L {v[2] + dx:.2f} {v[3] + dy:.2f}",
                                                "style": el.get("style", src.get("style", ""))})
                    parent[i] = el
                    tag = "path"
            if tag == "path":
                d = re.sub(r"\s+", " ", el.get("d", "")).strip()
                el.set("d", d)
                m = circle.match(d)
                if len(num(d)) <= 2 or (white.match(el.get("style", "")) and len(num(d)) == 8):  # a tick stub, a background
                    parent.remove(el)
                    continue
                if m:
                    v = num(d)
                    xs, ys = v[0::2], v[1::2]
                    c = ET.Element(q("circle"), {"cx": f"{(max(xs) + min(xs)) / 2:.2f}", "cy": f"{(max(ys) + min(ys)) / 2:.2f}",
                                                 "r": f"{(max(xs) - min(xs) + max(ys) - min(ys)) / 4:.2f}"})
                    for k, val in el.attrib.items():
                        if k != "d":
                            c.set(k, val)
                    parent[i] = el = c
            if tag == "text" and not "".join(el.itertext()).strip():
                parent.remove(el)
                continue
            cp = el.get("clip-path")
            if cp:
                box, b = clip_box.get(cp[5:-1]), bbox(el) if el.tag in (q("path"), q("circle")) else None
                if box and b and b[0] > box[0] + 0.3 and b[1] > box[1] + 0.3 and b[2] < box[2] - 0.3 and b[3] < box[3] - 0.3:  # strictly inside (strokes too)
                    del el.attrib["clip-path"]
            if el.tag == q("g"):
                kids = list(el)
                # the tiles of a colour bar (rectangles of one height, each its own colour) -> one rect with a gradient
                rects = [num(k.get("d", "")) for k in kids if k.tag == q("path")]
                fills = [re.search(r"fill: (#[0-9a-f]{6})", k.get("style", "")) for k in kids]
                if len(kids) > 20 and len(rects) == len(kids) and all(len(r) == 8 for r in rects) and all(fills):
                    x0, x1 = min(min(r[0::2]) for r in rects), max(max(r[0::2]) for r in rects)
                    y0, y1 = min(min(r[1::2]) for r in rects), max(max(r[1::2]) for r in rects)
                    gid = f"gradient-{len(defs)}"
                    grad = ET.Element(q("linearGradient"), {"id": gid, "x1": "0", "y1": "0", "x2": "1", "y2": "0"})
                    for k in list(range(0, len(kids), max(1, len(kids) // 16))) + [len(kids) - 1]:
                        cx = (min(rects[k][0::2]) + max(rects[k][0::2])) / 2
                        ET.SubElement(grad, q("stop"), {"offset": f"{(cx - x0) / (x1 - x0):.4f}", "stop-color": fills[k].group(1)})
                    defs[gid] = grad
                    root.find(q("defs")).append(grad)
                    for k in kids:
                        el.remove(k)
                    el.attrib.pop("clip-path", None)
                    ET.SubElement(el, q("rect"), {"x": f"{x0:.2f}", "y": f"{y0:.2f}", "width": f"{x1 - x0:.2f}",
                                                  "height": f"{y1 - y0:.2f}", "fill": f"url(#{gid})"})
                    el.set("id", "PERLoF scale")
                else:
                    clean(el, depth + 1)
                if len(el) == 0:
                    parent.remove(el)
                    continue
                if depth > 0 and set(el.attrib) <= {"id"}:  # a bookkeeping group: its children in its place
                    parent.remove(el)
                    for j, k in enumerate(list(el)):
                        parent.insert(i + j, k)
                    i += len(el)
                    continue
            if depth > 0 and el.get("id") and el.tag != q("g"):
                del el.attrib["id"]  # matplotlib's ids (line2d_12, text_3) as layer names are noise
            i += 1

    if root.find(q("defs")) is None:
        root.insert(0, ET.Element(q("defs")))
    clean(root, 0)

    def merge_clips(parent):  # consecutive elements with the same clip path: one clipped group (one mask in Figma)
        for el in list(parent):
            if el.tag == q("g"):
                merge_clips(el)
        kids, out, run = list(parent), [], []
        for el in kids + [None]:
            cp = el.get("clip-path") if el is not None and el.tag != q("g") else None
            if run and cp != run[0].get("clip-path"):
                if len(run) > 1:
                    g = ET.Element(q("g"), {"clip-path": run[0].get("clip-path")})
                    for r in run:
                        del r.attrib["clip-path"]
                        g.append(r)
                    out.append(g)
                else:
                    out.extend(run)
                run = []
            if el is None:
                break
            (run if cp else out).append(el)
        for el in kids:
            parent.remove(el)
        parent.extend(out)

    merge_clips(root)
    return ET.tostring(root, encoding="unicode")


# ---------------------------------------------------------------------------------------------------------------------
# Figures 1 and 2: their layouts and their assembly
#
# Every panel is saved by its figure notebook at its size in the figure (`slot_mm`), so its fonts are the printed sizes
# (FIG_TEXT, as Fig. 1b and 1d); `assemble_layout` then places the svgs. Units: pt from the top left (1 pt = 1/72 in);
# 518 pt = 183 mm, the double column.

FIG_TEXT = dict(tick=8.5, axis=9, title=9.5, note=7.5, key=8, scale=8, letter=12)  # pt: every panel of Figures 1 and 2 (FIG1 of the notebooks)
FIGMA_DIR = HERE.parent / "paper_figures" / "figma"  # the drawings of Figma (svg exports)

# figure -> size (width, height) and its items: name -> (x, y, width, height, source). Source: "panel" (OUTPUT_DIR/<name>.svg,
# written by a figure notebook at this size), or a Figma drawing: (svg file in FIGMA_DIR, crop box (x0, y0, x1, y1) or
# None[, a box inside it whose elements are dropped]), scaled into the slot. A panel saved at another size is scaled into its slot too (aspect kept), a missing one is
# drawn as an empty, labelled slot.
FIGURE_LAYOUTS = {
    "fig1": dict(
        size=(488, 536),  # 172 x 189 mm
        # row 1: a (concept) | b (model); row 2: c (examples + key) | d; row 3: e + its legend | f + its legend
        items={
            "fig1_a_concept": (10, 6, 94, 140, ("fig1_a_concept.svg", None)),         # the old design, without the hat of the examples' y title that reaches into its box
            "fig1_b_model": (124, 22, 364, 118, ("Model Arch.svg", None)),          # the full width right of a, about centred on a's height
            "fig1_c_examples": (10, 156, 240, 182, "panel"),        # variant_effects_figure.ipynb
            "fig1_c_key": (252, 156, 104, 182, "panel"),            # variant_effects_figure.ipynb
            "fig1_d_consequences": (370, 156, 118, 182, "panel"),   # perlof_atlas_figure.ipynb
            "fig1_e_ukbbgym": (10, 352, 128, 178, "panel"),         # perlof_benchmarks_figure.ipynb
            "fig1_e_legend": (140, 392, 92, 90, "panel"),           # perlof_benchmarks_figure.ipynb: the score groups, one column
            "fig1_f_plddt": (242, 352, 154, 178, "panel"),          # perlof_benchmarks_figure.ipynb
            "fig1_f_legend": (398, 392, 90, 90, "panel"),           # perlof_benchmarks_figure.ipynb: as fig1_e_legend
        },
        letters={"a": (0, 6), "b": (112, 6), "c": (0, 156), "d": (360, 156), "e": (0, 352), "f": (232, 352)},
    ),
    "fig2": dict(
        size=(518, 600),  # 183 x 212 mm
        # row 1: a + its key | b + its legend (also of c); row 2: c | d (the benchmarks side by side, a colour key of the
        # models); rows 3-4: e over f | g (both rows)
        items={
            "fig2_a_disease": (12, 6, 140, 160, "panel"),               # variant_effects_figure.ipynb (BRCA2)
            "fig2_a_key": (154, 26, 84, 120, "panel"),                   # variant_effects_figure.ipynb: the point classes and lines of a
            "fig2_b_disease_rho": (250, 6, 166, 169, "panel"),          # ukbbgym_binary_traits.ipynb (UKBBGym, binary traits); its x axis at the height of a's
            "fig2_b_legend": (418, 30, 100, 90, "panel"),               # perlof_benchmarks_figure.ipynb: the score groups of b and c, one column
            "fig2_c_proteingym_clinvar": (12, 176, 240, 175, "panel"),  # perlof_benchmarks_figure.ipynb
            "fig2_d_objectives": (268, 176, 250, 175, "panel"),         # model_objectives_figure.ipynb: the three benchmarks side by side
            "fig2_e_constraint": (12, 361, 222, 74, "panel"),           # gene_constraint/af_dependency.ipynb: the equations
            "fig2_f_af": (12, 441, 222, 155, "panel"),                  # gene_constraint/af_dependency.ipynb
            "fig2_g_rank": (252, 361, 266, 234, "panel"),               # solverd_gene_ranking_figure_GEL.ipynb: GEL | Solve-RD, the legend above; its x axis at the height of f's
        },
        letters={"a": (0, 6), "b": (240, 6), "c": (0, 176), "d": (258, 176), "e": (0, 361), "f": (0, 441), "g": (242, 361)},
    ),
}


def theme_rank_panel(**kwargs):
    """The theme of the rank panels of Figure 2 (f: Genomics England, g: Solve-RD) and their supplement: theme_panel at the
    figures' text sizes (FIG_TEXT). One theme for both, so their fonts and grids match whichever notebook draws them."""
    return theme_panel(
        text=element_text(family=FONT_FAMILY, size=FIG_TEXT["axis"]),
        axis_text=element_text(color="black", size=FIG_TEXT["tick"]), axis_title=element_text(size=FIG_TEXT["axis"]),
        strip_text=element_text(size=FIG_TEXT["axis"], ha="left"), strip_background=element_blank(),
        legend_title=element_blank(), legend_text=element_text(size=FIG_TEXT["key"]),
        panel_grid_major=element_line(color="#EBEBEB", size=0.3), plot_title=element_blank(),
    ) + theme(**kwargs)


def slot_mm(figure, name):
    """(width, height) in mm of panel `name` in `figure` (FIGURE_LAYOUTS): the size to save it at."""
    w, h = FIGURE_LAYOUTS[figure]["items"][name][2:4]
    return w * MM_PER_INCH / 72, h * MM_PER_INCH / 72


_DEF_TAGS = ("defs", "clipPath", "mask", "pattern", "linearGradient", "radialGradient", "filter")


def _path_points(d):
    # the points of an svg path of absolute commands (as Figma writes them): M L C S Q T in pairs, H x, V y
    pts, x, y = [], 0.0, 0.0
    for cmd, args in re.findall(r"([MLCSQTHVZmlcsqthvz])([^MLCSQTHVZmlcsqthvz]*)", d):
        nums = [float(n) for n in re.findall(r"-?\d*\.?\d+(?:e-?\d+)?", args)]
        if cmd in "HV":
            for n in nums:
                x, y = (n, y) if cmd == "H" else (x, n)
                pts.append((x, y))
        elif cmd not in "Zz":
            for i in range(0, len(nums) - 1, 2):
                x, y = nums[i], nums[i + 1]
                pts.append((x, y))
    return pts


def _element_points(el):
    # the corner points of an element of a Figma export, in the coordinates of its parent
    tag = el.tag.split("}")[1]
    if tag == "path":
        pts = _path_points(el.get("d", ""))
    elif tag in ("rect", "image", "use"):
        x, y = float(el.get("x", 0)), float(el.get("y", 0))
        pts = [(x, y), (x + float(el.get("width", 0)), y + float(el.get("height", 0)))]
    elif tag in ("circle", "ellipse"):
        cx, cy = float(el.get("cx", 0)), float(el.get("cy", 0))
        r = float(el.get("r", el.get("rx", 0)))
        pts = [(cx - r, cy - r), (cx + r, cy + r)]
    else:  # a group: its children's points, then its own transform
        pts = [p for child in el if child.tag.split("}")[1] not in _DEF_TAGS for p in (_element_points(child) or [])]
    t = el.get("transform", "")
    if m := re.match(r"translate\(([-\d.e]+)[ ,]+([-\d.e]+)\)", t):
        return [(px + float(m.group(1)), py + float(m.group(2))) for px, py in pts]
    if m := re.match(r"matrix\(([^)]*)\)", t):  # rotated text of Figma
        a, b, c, d, e, f = (float(v) for v in re.split(r"[ ,]+", m.group(1).strip()))
        return [(a * px + c * py + e, b * px + d * py + f) for px, py in pts]
    return pts


def _keep_box(parent, box):
    # keep only the elements (recursively) that lie in box; groups that straddle it are decided per child
    x0, y0, x1, y1 = box
    for el in list(parent):
        tag = el.tag.split("}")[1]
        if tag in _DEF_TAGS:
            continue
        pts = _element_points(el)
        if not pts:
            parent.remove(el)
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if x0 <= min(xs) and max(xs) <= x1 and y0 <= min(ys) and max(ys) <= y1:
            continue
        if tag == "g" and len(el):
            _keep_box(el, box)
        else:  # outside, across the edge, or a frame fill
            parent.remove(el)


def _drop_box(parent, box):
    # remove the elements (recursively) that lie in box
    x0, y0, x1, y1 = box
    for el in list(parent):
        if el.tag.split("}")[1] in _DEF_TAGS:
            continue
        pts = _element_points(el)
        if not pts:
            continue
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if x0 <= min(xs) and max(xs) <= x1 and y0 <= min(ys) and max(ys) <= y1:
            parent.remove(el)
        elif el.tag.split("}")[1] == "g":
            _drop_box(el, box)


def _prefix_ids(body, prefix):
    # ids are per file: prefix them (and their references), so the svgs of several files do not clash
    body = re.sub(r'\bid="([^"]+)"', rf'id="{prefix}-\1"', body)
    body = re.sub(r"url\(#([^)]+)\)", rf"url(#{prefix}-\1)", body)
    return re.sub(r'href="#([^"]+)"', rf'href="#{prefix}-\1"', body)


def _fit(box, slot):
    # the transform that scales box (x0, y0, x1, y1) into slot (x, y, w, h): aspect kept, left aligned, top aligned
    x0, y0, x1, y1 = box
    x, y, w, h = slot
    s = min(w / (x1 - x0), h / (y1 - y0), 1e9)
    return f"translate({x:.2f} {y:.2f}) scale({s:.4f}) translate({-x0:.2f} {-y0:.2f})", s


def _svg_box_and_body(svg):
    root = _SVG_ROOT.search(svg)
    vb = re.search(r'viewBox="([^"]*)"', root.group(0))
    if vb:
        x, y, w, h = (float(v) for v in vb.group(1).replace(",", " ").split())
    else:
        x, y = 0.0, 0.0
        w, h = (float(re.search(rf'\b{k}="([\d.]+)', root.group(0)).group(1)) for k in ("width", "height"))
    return (x, y, x + w, y + h), svg[root.end(): svg.rindex("</svg>")]


# the purples of the Figma drawings -> those of the figures' panels: PERLOF_COLOR, and at the light end of the PERLoF scale the
# colour of PERLoF = 0 of the scale bars (PERLOF_LIGHT of variant_effects_figure.ipynb); applied to every drawing when it is placed
DRAWING_RECOLOR = {"#7B2A5C": PERLOF_COLOR, "#8B2466": PERLOF_COLOR, "#F2E4EC": "#F6EEF3"}


def _drawing(file, crop, drop=None):
    # a Figma export (FIGMA_DIR/file), cut to `crop` without what lies in `drop` (its pasted images dropped), its colours
    # swapped by DRAWING_RECOLOR: (its box, its body)
    import xml.etree.ElementTree as ET

    svg = (FIGMA_DIR / file).read_text()
    for old, new in DRAWING_RECOLOR.items():
        svg = re.sub(re.escape(old), new, svg, flags=re.IGNORECASE)
    if crop is None:
        return _svg_box_and_body(svg)
    ns = "http://www.w3.org/2000/svg"
    ET.register_namespace("", ns)
    ET.register_namespace("xlink", "http://www.w3.org/1999/xlink")
    root = ET.fromstring(svg)
    _keep_box(root, crop)
    if drop is not None:
        _drop_box(root, drop)
    for el in root.iter():
        for child in list(el):
            if child.tag.split("}")[1] in ("pattern", "image") and child.get("id", "").startswith(("pattern", "image")):
                el.remove(child)
    pts = [p for el in root if el.tag.split("}")[1] not in _DEF_TAGS for p in (_element_points(el) or [])]
    box = (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts))
    body = ET.tostring(root, encoding="unicode")
    return box, body[body.index(">") + 1: body.rindex("</")]


def assemble_layout(figure, figma=False, fig_dir=None):
    """The svg of `figure` (a key of FIGURE_LAYOUTS): its panels (OUTPUT_DIR/<name>.svg, or fig_dir) and Figma drawings in
    their slots, the panel letters (FIG_TEXT["letter"], bold). figma=True: formulas as outlines and fewer layers, for
    Figma (open at 100 %: 1 px = 1 pt). Prints how each item was placed."""
    layout, fig_dir = FIGURE_LAYOUTS[figure], Path(fig_dir or OUTPUT_DIR)
    parts = []
    for k, (name, (x, y, w, h, source)) in enumerate(layout["items"].items()):
        if source == "panel":
            path = fig_dir / f"{name}.svg"
            if not path.exists():
                print(f"{name}: missing ({path}), an empty slot")
                parts.append(f'<g id="{name}"><rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#F4F4F4" stroke="#BBBBBB" '
                             f'stroke-dasharray="3 2"/><text x="{x + w / 2}" y="{y + h / 2}" text-anchor="middle" '
                             f'font-family="{FONT_FAMILY}" font-size="8" fill="#888888">{name}</text></g>')
                continue
            box, body = _svg_box_and_body(path.read_text())
            body = re.sub(r"<metadata>.*?</metadata>", "", body, flags=re.S)
        else:
            box, body = _drawing(*source)
        transform, s = _fit(box, (x, y, w, h))
        print(f"{name}: scale {s:.2f}" + ("" if source != "panel" or abs(s - 1) < 0.02 else " (saved at another size: rerun its notebook)"))
        fill = "" if source == "panel" else 'fill="none" '  # a Figma export's root is unfilled by default
        group = (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"><g id="{name}" '
                 f'{fill}transform="{transform}">{_prefix_ids(body, f"i{k}")}</g></svg>')
        if figma and source == "panel":
            group = _tidy_for_figma(_outline_math(group))
        parts.append(group[group.index(">") + 1: group.rindex("</svg>")])
    size = FIG_TEXT["letter"]
    parts.append('<g id="letters">' + "".join(
        f'<text x="{lx}" y="{ly + 0.8 * size:.1f}" font-family="{FONT_FAMILY}" font-size="{size}" font-weight="bold" fill="black">{letter}</text>'
        for letter, (lx, ly) in layout["letters"].items()) + "</g>")
    w, h = layout["size"]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="{w * MM_PER_INCH / 72:.1f}mm" '
            f'height="{h * MM_PER_INCH / 72:.1f}mm" viewBox="0 0 {w} {h}"><rect width="{w}" height="{h}" fill="white"/>{"".join(parts)}</svg>')


def save_layout(figure, fig_dir=None):
    """Writes OUTPUT_DIR/<figure>.{svg,pdf,png} (png at 300 dpi) and <figure>_figma.svg; returns the png's path."""
    if Path("/opt/homebrew/lib").is_dir():  # cairo of Homebrew on macOS, as assemble_figure
        os.environ.setdefault("DYLD_FALLBACK_LIBRARY_PATH", "/opt/homebrew/lib")
    import cairosvg

    svg = assemble_layout(figure, fig_dir=fig_dir)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f"{figure}.svg").write_text(svg)
    cairosvg.svg2pdf(bytestring=svg.encode(), write_to=str(OUTPUT_DIR / f"{figure}.pdf"))
    cairosvg.svg2png(bytestring=svg.encode(), write_to=str(OUTPUT_DIR / f"{figure}.png"), dpi=300, background_color="white")
    (OUTPUT_DIR / f"{figure}_figma.svg").write_text(assemble_layout(figure, figma=True, fig_dir=fig_dir))
    w, h = FIGURE_LAYOUTS[figure]["size"]
    print(f"{figure}: {w * MM_PER_INCH / 72:.0f} x {h * MM_PER_INCH / 72:.0f} mm -> {OUTPUT_DIR / figure}.{{svg,pdf,png}}")
    return OUTPUT_DIR / f"{figure}.png"
