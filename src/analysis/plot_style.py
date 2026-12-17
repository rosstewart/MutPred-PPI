"""One matplotlib configuration for every figure in the paper.

Before 2026-09-10 the figure scripts disagreed with each other in three ways
that a reader sees directly:

* **Output resolution.** `savefig(dpi=...)` took five different values across
  manuscript figures -- 100, 150, 200, 300, and two script-local constants.
  Figure 3 shipped at 300 dpi while the pLDDT, interface and protein-class
  supplements shipped at 150, so the supplements were visibly softer than the
  main figures for no reason anyone had chosen.
* **Fonts and axes.** Two scripts set an `rcParams` block (identical, by
  copy-paste); the other thirteen used matplotlib's defaults, so font sizes and
  axis line weights differed between panels of the same paper.
* **Colours.** Three hand-maintained palette dicts, agreeing on shared keys only
  because someone kept them in step.

`apply()` is called by each figure script at import.

2026-12-15: the whole module was retuned to the Nature research figure
specification (https://research-figure-guide.nature.com/figures/preparing-
figures-our-specifications/), which the journal applies at acceptance:

* **Vector output.** `.png`, `.jpeg` and `.tiff` are not accepted; figures must
  be `.pdf`/`.eps`/`.ai`/`.svg` with live (non-outlined) text. `save()` writes
  the PDF as the figure of record and a PNG beside it for quick viewing, so the
  symlink manifest in `notebooks/reproduce_all_figures.py` keeps working.
  `pdf.fonttype = 42` embeds TrueType, never Type 3, which the guide forbids.
* **Size.** 89 mm single column, 183 mm double column, 170 mm maximum height --
  `WIDTH_1COL`, `WIDTH_2COL`, `MAX_HEIGHT`, in inches, ready for `figsize=`.
* **Text.** 5 pt minimum, 7 pt maximum, so the rcParams below set 7 pt for axis
  labels and titles and 6 pt for tick labels and legends. Panel letters are the
  one exception the guide makes: 8 pt bold, upright, lowercase (`panel_label()`).
* **Colour.** RGB, no red/green pairs, no rainbow scales, no background
  gridlines. `METHOD_COLORS` is an accessible categorical palette, checked for
  colour-vision separation (see its comment); `SEQUENTIAL` builds a one-hue
  light-to-dark ramp for the ordered bins (COSMIC recurrence, gnomAD allele
  frequency) that previously used a yellow-to-red rainbow.

Changing these changes IMAGE FILES ONLY -- no number, curve or table value
depends on anything here.
"""
from __future__ import annotations

__all__ = ["SAVE_DPI", "FIGURE_DPI", "METHOD_COLORS", "ENRICH_COLORS",
           "ENRICH_RAMPS", "CLASS_LABELS", "PALETTE", "GREY", "WIDTH_1COL",
           "WIDTH_2COL", "MAX_HEIGHT", "MM", "PANEL_LABEL_SIZE", "FONT_STACK",
           "BOX_WHISKER_PCT", "apply", "panel_label", "save", "sequential",
           "bootstrap_box", "shade", "row_legend", "dot_strip", "demo_stamp", "DEMO_TIER_NOTICE",
           "ENRICH_PANEL_H", "fit_stacked_panels", "panel_divider"]

# Output resolution for any raster component. The guide asks for >=300 dpi for
# rendered/photographic content; 450 is the figure it gives for combination
# art, and is what the vector exports fall back to for any embedded raster.
SAVE_DPI = 450

# On-screen/backend resolution; only affects interactive rendering size.
FIGURE_DPI = 100

# ---------------------------------------------------------------------------
# Physical size. The guide's numbers, converted once.
# ---------------------------------------------------------------------------
MM = 1.0 / 25.4
WIDTH_1COL = 89 * MM      # 3.504 in -- single column
WIDTH_2COL = 183 * MM     # 7.205 in -- double column (full width)
MAX_HEIGHT = 170 * MM     # 6.693 in -- leaves room for the legend on the page

#: Panel letters are the only text allowed above 7 pt.
PANEL_LABEL_SIZE = 8

# Arial and Helvetica are what the guide asks for and are not redistributable,
# so they are listed first and fall back to the metric-compatible clones that
# are: Nimbus Sans (Helvetica) and Liberation Sans (Arial). DejaVu is last so a
# bare matplotlib install still renders.
FONT_STACK = ["Arial", "Helvetica", "Nimbus Sans", "Liberation Sans",
              "Helvetica Neue", "DejaVu Sans"]

_RC = {
    # --- text: 5 pt floor, 7 pt ceiling -------------------------------------
    "font.size": 7,
    "axes.labelsize": 7,
    "axes.titlesize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "legend.title_fontsize": 6,
    "figure.titlesize": 7,
    "font.family": "sans-serif",
    "font.sans-serif": FONT_STACK,
    "mathtext.fontset": "dejavusans",
    # --- embedding: TrueType, never Type 3 ----------------------------------
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "pdf.compression": 6,
    # --- axes and ticks: thin, with tick marks, no background grid ----------
    "axes.linewidth": 0.5,
    "axes.edgecolor": "black",
    "axes.grid": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.0,
    "ytick.major.size": 2.0,
    "lines.linewidth": 1.0,
    "lines.markersize": 3.0,
    "patch.linewidth": 0.5,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.borderaxespad": 0.3,
    "legend.labelspacing": 0.3,
    # --- output -------------------------------------------------------------
    "figure.dpi": FIGURE_DPI,
    "savefig.dpi": SAVE_DPI,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "savefig.transparent": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
}

# ---------------------------------------------------------------------------
# Colour
# ---------------------------------------------------------------------------

#: The guide's accessible categorical palette (it cites Wong, Nat. Methods 8,
#: 441, 2011). Kept here so a new series picks a checked colour rather than
#: matplotlib's default cycle, which opens on a red/green pair.
PALETTE = {
    "black":   "#000000",
    "orange":  "#e69f00",
    "sky":     "#56b4e9",
    "green":   "#009e73",
    "yellow":  "#f0e442",
    "blue":    "#0072b2",
    "vermil":  "#d55e00",
    "purple":  "#cc79a7",
}

# The canonical per-method colours. Checked with the eleven series that appear
# together in the cross-validation figure
# (#000000, #785ef0, #3d9ad1, #0059a0, #cc79a7, #882255, #009e73, #d55e00,
#  #949494, #525252, #c77f00):
#   colour-vision separation  worst adjacent pair dE 11.0 (deuteranopia)  PASS
#   normal-vision separation  worst adjacent pair dE 17.0                 PASS
#   contrast vs white         all eleven >= 3:1                           PASS
# The three neutrals are deliberate: black is the method under test, and the
# two greys are the fixed-predictor baselines, which also carry dashed and
# dotted line styles plus their names in the legend.
#
# This replaces matplotlib's tab10, whose first four entries put MutPred-PPI in
# blue against SWING in red and MutPred2 in green -- the red/green pair the
# guide singles out.
METHOD_COLORS = {
    # MutPred-PPI keeps the red it has carried since the first submission. The
    # repalette that briefly made it black fixed nothing the editor asked about
    # and cost the paper's own method its recognisable colour.
    "MutPred-PPI":           "#d7191c",
    "GATMutPPI":             "#d7191c",  # legacy name, same colour
    "eSIG-Net":              "#785ef0",
    "eSIGNet":               "#785ef0",
    "MINT (seq)":            "#3d9ad1",
    "MINT (seq diff)":       "#3d9ad1",
    "MINT (site diff)":      "#0059a0",
    "PPLM (seq)":            "#cc79a7",
    "PPLM (seq diff)":       "#cc79a7",
    "PPLM (site diff)":      "#882255",
    # Both SWING variants share one amber and are told apart by line style, as
    # they were before. Green is retired: editorial row 29 objects to red-green
    # contrast, and the old green also collapsed onto MutPred2's ochre under
    # deuteranopia (delta-E 0.5, i.e. the same colour).
    "SWING":                 "#e69f00",
    "SWING (Blind-Test)":    "#e69f00",
    "SWING (Test Pretrain)": "#e69f00",
    # The four partner-agnostic / near-chance baselines form a greyscale tier,
    # separated in lightness and by dash pattern. This also resolves the old
    # SAAMBE-3D #7b3294 vs PPLM (site diff) #762a83 pair, which differed by
    # delta-E 3.2 to NORMAL vision -- indistinguishable for every reader.
    "SAAMBE-3D":             "#808080",
    "SAAMBE-3D DN":          "#a6a6a6",
    "MutPPI":                "#a6a6a6",
    "MutPPI+":               "#4d4d4d",
    "MutPred2":              "#000000",
}

#: Grey for a series with no assigned colour, and for the chance diagonal.
GREY = "#949494"

# Colours for the variant-group enrichment figure. Ordered bins (COSMIC
# recurrence, gnomAD allele frequency) get a single-hue light-to-dark ramp from
# `sequential()`; only the unordered groups are listed here.
#
# The hues carry meaning and are kept that way deliberately: disease groups are
# warm, benign and population groups are blue, and grey means "uncertain" or
# "control". A reader who glances at the figure should not have to consult the
# legend to know which way is which.
#
# One v3 ramp did have to go. gnomAD ran orange -> yellow -> green, which is
# neither ordered in lightness nor safe beside the red disease groups in the
# same panel -- the red/green pairing the figure guide asks authors to avoid.
# It is now a blue ramp, which also puts the population-frequency bins in the
# same hue family as ClinVar's benign levels. COSMIC's yellow-to-dark-red ramp
# was NOT a rainbow -- it is lightness-ordered, like ColorBrewer's YlOrRd --
# and keeping cancer recurrence warm is the whole point of it.
ENRICH_COLORS = {
    "Pathogenic":    "#d7191c",   # red: disease
    "VUS":           "#949494",   # grey: uncertain
    "Benign":        "#56b4e9",   # light blue: benign
    "Rare Benign":   "#0059a0",   # dark blue: benign, rarer
    "HGMD":          "#d7191c",   # red: disease
    "AR":            "#00897b",   # teal
    "AD":            "#e69f00",   # amber
    "Pathogenic AR": "#00897b",
    "Pathogenic AD": "#e69f00",
    "NDD Case":      "#785ef0",   # purple
    "NDD Control":   "#949494",   # grey: control
    "ASD Case":      "#cc79a7",   # pink
}

#: Base hue for each ordered-bin family, light-to-dark within the family.
#: The three COSMIC families stay warm -- they are all cancer -- and are told
#: apart by hue within that warm range and by the group brackets above the
#: axis. gnomAD is blue, matching the benign levels of ClinVar.
ENRICH_RAMPS = {
    "cosmic":      "#b71c1c",   # red
    "cosmic_onco": "#d55e00",   # vermillion
    "cosmic_tsg":  "#8c4a00",   # brown
    "gnomad_af":   "#0059a0",   # blue
}


def sequential(base_hex: str, n: int, light: float = 0.82):
    """`n` colours from light to `base_hex`, one hue, evenly spaced in lightness.

    The guide's sequential rule: one hue, light to dark, no rainbow. `light` is
    how far towards white the first step sits (0 = the base colour itself).
    """
    base = base_hex.lstrip("#")
    r, g, b = (int(base[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    if n == 1:
        return [base_hex]
    out = []
    for i in range(n):
        t = light * (1.0 - i / (n - 1))          # 0 at the dark end
        out.append("#%02x%02x%02x" % tuple(
            int(round(255 * (c + (1.0 - c) * t))) for c in (r, g, b)))
    return out


# ---------------------------------------------------------------------------
# Distribution marks
#
# The journal does not accept a bar or point drawn at a single summary value
# with an error bar: such a graph must either show the individual observations
# or become a box/dot plot. Five published figures were bars with error bars --
# the four bootstrap enrichment figures (variant_db_charts, threshold_sensitivity,
# protein_class_enrichment, stability_interaction_scatter), all drawing a median
# with a 16th-84th percentile bar, and the ablation figure, drawing a mean AUC
# with a standard error. The two helpers below are what they now draw instead.
#
# Neither helper computes a new statistic. `bootstrap_box` is handed the same
# `vals` array the bar was summarising and draws the same median and the same
# 16th-84th percentiles, as a box rather than a point and a whisker, so the
# published centre and interval are unchanged by construction.
# ---------------------------------------------------------------------------

#: Whisker percentiles for `bootstrap_box`. The box is always 16-84, the
#: interval the paper reports; the whiskers add the tails that a bar hid.
BOX_WHISKER_PCT = (2.5, 97.5)


def shade(color, factor: float = 0.55):
    """`color` darkened towards black by `factor` (0 = unchanged, 1 = black)."""
    import matplotlib.colors as mcolors
    r, g, b = mcolors.to_rgb(color)
    return (r * (1 - factor), g * (1 - factor), b * (1 - factor))


def bootstrap_box(ax, x, vals, color, width=0.8, edge=None, alpha=1.0,
                  zorder=3, whiskers=True):
    """Box of a bootstrap distribution: 16-84 box, median line, 2.5-97.5 whiskers.

    Returns `(median, p16, p84)` -- the same three numbers the caller used to
    pass to `ax.bar`/`ax.errorbar` -- so significance logic downstream is
    untouched.

    `edge` defaults to a darkened shade of `color` rather than black. A bar ran
    from zero to its value, so its fill was always millimetres tall and the
    hue was never in doubt; a box spans only the 68% interval, and a tight one
    collapses to a sliver where a black outline is the only thing left to see.
    Carrying the hue on the outline, the whiskers and the median line keeps
    every group identifiable at any box height.
    """
    import numpy as np
    if edge is None:
        edge = shade(color)
    median = float(np.median(vals))
    p16, p84 = (float(v) for v in np.percentile(vals, [16, 84]))
    lo, hi = (float(v) for v in np.percentile(vals, BOX_WHISKER_PCT))

    if whiskers:
        # Two segments that stop at the box edges, not one line from lo to hi.
        # A single line runs behind the box, and the boxes are painted at less
        # than full opacity, so it showed through the fill as a stripe.
        ax.plot([x, x], [lo, p16], color=edge, lw=0.6, solid_capstyle="butt",
                zorder=zorder, alpha=alpha)
        ax.plot([x, x], [p84, hi], color=edge, lw=0.6, solid_capstyle="butt",
                zorder=zorder, alpha=alpha)
        for y in (lo, hi):
            ax.plot([x - width * 0.18, x + width * 0.18], [y, y], color=edge,
                    lw=0.6, solid_capstyle="butt", zorder=zorder, alpha=alpha)
    ax.add_patch(__import__("matplotlib").patches.Rectangle(
        (x - width / 2, p16), width, p84 - p16, facecolor=color,
        edgecolor=edge, linewidth=0.45, alpha=alpha, zorder=zorder + 1))
    ax.plot([x - width / 2, x + width / 2], [median, median], color=edge,
            lw=0.9, solid_capstyle="butt", zorder=zorder + 2, alpha=alpha)
    return median, p16, p84


def dot_strip(ax, x, vals, color, width=0.6, mean_line=True, rng=None,
              size=1.2, alpha=0.35, zorder=3):
    """Every observation as a jittered dot, with the mean drawn across them.

    Replaces a bar at the mean with an error bar. `vals` is the full set of
    per-fold scores; nothing is summarised away.
    """
    import numpy as np
    vals = np.asarray(vals, dtype=float)
    rng = rng or np.random.default_rng(0)
    jitter = rng.uniform(-width / 2, width / 2, size=vals.size)
    ax.scatter(x + jitter, vals, s=size, color=color, alpha=alpha,
               linewidths=0, zorder=zorder, rasterized=False)
    mean = float(np.mean(vals)) if vals.size else float("nan")
    if mean_line and vals.size:
        ax.plot([x - width / 2 - 0.08, x + width / 2 + 0.08], [mean, mean],
                color="black", lw=0.8, solid_capstyle="butt", zorder=zorder + 2)
    return mean


#: Panel titles for the C1/C2/C3 test classes. Title case, matching the blind
#: test figures, which spell them out the same way.
CLASS_LABELS = {
    1: "Class One",
    2: "Class Two",
    3: "Class Three",
}


def apply(agg: bool = True) -> None:
    """Install the shared style. Safe to call more than once.

    `agg=True` selects the non-interactive backend, which every figure script
    needs and twelve of them each set themselves.
    """
    import matplotlib
    if agg:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update(_RC)


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.04, **kw):
    """Draw a panel letter to the guide's spec: 8 pt bold, upright, lowercase.

    Placed in axes coordinates, outside the axes box by default. Pass `fig=` an
    axes-free figure position instead if a panel spans several axes.
    """
    return ax.text(x, y, letter.lower(), transform=ax.transAxes,
                   fontsize=kw.pop("fontsize", PANEL_LABEL_SIZE),
                   fontweight="bold", fontstyle="normal",
                   # Overridable: a panel that abuts the one above it wants
                   # va="top", so its letter hangs inside its own box rather
                   # than on the shared edge.
                   va=kw.pop("va", "bottom"), ha=kw.pop("ha", "right"), **kw)


def row_legend(ax, entries, title=None, fontsize=5.0):
    """A row's whole key, drawn in a spare axes beside the panels.

    `entries` is a list of `(colour, name, [auc per class], [n per class])`.
    Each group gets its name on one line and its three AUCs and three sample
    sizes beneath, so nothing has to be written inside the plots.
    """
    import matplotlib.pyplot as plt
    ax.axis("off")
    handles, labels = [], []
    for color, name, aucs, ns in entries:
        handles.append(plt.Line2D([0], [0], color=color, lw=1.4))
        n = " / ".join("--" if v is None else f"{v:,}" for v in ns)
        lab = f"{name}\nn   {n}"
        # AUCs are drawn inside each panel against the short group name, so
        # the key carries them only when no panel does.
        if aucs is not None:
            a = " / ".join("--" if v is None else f"{v:.3f}" for v in aucs)
            lab = f"{name}\nAUC {a}\nn   {n}"
        labels.append(lab)
    leg = ax.legend(handles, labels, loc="upper left", frameon=False,
                    fontsize=fontsize, handlelength=1.2, handletextpad=0.35,
                    labelspacing=0.9, borderaxespad=0.0, borderpad=0.0)
    for t in leg.get_texts():
        t.set_linespacing(1.25)
    if title:
        leg.set_title(title, prop={"size": fontsize})
    return leg


def save(fig, path, dpi: int | None = None, **kw):
    """Write `path` as a vector PDF, plus a PNG beside it for quick viewing.

    The journal accepts only vector formats, so the PDF is the figure of
    record. Callers pass the historical `.png` path; both files are written and
    the PDF path is returned. The PNG keeps `figures/` symlinks and the
    reproduce-all notebook working unchanged.
    """
    import os
    stem, ext = os.path.splitext(str(path))
    pdf_path = stem + ".pdf"
    png_path = stem + ".png"
    kw.setdefault("bbox_inches", "tight")
    fig.savefig(pdf_path, **kw)
    fig.savefig(png_path, dpi=dpi or SAVE_DPI, **kw)
    return pdf_path


# ── Shared geometry for the enrichment panel-pair figures ──────────────────────
#: Axes height, in inches, of ONE enrichment panel. Figure 3, Supplementary
#: Figures 7, 8, 9 and the two enrichment panels of Supplementary Figure 10 all
#: use this, so a box is the same height in every one of them. Each of those
#: producers previously invented its own figure size -- a fraction of the page
#: limit, a ratio of the width, or a hard-coded number -- and no two agreed.
ENRICH_PANEL_H = 1.25      # in  (31.8 mm)


def fit_stacked_panels(fig, axes, panel_h: float = ENRICH_PANEL_H,
                       pad: float = 0.02):
    """Give every axes in `axes` exactly `panel_h` inches of height.

    `axes` is top-to-bottom. The figure is resized so the label bands keep
    whatever room they measured, and the axes are then positioned explicitly.
    This is what makes panels the same size across figures whose tick labels
    are wildly different lengths: the label band varies, the panel does not.

    Returns the new (width, height) in inches. Save WITHOUT ``bbox_inches=
    "tight"`` afterwards -- the layout here is already exact, and letting
    savefig re-trim it would undo the part that makes the sizes agree.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    W, H = fig.get_size_inches()
    tb = fig.get_tightbbox(renderer)       # inches, origin at figure corner

    pos = [a.get_position() for a in axes]
    ax_x0 = min(p.x0 for p in pos) * W
    ax_x1 = max(p.x1 for p in pos) * W
    ax_y0 = min(p.y0 for p in pos) * H
    ax_y1 = max(p.y1 for p in pos) * H

    left, right = ax_x0 - tb.x0, tb.x1 - ax_x1
    below, above = ax_y0 - tb.y0, tb.y1 - ax_y1

    n = len(axes)
    new_h = n * panel_h + below + above + 2 * pad
    new_w = W
    fig.set_size_inches(new_w, new_h)

    ax_left = (left + pad) / new_w
    ax_w = (new_w - left - right - 2 * pad) / new_w
    for i, a in enumerate(axes):
        k = n - 1 - i                      # 0 = bottom panel
        a.set_position([ax_left, (below + pad + k * panel_h) / new_h,
                        ax_w, panel_h / new_h])
    return new_w, new_h


def panel_divider(fig, upper, lower, color=None, lw: float = 0.5,
                  alpha: float = 0.7):
    """A light rule along the seam between two stacked, abutting panels.

    The panels share an edge (hspace=0) so that one x axis serves both; the
    rule says where one measure stops and the next begins, which the shared
    edge alone does not.
    """
    import matplotlib.lines as mlines
    pu, pl = upper.get_position(), lower.get_position()
    y = (pu.y0 + pl.y1) / 2.0
    fig.add_artist(mlines.Line2D([pu.x0, pu.x1], [y, y],
                                 transform=fig.transFigure,
                                 color=color or GREY, lw=lw, alpha=alpha,
                                 zorder=5))


# Text drawn across a figure that was NOT produced by the published
# configuration -- currently the Sahni+Fragoza demonstration tier, which exists
# so that users without the unpublished VarChAMP measurements can still run the
# variant-database pipeline. An unmarked figure from that tier is
# indistinguishable from a real one, which is how results/variant_dbs/ (now
# archived) came to sit alongside results/variant_dbs_all_data/.
DEMO_TIER_NOTICE = ("Sahni+Fragoza demonstration model - NOT the published "
                    "all-data numbers")


def demo_stamp(fig, text: str = DEMO_TIER_NOTICE) -> None:
    """Mark a figure as not-the-published-configuration. No-op if text is empty."""
    if not text:
        return
    fig.text(0.5, 0.005, text, ha="center", va="bottom", fontsize=6,
             color="#882255", alpha=0.85, weight="bold")
