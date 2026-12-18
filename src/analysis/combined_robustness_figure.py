#!/usr/bin/env python
"""Combined robustness figure, one figure with 5 rows (A-E).

ROW ORDER runs from the residue outward, then adds calibration last:

  (A) interface / non-interface surface / non-interface buried   residue context
  (B) local AlphaFold 3 confidence around the mutation           neighbourhood
  (C) single- vs. multi-domain interactor                        protein
  (D) interface/RSA calibration scatter                          2 panels, not 3

Rows A-C are ROC discrimination: can the model separate disrupted from
retained within a stratum. Row D is calibration: does the stratum's average
prediction match its average truth -- a different question, and one row C's
groups already define, so it is placed last rather than interleaved.

Row D has 2 panels, not 3: it is not faceted by test class (C1/C2/C3), since
pooling across classes is what gives each structural/RSA group enough rows for
a stable mean. The grid's 3rd column is hidden for that row.

`disorder_stratification.py` is deliberately NOT a row here. Once the confidence
row switched from the complex mean to the two-hop neighbourhood, its
low-confidence bin became 80% disordered sites, so a disorder row would have
restated row B on 82% of variants. That script still runs standalone and its
table is still exported, because the disorder numbers are cited in the text.

Reuses compute_curves()/plot_on_axes() from each of the four underlying
scripts — no duplicated computation or plotting logic. Each standalone script
still produces its own PNG/TSV independently; this just also assembles them
into one combined figure.

Output:
  results/robustness/combined_robustness_by_class.png

Usage:
  conda run -n ppi python src/analysis/combined_robustness_figure.py
"""
import os

import argparse

import matplotlib
from analysis import plot_style
from analysis.plot_style import MAX_HEIGHT, SAVE_DPI, WIDTH_2COL, panel_label
plot_style.apply()   # shared rcParams + Agg backend
import matplotlib.pyplot as plt

from analysis import calibration_stratification as cal
from analysis import interface_analysis as ia
from analysis import plddt_stratification as ps
from analysis import protein_class_stratification as pc

OUT_DIR = ia.OUT_DIR


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=OUT_DIR,
                    help="directory for the figure (default: %(default)s)")
    args = ap.parse_args(argv)
    outdir = args.outdir
    os.makedirs(outdir, exist_ok=True)

    print("Computing interface curves...", flush=True)
    ia_curves, ia_vt_group = ia.compute_curves()

    print("Computing pLDDT curves...", flush=True)
    ps_curves, ps_vt_bin = ps.compute_curves()

    print("Computing protein-class curves...", flush=True)
    pc_curves, pc_vt_grp = pc.compute_curves()

    print("Computing calibration points...", flush=True)
    cal_cat_pts, cal_rsa_pts = cal.compute_points()

    # Drawn at the size it prints at: the full 183 mm column, inside the
    # 170 mm page maximum. It was 13 x 17.3 in (330 x 439 mm), so the
    # typesetter shrank it by 2.6x and every label with it.
    # ── Explicit geometry, in inches ─────────────────────────────────────
    # Not tight_layout. It hands each row whatever slack is left after that
    # row's own furniture, and these rows do not carry the same furniture --
    # row a has column headings, row c an axis label, row d both -- so it
    # produced four different gaps and four different panel sizes. Every
    # panel here is placed by hand: one square size for all eleven, one gap.
    #
    # No key column: every key is inside its own panel. Four rows of square
    # panels on a 170 mm page fixes the panel side at about 31 mm, whatever
    # the width, so the keys are stacked two lines per entry -- name, then
    # AUC +- s.e.m. -- which is as wide as the longer of the two rather than
    # the sum. Sample sizes are in the caption.
    PANEL   = 1.22    # side of every square panel
    GAP_X   = 0.085   # between panels across a row
    LEFT    = 0.47    # y tick labels + y axis label
    RIGHT   = 0.03
    TITLE   = 0.16    # column heading, rows a and d only
    TICKS   = 0.18    # x tick labels
    XLABEL  = 0.19    # x axis label, rows c and d only
    # Per boundary, not one constant. Row c ends with an x-axis label and
    # row d starts with a column heading, so 0.35 in of type already sits
    # between them; adding the same gap as between the bare rows above left
    # row d visibly adrift from the rest.
    GAP_Y   = (0.11, 0.11, 0.02)
    TOP, BOT = 0.02, 0.03

    has_title  = (True, False, False, True)
    has_xlabel = (False, False, True, True)
    row_h = [TITLE * t + PANEL + TICKS + XLABEL * x
             for t, x in zip(has_title, has_xlabel)]

    W = LEFT + 3 * PANEL + 2 * GAP_X + RIGHT
    H = TOP + sum(row_h) + sum(GAP_Y) + BOT
    fig = plt.figure(figsize=(W, H))

    axes = []
    y = H - TOP
    for r in range(4):
        if has_title[r]:
            y -= TITLE
        bot = y - PANEL
        # Row d has two panels, not three. They go in the outer columns, not
        # the first two: unlike the ROC rows, both carry their own y-axis
        # label and tick ladder and their own 33 mm x-axis label, which
        # overlap the neighbour when the panels are only GAP_X apart.
        cols = (0, 2) if r == 3 else (0, 1, 2)
        axes.append([fig.add_axes([(LEFT + c * (PANEL + GAP_X)) / W, bot / H,
                                   PANEL / W, PANEL / H]) for c in cols])
        y = bot - TICKS - (XLABEL if has_xlabel[r] else 0)
        if r < 3:
            y -= GAP_Y[r]

    rows = [
        (ia.plot_on_axes, ia_curves, ia_vt_group),
        (ps.plot_on_axes, ps_curves, ps_vt_bin),
        (pc.plot_on_axes, pc_curves, pc_vt_grp),
    ]
    for row_idx, (plot_fn, curves, group_data) in enumerate(rows):
        plot_fn(axes[row_idx], curves, group_data, compact=True)
        # add_axes gives no sharey, so the repeated 0.0-1.0 ladders that
        # sharey="row" used to suppress are removed here instead.
        for ax in axes[row_idx][1:]:
            ax.set_yticklabels([])

    cal.plot_on_axes(axes[3], cal_cat_pts, cal_rsa_pts, compact=True)
    for ax in axes[3]:
        ax.set_ylabel(ax.get_ylabel(), fontsize=7)
        ax.set_title(ax.get_title(), fontsize=6)

    # Rows a-c share the same axes and the same column headings, so only the
    # first row is titled and only the last of the three carries the x-axis
    # label. Repeating them cost height that came straight out of the panels.
    for r in (0, 1, 2):
        for ax in axes[r]:
            ax.set_title("")
    for r in (0, 1):
        for ax in axes[r]:
            ax.set_xlabel("")

    # Pin every y-axis label to one x, so the panel letters have a known
    # column to sit left of. Left to matplotlib the offset follows the
    # tick-label width, and row d's longer label reached the top of its
    # panel, where the letter is.
    for row in axes:
        row[0].yaxis.set_label_coords(-0.20, 0.5)

    letter_x = 0.03 / W
    for letter, row in zip("abcd", axes):
        fig.text(letter_x, row[0].get_position().y1, letter,
                 fontsize=plot_style.PANEL_LABEL_SIZE, fontweight="bold",
                 va="bottom", ha="left")
    out_png = os.path.join(outdir, "combined_robustness_by_class.png")
    # No tight bounding box: the layout above is exact, and re-trimming it
    # would reintroduce the uneven margins it exists to remove.
    print(f"Saved: {plot_style.save(fig, out_png, bbox_inches=None)}")


if __name__ == "__main__":
    raise SystemExit(main() or 0)
