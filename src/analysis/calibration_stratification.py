#!/usr/bin/env python
"""Predicted vs. observed disruption rate, by structural group and by RSA.

Two panels answering a different question from the ROC-based panels above:
not "can the model separate disrupted from retained within a stratum" but
"does the stratum's average prediction match its average truth." A group can
have poor AUC (little separation) while still being well-calibrated on
average, or vice versa -- the two panels above answer discrimination; this one
answers calibration.

PREDICTED DISRUPTION is the thresholded call (posterior >= 0.5), not the raw
mean score. This is the only definition consistent with how "disrupted" is
used everywhere else in this study -- edgotypes.classify() thresholds at 0.5,
and every edgotype count in the paper is built from that same call. Averaging
the raw continuous score instead answers a related but different question
(probability calibration) and does not match the group's reported fractions
elsewhere; it is not used here for that reason.

Row identity, prediction source, and the per-row mean-across-folds score are
exactly as in interface_analysis.py / plddt_stratification.py: the published
GCV cache (30 seeds x 10 folds), row_index-aligned to the canonical table.

Output:
  results/robustness/calibration_by_group.png
  results/robustness/calibration_by_group_summary.tsv

Usage:
  conda run -n ppi python src/analysis/calibration_stratification.py
"""
import os
import pickle

import numpy as np
import pandas as pd
import matplotlib
from analysis import plot_style
from analysis.plot_style import SAVE_DPI
plot_style.apply()   # shared rcParams + Agg backend
import matplotlib.pyplot as plt

# --- repo-relative path resolution (see src/paths.py) ---
from paths import ANNOTATIONS_DIR, GCV_RESULTS_DIR, REPO_ROOT, ROBUSTNESS_DIR, cv_reference_dir  # noqa: E402
from utils.legacy_guard import DATASET_SUFFIX  # noqa: E402
from utils.gcv_common import load_gcv_detailed_results  # noqa: E402
from analysis.stratification_common import (  # noqa: E402
    CLASSES, N_SEEDS, ROWS_FILE, _has_index, load_canonical_rows,
    row_perturbation_labels)
from analysis.interface_analysis import (  # noqa: E402
    CURVE_COLORS, DISPLAY_NAMES, RSA_SURFACE, SHORT_NAMES,
    build_row_iface_flags, build_row_interface_plddt,
    build_row_residue_properties)

#: The structural-groups panel names the same four groups as the interface
#: ROC row above it, which already spells them out. Inside the combined
#: figure this key uses the short forms rather than repeating 33-character
#: labels in a 31 mm panel.
_SHORT_OF = {DISPLAY_NAMES[k]: v for k, v in SHORT_NAMES.items()}


def _RSA_SHORT(label: str) -> str:
    """"Moderate exposure (RSA 0.50-0.75)" -> "RSA 0.50-0.75"."""
    if "(RSA " in label:
        return label[label.index("(RSA ") + 1:].rstrip(")")
    return label

CV_DIR = str(cv_reference_dir())
GCV_RESULTS = (f"{GCV_RESULTS_DIR}/"
               f"MutPredPPI_sahni_fragoza{DATASET_SUFFIX}_megascale_all"
               f"_detailed_results.pkl")
CANONICAL_DATASET = f"sahni_fragoza{DATASET_SUFFIX}"
OUT_DIR = str(ROBUSTNESS_DIR)
SCORE_CACHE = str(ANNOTATIONS_DIR / "row_mean_scores.pkl")
THRESHOLD = 0.5

#: Four round, equal-width RSA quarters, not data-driven quantiles: the first
#: edge (0.25) is the same buried/surface boundary already used in panel A
#: (RSA_SURFACE), so this panel is a finer-grained view of the same cutoff
#: rather than an independent, arbitrary-looking binning.
RSA_BIN_EDGES = [(0.00, 0.25, "Buried"), (0.25, 0.50, "Low exposure"),
                 (0.50, 0.75, "Moderate exposure"), (0.75, 1.01, "High exposure")]
RSA_COLORS = ["#08306b", "#2171b5", "#6baed6", "#c6dbef"]  # dark (buried) -> light (exposed)


def build_row_mean_scores(rows: pd.DataFrame, force: bool = False) -> np.ndarray:
    """Per-row mean predicted score, averaged over every (seed, fold) test
    occurrence in the published GCV cache. Cached: this is a full pass over
    30 seeds and is shared by every consumer of "the model's prediction" for
    a canonical row.
    """
    if os.path.exists(SCORE_CACHE) and not force:
        with open(SCORE_CACHE, "rb") as f:
            return pickle.load(f)

    ssum = np.zeros(len(rows)); scnt = np.zeros(len(rows))
    gcv = load_gcv_detailed_results(GCV_RESULTS, CANONICAL_DATASET)
    for seed in range(N_SEEDS):
        if not _has_index(gcv["iterations"], seed):
            continue
        fs = f"{CV_DIR}/sahni_fragoza_train_fold_splits_{seed}.pkl"
        pt = f"{CV_DIR}/swing_train_pair_test_classes_{seed}.npy"
        if not (os.path.exists(fs) and os.path.exists(pt)):
            continue
        with open(fs, "rb") as fh:
            folds = pickle.load(fh)
        ptc = np.load(pt)
        iteration = gcv["iterations"][seed]
        cursor = 0
        for fold, _train_idx, test_idx in sorted(folds, key=lambda t: t[0]):
            if not _has_index(iteration["folds"], fold):
                cursor += len(test_idx); continue
            fold_data = iteration["folds"][fold]
            n_test = len(test_idx)
            preds_by_class = {c: list(fold_data[f"class_{c}"]["preds"]) for c in CLASSES}
            classes_ordered = ptc[cursor:cursor + n_test]; cursor += n_test
            cursor_by_class = {c: 0 for c in CLASSES}
            preds = []
            for cls in classes_ordered:
                preds.append(preds_by_class[cls][cursor_by_class[cls]])
                cursor_by_class[cls] += 1
            fold_rows = np.asarray(test_idx)
            ssum[fold_rows] += np.array(preds)
            scnt[fold_rows] += 1

    score = np.where(scnt > 0, ssum / np.maximum(scnt, 1), np.nan)
    with open(SCORE_CACHE, "wb") as f:
        pickle.dump(score, f, protocol=4)
    return score


def build_row_groups(rows: pd.DataFrame):
    """(structural group, RSA quartile label, RSA value) per row, aligned to
    `rows`. Structural group reuses interface_analysis's own flags/RSA so this
    panel cannot drift from panel A's definitions."""
    flags = build_row_iface_flags(rows)
    rsa, _ = build_row_residue_properties(rows)
    grp = np.array([None if f is None else ("interface" if f else
          (None if not np.isfinite(r) else ("surface" if r >= RSA_SURFACE else "buried")))
          for f, r in zip(flags, rsa)], dtype=object)
    site_plddt, partner_plddt = build_row_interface_plddt(rows)
    hc = np.array([(g == "interface") and sp >= 70 and pp >= 70
                  for g, sp, pp in zip(grp, site_plddt, partner_plddt)])
    return grp, hc, rsa


def compute_points():
    """Everything plot_on_axes needs: the structural-group points and the
    RSA-quartile points, each (observed, predicted, n)."""
    rows = load_canonical_rows(ROWS_FILE)
    y = row_perturbation_labels()
    score = build_row_mean_scores(rows)
    grp, hc, rsa = build_row_groups(rows)

    df = pd.DataFrame({"y": y, "s": score, "grp": grp, "hc": hc, "rsa": rsa})
    df = df[np.isfinite(df.s)]
    df["call"] = (df.s >= THRESHOLD).astype(float)

    def point(mask, label, color):
        d = df[mask]
        return dict(label=label, color=color, n=len(d),
                    obs=float(d.y.mean()), pred=float(d.call.mean()))

    cat_pts = [point(df.grp == g, DISPLAY_NAMES[g], CURVE_COLORS[g])
              for g in ("surface", "buried", "interface") if (df.grp == g).sum() >= 5]
    cat_pts.append(point(df.hc, DISPLAY_NAMES["interface_hc"], CURVE_COLORS["interface_hc"]))

    noniface = df[df.grp.isin(["surface", "buried"])]
    rsa_pts = []
    for (lo, hi, name), color in zip(RSA_BIN_EDGES, RSA_COLORS):
        mask = (noniface.rsa >= lo) & (noniface.rsa < hi)
        hi_disp = min(hi, 1.0)
        rsa_pts.append(point(df.index.isin(noniface.index[mask]),
                             f"{name} (RSA {lo:.2f}–{hi_disp:.2f})", color))

    return cat_pts, rsa_pts


def plot_on_axes(axes, cat_pts, rsa_pts, compact=False):
    """Draw the two calibration scatters onto pre-supplied axes. Returns
    summary_rows (list[str]) for the TSV output.

    `compact`: inside the combined robustness figure the panels are 31 mm
    square, so the key goes in the panel with the short group names that the
    interface row above already spells out, and no sample sizes -- those are
    in the figure caption.
    """
    summary_rows = []
    titles = ["Structural groups", "RSA bins (non-interface)"]
    for ax, pts, title in zip(axes, (cat_pts, rsa_pts), titles):
        ax.plot([0, 1], [0, 1], color=plot_style.GREY, linestyle="--", lw=0.6,
                alpha=0.9, zorder=0)
        for p in pts:
            ax.scatter(p["obs"], p["pred"], s=14, color=p["color"], zorder=3,
                      edgecolor="black", linewidth=0.5,
                      label=f"{p['label']} (n={p['n']:,})")
            summary_rows.append(f"{title}\t{p['label']}\t{p['n']}\t{p['obs']:.4f}\t{p['pred']:.4f}")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Observed fraction disrupted", fontsize=7)
        ax.set_ylabel("Predicted fraction disrupted", fontsize=7)
        # Editorial row: figure files must not carry panel titles. In the
        # manuscript figure (compact) the legend names the two panels; the
        # standalone diagnostic plot keeps its titles.
        if not compact:
            ax.set_title(title, fontsize=7)
        ax.grid(False)
        if not compact:
            ax.legend(loc="upper left", fontsize=5.5, frameon=False)
        else:
            h, _ = ax.get_legend_handles_labels()
            lab = [_SHORT_OF.get(p["label"], _RSA_SHORT(p["label"]))
                   for p in pts]
            # Lower right: the points sit on or above the identity line, so
            # the triangle below it is the one clear corner in both panels.
            ax.legend(h, lab, loc="lower right", fontsize=5.0, frameon=True,
                      framealpha=1.0, edgecolor="none", facecolor="white",
                      handlelength=0.8, handletextpad=0.25, scatterpoints=1,
                      labelspacing=0.3, borderaxespad=0.15, borderpad=0.25)
    return summary_rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cat_pts, rsa_pts = compute_points()

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.6))
    summary_rows = plot_on_axes(axes, cat_pts, rsa_pts)
    plt.tight_layout()
    out_png = os.path.join(OUT_DIR, "calibration_by_group.png")
    plt.savefig(out_png, dpi=SAVE_DPI, bbox_inches="tight")
    print(f"Saved: {out_png}")

    out_tsv = os.path.join(OUT_DIR, "calibration_by_group_summary.tsv")
    with open(out_tsv, "w") as f:
        f.write("panel\tgroup\tn\tobserved\tpredicted\n")
        f.write("\n".join(summary_rows) + "\n")
    print(f"Saved: {out_tsv}")


if __name__ == "__main__":
    main()
