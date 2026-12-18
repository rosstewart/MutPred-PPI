#!/usr/bin/env python
import argparse
import numpy as np
import matplotlib.pyplot as plt
from analysis import plot_style
from analysis.plot_style import GREY, METHOD_COLORS, WIDTH_2COL, panel_label
from analysis.gcv_curves import class_roc_auc
import glob
import os
import re

plot_style.apply()   # shared rcParams + Agg backend

# --- repo-relative path resolution (see src/paths.py) ---
from paths import VARCHAMP_BLIND_TEST_DIR  # noqa: E402
from utils.blind_test_common import load_class_arrays  # noqa: E402

WORKING_DIR = str(VARCHAMP_BLIND_TEST_DIR)
SAVE_PLOTS = True
SAVE_DIR = os.path.join(WORKING_DIR, "roc_plots")
FIGURE_DPI = plot_style.FIGURE_DPI
SAVE_DPI = plot_style.SAVE_DPI

# Drawn at the width it prints at -- the full 183 mm column -- so the type size
# set in plot_style is the size a reader sees. These figures used to be drawn
# 18 in wide and shrunk by the typesetter, which took 9 pt legends to 3.6 pt.
#: ROC panels are drawn square -- both axes are rates on [0, 1], so a
#: wider-than-tall box tilts the chance diagonal off 45 degrees. The axes
#: carry set_aspect('equal'); these heights are chosen so the square box
#: fills the width rather than leaving gaps between the panels.
FIGSIZE_3PANEL = (WIDTH_2COL, WIDTH_2COL / 3.0 * 0.92 + 0.60 + 0.30)
#: plot_comparison draws a 12-entry legend below each panel, so it needs the
#: extra height. The training-set comparison has two entries and keeps the
#: legend inside, where it covers nothing.
FIGSIZE_3PANEL_LEGEND_BELOW = (WIDTH_2COL, WIDTH_2COL / 3.0 * 0.92 + 1.45 + 0.60)
FONTSIZE_AXIS = 7
FONTSIZE_TITLE = 7
FONTSIZE_LEGEND = 5.5

METHOD_DISPLAY_NAMES = {
    # VarChAMP blind test method keys (train=sahni_fragoza_mapped090826,
    # test=varchamp_all_mapped090826 -- see run_varchamp_blind_test.py)
    "MutPred-PPI (megascale_all, all-data) (varchamp_blind_test)":        "MutPred-PPI",
    "MutPred-PPI (sahni, megascale_all, all-data) (varchamp_blind_test)": "MutPred-PPI (Sahni only)",
    "eSIG-Net (Sahni+Fragoza train) (varchamp_blind_test)":               "eSIG-Net",
    "SWING (Sahni+Fragoza train) (varchamp_blind_test)":                  "SWING (Blind-Test)",
    "SWING (test pretrain, Sahni+Fragoza train) (varchamp_blind_test)":   "SWING (Test Pretrain)",
    "MutPPI (Sahni+Fragoza train) (varchamp_blind_test)":                 "MutPPI",
    "MutPPIPlus (Sahni+Fragoza train) (varchamp_blind_test)":             "MutPPI+",
    "PPLM_seq_diff (Sahni+Fragoza train) (varchamp_blind_test)":          "PPLM (seq diff)",
    "PPLM_site_diff (Sahni+Fragoza train) (varchamp_blind_test)":         "PPLM (site diff)",
    "MINT_seq_diff (Sahni+Fragoza train) (varchamp_blind_test)":          "MINT (seq diff)",
    "MINT_site_diff (Sahni+Fragoza train) (varchamp_blind_test)":         "MINT (site diff)",
    "SAAMBE-3D (Sahni+Fragoza train) (varchamp_blind_test)":              "SAAMBE-3D",
    "MutPred2 (varchamp_blind_test)":                                     "MutPred2",
}

# One palette for the whole paper: analysis.plot_style.METHOD_COLORS, which
# the cross-validation figure reads too. The previous map was a copy of that
# figure's old tab10 colours, kept in step by hand, and it put SWING (Test
# Pretrain) in red beside MutPred2 in green -- the red/green pair the journal
# asks authors to avoid.
COLORS = dict(METHOD_COLORS)
#: Only this figure draws the Sahni-only model, so its colour is local. Dark
#: blue: it is the same method as MutPred-PPI (red), trained on less data.
COLORS["MutPred-PPI (Sahni only)"] = "#0059a0"

LINE_STYLES = {
    # Fixed (non-GCV) predictors — dashed or dotted to distinguish from trained models
    "MutPred2":  ":",   # dotted
    "SAAMBE-3D": "--",  # dashed
    "MutPPI":    "--",
    "MutPPI+":   "--",
    # The two SWING variants share one amber in the shared palette, so the
    # pretrained one is dash-dotted. Same rule as roc_plots.py.
    "SWING (Test Pretrain)": "-.",
}

# Training-set comparison: all-trained MutPred-PPI models on VarChAMP blind test (no 10-fold)
TRAINING_SET_COMPARISON_METHODS = [
    "MutPred-PPI (megascale_all, all-data) (varchamp_blind_test)",
    "MutPred-PPI (sahni, megascale_all, all-data) (varchamp_blind_test)",
]

# Set to a list of method keys to restrict which methods appear; None = all in display names
METHODS_TO_COMPARE = [
    "MutPred-PPI (megascale_all, all-data) (varchamp_blind_test)",
    "eSIG-Net (Sahni+Fragoza train) (varchamp_blind_test)",
    "SWING (Sahni+Fragoza train) (varchamp_blind_test)",
    "SWING (test pretrain, Sahni+Fragoza train) (varchamp_blind_test)",
    "MutPPI (Sahni+Fragoza train) (varchamp_blind_test)",
    "MutPPIPlus (Sahni+Fragoza train) (varchamp_blind_test)",
    "PPLM_seq_diff (Sahni+Fragoza train) (varchamp_blind_test)",
    "PPLM_site_diff (Sahni+Fragoza train) (varchamp_blind_test)",
    "MINT_seq_diff (Sahni+Fragoza train) (varchamp_blind_test)",
    "MINT_site_diff (Sahni+Fragoza train) (varchamp_blind_test)",
    "SAAMBE-3D (Sahni+Fragoza train) (varchamp_blind_test)",
    "MutPred2 (varchamp_blind_test)",
]


# Methods with no Sahni+Fragoza training component. C1/C2/C3 is defined by
# training-set membership, so the stratification carries no meaning for them:
# they are scored on the pooled test set and drawn identically in all three panels.
STRATIFICATION_INDEPENDENT_METHODS = {
    "MutPred2 (varchamp_blind_test)",
}


def extract_method_name(filepath):
    fname = os.path.basename(filepath)
    return re.sub(r'_c[123]_(labels|preds|vt_ids)\.npy$', '', fname)


def load_method_data(method_name, directory):
    data = {}
    for c in [1, 2, 3]:
        loaded = load_class_arrays(method_name, c, directory, require_vt_ids=False)
        if loaded is None:
            continue
        preds, labels, _vt_ids = loaded
        if len(preds) == 0:
            print(f"Warning: {method_name} c{c} predictions are empty — skipping.")
            continue
        if (preds.max() - preds.min()) < 1e-5:
            print(f"Warning: {method_name} c{c} predictions are constant ({preds[0]:.4f}) — skipping (degenerate).")
            return {}
        data[f"labels_c{c}"] = labels
        data[f"preds_c{c}"]  = preds

    if data and method_name in STRATIFICATION_INDEPENDENT_METHODS:
        present = [c for c in [1, 2, 3] if f"labels_c{c}" in data]
        labels  = np.concatenate([data[f"labels_c{c}"] for c in present])
        preds   = np.concatenate([data[f"preds_c{c}"]  for c in present])
        for c in [1, 2, 3]:
            data[f"labels_c{c}"] = labels
            data[f"preds_c{c}"]  = preds
        data["pooled"] = True
    return data


def plot_comparison(methods_data, save_name="roc_varchamp_blind_test.png"):
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE_3PANEL_LEGEND_BELOW)
    class_labels = ["Class One", "Class Two", "Class Three"]

    for class_idx, c in enumerate([1, 2, 3]):
        ax = axes[class_idx]
        auc_list = []

        for method_name, data in methods_data.items():
            display = METHOD_DISPLAY_NAMES.get(method_name)
            if display is None:
                continue
            labels_key = f"labels_c{c}"
            preds_key  = f"preds_c{c}"
            if labels_key not in data or preds_key not in data:
                continue

            y_true   = data[labels_key]
            y_scores = data[preds_key]
            # Shared NaN policy (see analysis.gcv_curves.class_roc_auc). This
            # used to call roc_curve with no mask at all. The blind test builds
            # tensors with require_complete=False, so an unscored row arrives
            # here as NaN rather than raising -- it should be empty now that
            # structure-less rows are dropped at dataset-build time, but a
            # silent NaN reaching roc_curve is not how we want to find out.
            fpr, tpr, roc_auc = class_roc_auc(y_scores, y_true)
            if fpr is None:
                continue

            color = COLORS.get(display, "#333333")
            lw = 1.2 if "MutPred-PPI" == display else 0.9
            ls = LINE_STYLES.get(display, "-")
            auc_list.append((roc_auc, display, color, len(y_scores), ls, lw, fpr, tpr))

        auc_list.sort(reverse=True, key=lambda x: x[0])

        for roc_auc, display, color, n, ls, lw, fpr, tpr in auc_list:
            ax.plot(fpr, tpr, color=color, lw=lw, linestyle=ls, alpha=0.85)

        # Grey: the diagonal is a reference line, not a method.
        ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", lw=0.6,
                alpha=0.9, zorder=0)

        legend_labels  = [f"{name} (n={n}, AUC={a:.3f})" for a, name, _, n, _, _, _, _ in auc_list]
        legend_handles = [plt.Line2D([0], [0], color=col, lw=lw, linestyle=ls)
                          for _, _, col, _, ls, lw, _, _ in auc_list]

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.02])
        # Square box: both axes are rates on [0, 1], so the chance diagonal
        # should sit at 45 degrees.
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("False Positive Rate", fontsize=FONTSIZE_AXIS)
        if class_idx == 0:
            ax.set_ylabel("True Positive Rate", fontsize=FONTSIZE_AXIS)
        # Editorial row: figure files must not carry panel titles. The test
        # class and sample size are stated in the legend instead.
        # Background gridlines are on the journal's list of things to avoid.
        ax.grid(False)
        panel_label(ax, "abc"[class_idx])
        # Below the axes, not inside them (editorial row 41): a twelve-entry
        # block at 5.5 pt covers the low-FPR corner, which is the part of the
        # curve the comparison turns on. Entries stay in descending AUC order.
        ax.legend(legend_handles, legend_labels, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18),
                  fontsize=FONTSIZE_LEGEND, frameon=False,
                  handlelength=1.6, handletextpad=0.4,
                  labelspacing=0.22, borderaxespad=0.0)

    plt.tight_layout(pad=0.4, w_pad=0.8)

    if SAVE_PLOTS:
        os.makedirs(SAVE_DIR, exist_ok=True)
        save_path = os.path.join(SAVE_DIR, save_name)
        # Vector PDF is the figure of record; the PNG beside it keeps the
        # figures/ symlinks and the reproduce-all notebook working.
        print(f"Saved: {plot_style.save(fig, save_path)}")

    plt.show()


def plot_training_set_comparison(methods_data, save_name="roc_varchamp_blind_test_training_comparison.png"):
    """S2: compare sahni-only vs sahni+fragoza model on VarChAMP blind test."""
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE_3PANEL)
    # Panel titles name the class only; what C1/C2/C3 mean belongs in the
    # caption, not repeated three times across the top of the figure.
    class_labels = ["Class One", "Class Two", "Class Three"]

    for class_idx, c in enumerate([1, 2, 3]):
        ax = axes[class_idx]
        auc_list = []

        for method_name, data in methods_data.items():
            display = METHOD_DISPLAY_NAMES.get(method_name)
            if display is None:
                continue
            labels_key = f"labels_c{c}"
            preds_key  = f"preds_c{c}"
            if labels_key not in data or preds_key not in data:
                continue

            y_true   = data[labels_key]
            y_scores = data[preds_key]
            fpr, tpr, roc_auc = class_roc_auc(y_scores, y_true)
            if fpr is None:
                continue

            color = COLORS.get(display, "#333333")
            lw = 1.2
            ls = "-" if "Sahni only" not in display else "--"
            auc_list.append((roc_auc, display, color, len(y_scores), ls, lw, fpr, tpr))

        auc_list.sort(reverse=True, key=lambda x: x[0])

        for roc_auc, display, color, n, ls, lw, fpr, tpr in auc_list:
            ax.plot(fpr, tpr, color=color, lw=lw, linestyle=ls, alpha=0.85)

        # Grey: the diagonal is a reference line, not a method.
        ax.plot([0, 1], [0, 1], color=GREY, linestyle="--", lw=0.6,
                alpha=0.9, zorder=0)

        legend_labels  = [f"{name} (n={n}, AUC={a:.3f})" for a, name, _, n, _, _, _, _ in auc_list]
        legend_handles = [plt.Line2D([0], [0], color=col, lw=lw, linestyle=ls)
                          for _, _, col, _, ls, lw, _, _ in auc_list]

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.02])
        # Square box: both axes are rates on [0, 1], so the chance diagonal
        # should sit at 45 degrees.
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("False Positive Rate", fontsize=FONTSIZE_AXIS)
        if class_idx == 0:
            ax.set_ylabel("True Positive Rate", fontsize=FONTSIZE_AXIS)
        # Editorial row: figure files must not carry panel titles. The test
        # class and sample size are stated in the legend instead.
        # Background gridlines are on the journal's list of things to avoid.
        ax.grid(False)
        panel_label(ax, "abc"[class_idx])
        # Below the panel, like every other ROC legend in the paper. These
        # two labels are wider than the square axes box, so inside the plot
        # they ran over the tick labels.
        ax.legend(legend_handles, legend_labels, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18),
                  fontsize=FONTSIZE_LEGEND, frameon=False,
                  handlelength=1.6, handletextpad=0.4,
                  labelspacing=0.22, borderaxespad=0.0)

    plt.tight_layout(pad=0.4, w_pad=0.8)

    if SAVE_PLOTS:
        os.makedirs(SAVE_DIR, exist_ok=True)
        save_path = os.path.join(SAVE_DIR, save_name)
        # Vector PDF is the figure of record; the PNG beside it keeps the
        # figures/ symlinks and the reproduce-all notebook working.
        print(f"Saved: {plot_style.save(fig, save_path)}")

    plt.show()


def load_all_methods(method_list, directory, allow_missing=False):
    label_files = glob.glob(os.path.join(directory, "*_c?_labels.npy"))
    all_methods = {extract_method_name(f) for f in label_files}

    methods_to_use = (
        [m for m in method_list if m in all_methods]
        if method_list else sorted(all_methods)
    )
    missing = [m for m in (method_list or []) if m not in all_methods]
    if missing and not allow_missing:
        # A declared method with no arrays used to print a warning and carry on,
        # so the figure silently rendered with fewer methods than it claimed.
        # That is how both SWING arms disappeared from the blind-test figure: a
        # description built as "SWING ((Sahni+Fragoza train))" matched no display
        # name, and nothing failed. A declared method is a promise; keep it.
        raise FileNotFoundError(
            "blind-test figure: no arrays for "
            + ", ".join(repr(m) for m in missing)
            + f" in {directory}.\nEither run the missing method(s), or pass "
            "allow_missing=True if the omission is deliberate.\nFound: "
            + ", ".join(repr(m) for m in sorted(all_methods)))
    if missing:
        print(f"Warning: proceeding without: {missing}")

    all_data = {}
    for method in methods_to_use:
        data = load_method_data(method, directory)
        if data:
            all_data[method] = data
    return all_data


def run_analysis():
    if not os.path.exists(WORKING_DIR):
        raise FileNotFoundError(f"Results directory not found: {WORKING_DIR}")

    all_data = load_all_methods(METHODS_TO_COMPARE, WORKING_DIR)

    print(f"\nMethods loaded ({len(all_data)}):")
    for m in all_data:
        display = METHOD_DISPLAY_NAMES.get(m, m)
        sizes = {c: len(all_data[m].get(f"labels_c{c}", [])) for c in [1,2,3]}
        aucs  = {}
        for c in [1,2,3]:
            if f"labels_c{c}" in all_data[m]:
                _, _, a = class_roc_auc(all_data[m][f"preds_c{c}"],
                                        all_data[m][f"labels_c{c}"])
                aucs[c] = a
        auc_str = "  ".join(f"C{c}={aucs[c]:.3f}" for c in [1,2,3] if c in aucs)
        print(f"  {display}: n={sizes}  {auc_str}")

    if all_data:
        plot_comparison(all_data)

    # S2: training set comparison (runs if sahni-only model results are present)
    comparison_data = load_all_methods(TRAINING_SET_COMPARISON_METHODS, WORKING_DIR)
    if len(comparison_data) == len(TRAINING_SET_COMPARISON_METHODS):
        print("\nGenerating S2 training-set comparison figure...")
        plot_training_set_comparison(comparison_data)
    else:
        missing_ts = [m for m in TRAINING_SET_COMPARISON_METHODS if m not in comparison_data]
        print(f"\nSkipping S2 training-set comparison: missing {missing_ts}")

    return all_data


def main(argv=None):
    """`--outdir` writes the figures somewhere other than results/."""
    global SAVE_DIR
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=SAVE_DIR,
                    help="directory for the figure files (default: %(default)s)")
    args = ap.parse_args(argv)
    SAVE_DIR = args.outdir
    run_analysis()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
