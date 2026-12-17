#!/usr/bin/env python
"""Threshold sensitivity analysis for Reviewer 1.

Shows enrichment trends are robust across classification thresholds.
Same layout as enrichment_bootstrap_analysis_sufficient_partners.png but
with one set of overlaid semi-transparent bars per threshold
(0.3, 0.4, 0.5, 0.6, 0.7) on the same axes.

Reads pre-computed posterior_ls.pkl files (list of per-variant partner score
lists) from the classified variant DB directory, reclassifies at each threshold,
then runs multinomial bootstrap enrichment vs gnomAD.

Output:
  results/robustness/threshold_sensitivity.png
  results/robustness/threshold_sensitivity.tsv

Usage:
  conda run -n ppi python src/analysis/threshold_sensitivity.py [--n-bootstrap 10000]
"""

import argparse
import os
import pickle
import numpy as np
import matplotlib
from analysis import edgotypes, plot_style
from analysis.plot_style import (
    GREY, MAX_HEIGHT, SAVE_DPI, WIDTH_2COL, panel_label)
plot_style.apply()   # shared rcParams + Agg backend
import matplotlib.pyplot as plt

# --- repo-relative path resolution (see src/paths.py) ---
from paths import REPO_ROOT, ROBUSTNESS_DIR, VARIANT_DBS_DIR  # noqa: E402


# ── Paths ──────────────────────────────────────────────────────────────────────
_PUB = str(REPO_ROOT)
# Default is the published all-data tree; --data-dir selects the
# Sahni+Fragoza demonstration tree instead.
DATA_DIR = str(VARIANT_DBS_DIR)
_DEMO_STAMP = False
OUT_DIR = str(ROBUSTNESS_DIR)

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
# Color scheme: higher t = more stringent disruption threshold (disease mechanism).
# Blue (permissive, low t) → grey (reference, t=0.5) → red (stringent, high t).
# Follows RdBu diverging palette with medium grey at center to avoid white.
THRESHOLD_COLORS = {
    0.1: "#053061",   # very dark blue  — extremely permissive
    0.2: "#2166ac",   # dark blue
    0.3: "#4393c3",   # medium blue
    0.4: "#92c5de",   # light blue
    0.5: "#636363",   # medium grey     — reference threshold
    0.6: "#f4a582",   # light red-orange
    0.7: "#d6604d",   # medium red
    0.8: "#b2182b",   # dark red
    0.9: "#67001f",   # very dark red   — extremely stringent
}

# ── Group definitions (posterior_ls files) ─────────────────────────────────────
# Each entry: (display_group_key, (db, group), x_label, bar_color)
# Groups and order matching enrichment_bootstrap_sufficient_partners layout

GROUPS = [
    # ClinVar
    ("clinvar_rare_benign",  ("clinvar", "rare_benign"),
     "Rare Benign\n(ClinVar)", "#1565C0"),
    ("clinvar_benign",       ("clinvar", "benign"),
     "Benign\n(ClinVar)", "#1976D2"),
    ("clinvar_pathogenic",   ("clinvar", "pathogenic"),
     "Pathogenic\n(ClinVar)", "#D32F2F"),
    ("clinvar_vus",          ("clinvar", "vus"),
     "VUS\n(ClinVar)", "#9E9E9E"),
    ("clinvar_ar_pathogenic", ("clinvar", "ar_pathogenic"),
     "Pathogenic AR\n(ClinVar)", "#00897B"),
    ("clinvar_ad_pathogenic", ("clinvar", "ad_pathogenic"),
     "Pathogenic AD\n(ClinVar)", "#FFB300"),
    # COSMIC
    ("cosmic_single",        ("cosmic", "cosmic_single"),
     "Single\n(COSMIC)", "#FDD835"),
    ("cosmic_2+",            ("cosmic", "cosmic_2+"),
     "≥2\n(COSMIC)", "#FFCA28"),
    ("cosmic_4+",            ("cosmic", "cosmic_4+"),
     "≥4\n(COSMIC)", "#FF8F00"),
    ("cosmic_8+",            ("cosmic", "cosmic_8+"),
     "≥8\n(COSMIC)", "#FF5722"),
    ("cosmic_16+",           ("cosmic", "cosmic_16+"),
     "≥16\n(COSMIC)", "#E64A19"),
    ("cosmic_32+",           ("cosmic", "cosmic_32+"),
     "≥32\n(COSMIC)", "#B71C1C"),
    ("cosmic_64+",           ("cosmic", "cosmic_64+"),
     "≥64\n(COSMIC)", "#8E0000"),
    ("cosmic_128+",          ("cosmic", "cosmic_128+"),
     "≥128\n(COSMIC)", "#6A0F0F"),
    ("cosmic_256+",          ("cosmic", "cosmic_256+"),
     "≥256\n(COSMIC)", "#4A0A0A"),
    # HGMD
    ("hgmd",                 ("hgmd", "hgmd"),
     "HGMD", "#E74C3C"),
    ("hgmd_ar",              ("hgmd", "ar_hgmd"),
     "AR\n(HGMD)", "#00897B"),
    ("hgmd_ad",              ("hgmd", "ad_hgmd"),
     "AD\n(HGMD)", "#FFB300"),
    # gnomAD AF bins
    ("gnomad_af1",           ("gnomad", "gnomad_upper_af_1e-06"),
     "AF≤1e-6\n(gnomAD)", "#FF7043"),
    ("gnomad_af2",           ("gnomad", "gnomad_upper_af_1e-05"),
     "1e-6<AF≤1e-5\n(gnomAD)", "#FFA726"),
    ("gnomad_af3",           ("gnomad", "gnomad_upper_af_0.0001"),
     "1e-5<AF≤1e-4\n(gnomAD)", "#FFCA28"),
    ("gnomad_af4",           ("gnomad", "gnomad_upper_af_0.001"),
     "1e-4<AF≤1e-3\n(gnomAD)", "#9CCC65"),
    ("gnomad_af5",           ("gnomad", "gnomad_upper_af_0.01"),
     "1e-3<AF≤1e-2\n(gnomAD)", "#66BB6A"),
    ("gnomad_af6",           ("gnomad", "gnomad_upper_af_0.1"),
     "1e-2<AF\n(gnomAD)", "#4CAF50"),
    # NDD
    ("ndd_case",             ("neurodev", "ndd_case"),
     "NDD Case", "#9C27B0"),
    ("ndd_control",          ("neurodev", "ndd_control"),
     "NDD Control", "#607D8B"),
    # ASD
    ("asd",            ("asd", "asd"),
     "ASD Case", "#FF9800"),
]

# gnomAD overall (reference)
GNOMAD_REFERENCE = ("gnomad", "gnomad")

# Visual separators between dataset groups (after these group keys, add spacing)
SEPARATOR_AFTER = {
    "clinvar_ad_pathogenic", "cosmic_256+", "hgmd_ad", "gnomad_af6", "ndd_control",
}


# ── Core helpers ───────────────────────────────────────────────────────────────

def classify_posterior_ls(posterior_ls, threshold):
    """Reclassify each variant's score list at the given threshold.

    Returns array of counts [n_quasi_null, n_edgetic, n_quasi_wt]. The per-variant
    rule is `edgotypes.classify`, so a sweep here cannot drift from the default
    analysis.
    """
    qn = e = qwt = 0
    for scores in posterior_ls:
        cls = edgotypes.classify(scores, threshold)
        if cls == "Quasi-null":
            qn += 1
        elif cls == "Quasi-wild-type":
            qwt += 1
        else:
            e += 1
    return np.array([qn, e, qwt], dtype=float)


def bootstrap_enrichment(obs_counts, ref_counts, n_bootstrap, rng):
    """Multinomial bootstrap; returns (n_bootstrap, 3) array of enrichments."""
    n = obs_counts.sum()
    n_ref = ref_counts.sum()
    if n == 0 or n_ref == 0:
        return np.full((n_bootstrap, 3), np.nan)
    p_obs = obs_counts / n
    p_ref = ref_counts / n_ref
    boot_obs = rng.multinomial(n, p_obs, size=n_bootstrap) / n
    boot_ref = rng.multinomial(n_ref, p_ref, size=n_bootstrap) / n_ref
    # Enrichment = (f_obs - f_ref) / (f_obs + f_ref)
    denom = boot_obs + boot_ref
    denom = np.where(denom == 0, 1e-9, denom)
    return (boot_obs - boot_ref) / denom


def calc_enrichment(f_obs, f_ref):
    denom = f_obs + f_ref
    denom = np.where(denom == 0, 1e-9, denom)
    return (f_obs - f_ref) / denom


# ── Main ───────────────────────────────────────────────────────────────────────

def main(argv=None):
    global DATA_DIR, OUT_DIR, _DEMO_STAMP

    p = argparse.ArgumentParser()
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    p.add_argument("--data-dir", default=None,
                   help=f"classified stratum tables (default: {DATA_DIR})")
    p.add_argument("--outdir", default=None,
                   help=f"figure and table output (default: {OUT_DIR})")
    p.add_argument("--demo-tier", action="store_true",
                   help="stamp the figure as coming from the Sahni+Fragoza "
                        "demonstration model")
    args = p.parse_args(argv)
    if args.data_dir:
        DATA_DIR = args.data_dir
    if args.outdir:
        OUT_DIR = args.outdir
    _DEMO_STAMP = args.demo_tier

    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(42)

    # Load every group's per-variant score lists once
    print("Loading edgotype group tables...")
    group_data = {}
    for gkey, (db, name), label, color in GROUPS:
        group = edgotypes.load_group(DATA_DIR, db, name)
        if group is None:
            print(f"  WARNING: {edgotypes.group_path(DATA_DIR, db, name)} not found")
            continue
        group_data[gkey] = group.scores_by_variant()
        print(f"  {gkey}: n={len(group_data[gkey])}")

    ref_db, ref_name = GNOMAD_REFERENCE
    reference = edgotypes.load_group(DATA_DIR, ref_db, ref_name)
    if reference is None:
        raise FileNotFoundError(
            f"gnomAD reference not found: "
            f"{edgotypes.group_path(DATA_DIR, ref_db, ref_name)}")
    gnomad_all = reference.scores_by_variant()
    print(f"  gnomad_all (reference): n={len(gnomad_all)}")

    # Compute bootstrap enrichment for each threshold and group
    # results[threshold][gkey] = (n_bootstrap, 3) enrichment array (QN, E, QWT)
    results = {}
    tsv_rows = []

    for threshold in THRESHOLDS:
        print(f"\nThreshold {threshold}...")
        results[threshold] = {}
        ref_counts = classify_posterior_ls(gnomad_all, threshold)

        for gkey, pkl_path, label, color in GROUPS:
            if gkey not in group_data:
                continue
            obs_counts = classify_posterior_ls(group_data[gkey], threshold)
            boot = bootstrap_enrichment(obs_counts, ref_counts, args.n_bootstrap, rng)
            results[threshold][gkey] = boot
            n = int(obs_counts.sum())
            for ci, comp in enumerate(["Quasi-null", "Edgetic", "Quasi-wild-type"]):
                m = float(np.median(boot[:, ci]))
                lo = float(np.percentile(boot[:, ci], 16))
                hi = float(np.percentile(boot[:, ci], 84))
                tsv_rows.append(f"{threshold}\t{gkey}\t{comp}\t{n}\t{m:.4f}\t{lo:.4f}\t{hi:.4f}")
            print(f"  {gkey}: n={n} | QN={int(obs_counts[0])} E={int(obs_counts[1])} QWT={int(obs_counts[2])}")

    # Save TSV
    out_tsv = os.path.join(OUT_DIR, "threshold_sensitivity.tsv")
    with open(out_tsv, "w") as f:
        f.write("threshold\tgroup\tedgotype\tn_variants\tmedian_enrichment\tlo68\thi68\n")
        f.write("\n".join(tsv_rows) + "\n")
    print(f"\nSaved: {out_tsv}")

    # ── Plot ───────────────────────────────────────────────────────────────────
    # Build ordered x positions (same as enrichment bootstrap figure)
    groups_in_order = [(gkey, label, color) for gkey, _, label, color in GROUPS
                       if gkey in group_data]

    def _strip_repo(lbl):
        import re as _re
        return _re.sub(r"\s*\((ClinVar|COSMIC|HGMD|gnomAD)\)\s*", " ", lbl).strip()

    _REPO_OF_KEY = (("clinvar", "ClinVar"), ("cosmic", "COSMIC"),
                    ("hgmd", "HGMD"), ("gnomad", "gnomAD"),
                    ("ndd", "NDD"), ("asd", "ASD"))

    def _repo_of(gkey):
        for prefix, name in _REPO_OF_KEY:
            if gkey.startswith(prefix):
                return name
        return ""

    x_ticks = []
    x_labels = []
    x_repos = []
    x_separator_positions = []
    x_pos = 0
    for i, (gkey, label, color) in enumerate(groups_in_order):
        n = len(group_data[gkey])
        x_ticks.append(x_pos)
        # One line, not three. The tick labels are set upright (see below),
        # and a multi-line label rotated 90 degrees lays its lines out side by
        # side, so a three-line label takes three columns and overruns its
        # neighbours at the printed width.
        # The repository is carried by the bracketed headers along the top,
        # as in the main enrichment figure, so it is not repeated here: at
        # 5 pt upright these labels set the height of the whole label band,
        # and "(gnomAD)" in every one of six labels bought nothing.
        x_labels.append(f"{_strip_repo(label)} (n={n:,})".replace("\n", " "))
        x_repos.append(_repo_of(gkey))
        if gkey in SEPARATOR_AFTER and i < len(groups_in_order) - 1:
            x_separator_positions.append(x_pos + 0.5)
            x_pos += 1.5
        else:
            x_pos += 1

    n_groups = len(x_ticks)
    n_thresh = len(THRESHOLDS)
    bar_w = 0.8 / n_thresh  # total bar width = 0.8, split across thresholds
    offsets = np.linspace(-0.4 + bar_w / 2, 0.4 - bar_w / 2, n_thresh)

    # Drawn at the size it prints at: the full 183 mm column, inside the
    # 170 mm page maximum.
    # Height comes from fit_stacked_panels below, which gives each panel the
    # same ENRICH_PANEL_H as every other enrichment figure; this is only the
    # starting guess for the first draw.
    fig, axes = plt.subplots(2, 1, figsize=(WIDTH_2COL, MAX_HEIGHT * 0.88),
                              gridspec_kw={"hspace": 0, "height_ratios": [1, 1]})

    comp_names = ["Quasi-null", "Edgetic"]
    comp_indices = [0, 1]  # indices into the (QN, E, QWT) axis

    for pi, (comp_idx, comp_name) in enumerate(zip(comp_indices, comp_names)):
        ax = axes[pi]

        for ti, threshold in enumerate(THRESHOLDS):
            t_color = THRESHOLD_COLORS[threshold]
            alpha = 0.88 if threshold == 0.5 else 0.60

            for xi, (gkey, label, color) in enumerate(groups_in_order):
                if gkey not in results[threshold]:
                    continue
                boot = results[threshold][gkey]
                vals = boot[:, comp_idx]
                median = float(np.median(vals))
                p16 = float(np.percentile(vals, 16))
                p84 = float(np.percentile(vals, 84))
                xp = x_ticks[xi] + offsets[ti]
                # A dot per threshold over its 16th-84th percentile line, not a
                # bar with an error bar: the journal does not accept a single
                # summary value drawn with an error bar, and offers a dot plot
                # as the alternative. Nine boxes per group would be 0.5 mm wide
                # at this scale, so a dot plot is also the only legible option.
                # The median and the interval are the same numbers the bar and
                # its whisker carried.
                # Drawn boldly on purpose. The first version used 1.5 pt
                # markers over 0.5 pt lines at 55% opacity, which at the
                # printed width was far fainter than the solid bars it
                # replaced and left the panel unreadable. The marks carry the
                # same numbers; only their weight has changed.
                ax.plot([xp, xp], [p16, p84], color=t_color, lw=1.1,
                        alpha=0.85, solid_capstyle="butt", zorder=2)
                ax.plot([xp], [median], marker="o", markersize=2.4,
                        color=t_color, markeredgewidth=0.35,
                        markeredgecolor="black" if threshold == 0.5 else "none",
                        alpha=1.0, zorder=3)

        # Reference line
        ax.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.8,
                   zorder=1)

        # Separator lines
        for sep_x in x_separator_positions:
            ax.axvline(sep_x, color=GREY, linewidth=0.4, linestyle=":",
                       alpha=0.6, zorder=0)

        ax.set_ylabel(f"{comp_name} enrichment", fontsize=7)
        ax.set_xticks(x_ticks)
        ax.set_ylim([-1, 1.05])
        ax.tick_params(axis="y", labelsize=6)
        # Background gridlines are on the journal's list of things to avoid.
        ax.grid(False)

        if pi == 0:
            # Bracketed repository headers, as in the main enrichment figure.
            # The repository used to be repeated in all 39 tick labels, and at
            # 5 pt upright those labels set the height of the whole label
            # band; naming each repository once here says the same thing in a
            # fraction of the space.
            run_start = 0
            for k in range(len(x_repos) + 1):
                if k == len(x_repos) or x_repos[k] != x_repos[run_start]:
                    mid = (x_ticks[run_start] + x_ticks[k - 1]) / 2
                    ax.text(mid, 0.93, x_repos[run_start],
                            ha="center", va="bottom", fontsize=6,
                            fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.2",
                                      facecolor="white", alpha=0.9,
                                      edgecolor=GREY, linewidth=0.4),
                            transform=ax.get_xaxis_transform())
                    run_start = k
            # Legend for thresholds: blue (permissive) → grey (reference) → red (stringent)
            handles = [plt.Rectangle((0, 0), 1, 1,
                                     facecolor=THRESHOLD_COLORS[t],
                                     alpha=0.85 if t == 0.5 else 0.55,
                                     edgecolor="black" if t == 0.5 else "none",
                                     linewidth=1.2 if t == 0.5 else 0.0)
                       for t in THRESHOLDS]
            labels = [f"t={t:.1f}" + (" (ref)" if t == 0.5 else "") for t in THRESHOLDS]
            # Above the axes, not inside the top-right corner, where it ran
            # into the repository headers.
            ax.legend(handles, labels,
                      title="Threshold  (low t = permissive; high t = stringent)",
                      loc="lower center", bbox_to_anchor=(0.5, 1.01),
                      fontsize=5, title_fontsize=5,
                      ncol=9, frameon=False, handlelength=1.0,
                      handletextpad=0.3, columnspacing=0.8)
            ax.set_xticklabels([])
            ax.tick_params(axis="x", which="both", bottom=False, top=False)
            ax.set_yticks([-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0])
            ax.spines["bottom"].set_visible(False)
            # Lowercase, 8 pt bold -- the journal's panel-label spec.
            panel_label(ax, "a", x=-0.05, y=0.99)
        else:
            # Tilted at 45 degrees, which reads far more easily than upright.
            # The clearance that matters for parallel rotated baselines is the
            # perpendicular gap between neighbours, not the horizontal reach
            # of each label: at about 4 mm per group that is 4*sin45 = 2.8 mm
            # against a 1.8 mm line height at 5 pt, so they do not collide.
            # It also costs only sin45 of the label length in height, where
            # upright cost the full length.
            ax.set_xticklabels(x_labels, rotation=45, ha="right",
                               va="top", fontsize=5,
                               rotation_mode="anchor")
            ax.set_yticks([-1.0, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0])
            ax.spines["top"].set_visible(False)
            panel_label(ax, "b", x=-0.05, y=0.99, va="top")

        ax.set_xlim(x_ticks[0] - 0.8, x_ticks[-1] + 0.8)

    plt.subplots_adjust(hspace=0)
    plot_style.fit_stacked_panels(fig, list(axes))
    plot_style.panel_divider(fig, axes[0], axes[1])

    out_png = os.path.join(OUT_DIR, "threshold_sensitivity.png")
    if _DEMO_STAMP:
        plot_style.demo_stamp(fig)
    print(f"Saved: {plot_style.save(fig, out_png, bbox_inches=None)}")


if __name__ == "__main__":
    main()
