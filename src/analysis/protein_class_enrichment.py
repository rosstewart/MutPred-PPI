#!/usr/bin/env python3
"""Protein class enrichment for ClinVar pathogenic vs all-gnomAD baseline.

For each broad GO-based functional class of interacting protein, computes
Quasi-null and Edgetic enrichment within ClinVar pathogenic variants vs the
all-gnomAD baseline.  Uses the identical multinomial bootstrap, calc_enrichment,
and draw_component logic as variant_db_charts.py so the figure matches Fig 5.

Classes are derived from GO annotations fetched from UniProt REST API.

Usage:
    conda run -n ppi python src/analysis/protein_class_enrichment.py

Output:
    results/protein_class/pathogenic_by_class.png
"""
from __future__ import annotations

import pickle
import sys
from collections import defaultdict
from pathlib import Path

import argparse

import matplotlib
from analysis import plot_style
from analysis.plot_style import (
    GREY, MAX_HEIGHT, SAVE_DPI, WIDTH_2COL, bootstrap_box, panel_label)
plot_style.apply()   # shared rcParams + Agg backend
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# --- repo-relative path resolution (see src/paths.py) ---
from analysis import edgotypes  # noqa: E402
from analysis import training_overlap  # noqa: E402
from analysis.classify_variant_dbs import (  # noqa: E402
    group_by_variant, load_biogrid_partner_counts,
    load_predictions as _load_predictions)
from paths import ANNOTATIONS_DIR, DATA_ROOT, PROTEIN_CLASS_DIR, REPO_ROOT, VARIANT_DBS_DIR  # noqa: E402


_PUB = REPO_ROOT
_BASE = DATA_ROOT
_HOME = _BASE / "home"
_OUT  = PROTEIN_CLASS_DIR

# Import calc_enrichment and plot rcParams from variant_db_charts
from analysis.variant_db_charts import calc_enrichment



ANNOTATION_CSV = PROTEIN_CLASS_DIR / "protein_class_annotations.csv"
# Must match the all-data model used for Fig 5 (weights/MutPred-PPI.pt). The old,
# variant_dbs_classified/ trees hold SF-model predictions; mixing the two
# across panels is what this path previously did.
def _prediction_tsv(db):
    """One database's prediction TSV, in either supported layout.

    Inference writes `{DATA_ROOT}/{db}/mutpred_ppi_predictions.tsv`; the
    reproduction notebook collects them as `{db}_mutpred_ppi_predictions.tsv`.
    Only the collected layout was spelled here, so this figure could not find its
    input at all after a plain inference run -- the same defect that left the
    master CSV loading zero rows. Same resolver as
    `extract_variant_db_stats.prediction_tsv`.
    """
    collected = VARIANT_DBS_DIR / f"{db}_mutpred_ppi_predictions.tsv"
    if collected.exists():
        return collected
    return Path(DATA_ROOT) / db / "mutpred_ppi_predictions.tsv"


CLINVAR_TSV    = _prediction_tsv("clinvar")
GNOMAD_TSV     = _prediction_tsv("gnomad")
PATHOGENIC_PKL = ANNOTATIONS_DIR / "clinvar" / "pathogenic_dirbind_variant_subset.pkl"

# rcParams now come from analysis.plot_style.apply(), so every figure in the
# paper shares one font size, axis weight and output resolution. This block
# was duplicated verbatim in two scripts and absent from the other thirteen.

EDGOTYPE_CLASSES = list(edgotypes.EDGOTYPES)
SCORE_THRESHOLD  = 0.5
N_BOOTSTRAP      = 100_000
MIN_VARIANTS     = 30
RANDOM_SEED      = 42

# Classes to plot (omit "other")
PROTEIN_CLASSES = [
    "kinase",
    "transcription_factor",
    "receptor_signaling",
    "ubiquitin_proteasome",
    "dna_rna_binding",
    "structural_cytoskeletal",
    "metabolic_enzyme",
]

CLASS_X_LABELS = {
    "kinase":                 "Kinase",
    "transcription_factor":   "TF",
    "receptor_signaling":     "Receptor /\nSignaling",
    "ubiquitin_proteasome":   "Ubiquitin /\nProteasome",
    "dna_rna_binding":        "DNA / RNA\nBinding",
    "structural_cytoskeletal":"Structural /\nCytoskeletal",
    "metabolic_enzyme":       "Metabolic\nEnzyme",
}

# Seven hues, checked for colour-vision separation: worst adjacent pair
# dE 18.3 (deuteranopia), dE 19.8 normal vision, all seven at or above 3:1
# against white. The map this replaces paired a green transcription-factor bar
# with an orange-red receptor-signalling bar, which the journal asks authors to
# avoid.
CLASS_COLORS = {
    "kinase":                 "#0059a0",
    "transcription_factor":   "#3d9ad1",
    "receptor_signaling":     "#d55e00",
    "ubiquitin_proteasome":   "#785ef0",
    "dna_rna_binding":        "#009e73",
    "structural_cytoskeletal":"#882255",
    "metabolic_enzyme":       "#c77f00",
}


def load_annotations() -> dict[str, str]:
    df = pd.read_csv(ANNOTATION_CSV)
    return dict(zip(df["uniprot_id"], df["protein_class"]))


#: The coverage rule stated in Methods, matching `classify_variant_dbs.py`'s
#: `--min-partners` default.
MIN_PARTNERS = 3


def _apply_coverage_rule(grouped: dict, db: str,
                         min_partners: int = MIN_PARTNERS) -> dict:
    """Drop variants BioGRID lists >= `min_partners` partners for, scored on fewer.

    Same rule and same source as `classify_variant_dbs.build_arrays`: the
    denominator comes from `{db}_rows.csv.gz`, which keeps the pairs that could
    not be scored, because the predictions TSV holds only the scored ones.
    """
    try:
        biogrid = load_biogrid_partner_counts(db)
    except FileNotFoundError:
        print(f"  [warn] {db}: row table unavailable, so the >= {min_partners} "
              f"tested-partner rule is NOT applied -- these are not the "
              f"published numbers", flush=True)
        return grouped
    kept = {k: v for k, v in grouped.items()
            if not (biogrid.get(k, len(v)) >= min_partners and len(v) < min_partners)}
    dropped = len(grouped) - len(kept)
    if dropped:
        print(f"  coverage rule [{db}]: dropped {dropped:,} of {len(grouped):,} "
              f"variants scored on fewer than {min_partners} of their "
              f">= {min_partners} BioGRID partners", flush=True)
    return kept


def load_predictions(tsv: Path, db: str,
                     drop_training: bool = True) -> dict[tuple[str, str], dict[str, float]]:
    """(uniprot, variant) -> {partner: score}, via the shared reader.

    This figure reads the raw prediction TSVs rather than the classified stratum
    tables, so both filters `classify_variant_dbs.py` applies for Fig 5/S8/S10
    have to be applied here too -- the training-overlap exclusion and the
    partner-coverage rule -- otherwise the same variants would be excluded from
    some panels of the paper and not others.
    """
    grouped = _apply_coverage_rule(group_by_variant(_load_predictions(str(tsv))), db)
    if not drop_training:
        return grouped
    known = training_overlap.training_variants_or_none()
    if known is None:
        print(f"  [warn] {tsv.name}: training table unavailable, so variants seen "
              f"in training are NOT excluded -- these are not the published numbers",
              flush=True)
        return grouped
    kept = {k: v for k, v in grouped.items() if k not in known}
    dropped = len(grouped) - len(kept)
    if dropped:
        print(f"  training-overlap filter [{tsv.stem}]: dropped {dropped:,} of "
              f"{len(grouped):,} variants ({100 * dropped / len(grouped):.2f}%)",
              flush=True)
    return kept


def edgotypes_and_uniprots(
    grouped: dict[tuple[str, str], dict[str, float]],
    subset_by_vt: dict[tuple[str, str], set[str]] | None,
) -> tuple[list[str], list[str]]:
    ecs, unis = [], []
    for (u, v), pscores in grouped.items():
        if subset_by_vt is not None:
            if (u, v) not in subset_by_vt:
                continue
            scores = [pscores[p] for p in subset_by_vt[(u, v)] if p in pscores]
        else:
            scores = list(pscores.values())
        if not scores:
            continue
        ecs.append(edgotypes.classify(scores))
        unis.append(u)
    return ecs, unis


def multinomial_boot(counts: list[int], n: int) -> np.ndarray:
    """(n_bootstrap, 3) fraction array — same method as variant_db_charts.py."""
    total = sum(counts)
    probs = np.array(counts, dtype=float) / total
    return np.random.multinomial(total, probs, size=n) / total


def draw_enrichment_panel(ax, enrichment_boot_per_class, class_counts,
                           plotted, comp_idx, comp_name,
                           plot_idx, n_bonf, is_top):
    """Draw one enrichment panel — mirrors draw_component() in variant_db_charts.py."""
    alpha_bonf = 0.05 / n_bonf

    x_pos = 0
    x_ticks, x_labels = [], []

    for xi, pc in enumerate(plotted):
        vals   = enrichment_boot_per_class[pc][:, comp_idx]
        median = float(np.median(vals))
        p16    = float(np.percentile(vals, 16))
        p84    = float(np.percentile(vals, 84))

        if median >= 0:
            sig_bonf  = float(np.percentile(vals, 100 * alpha_bonf)) > 0
            sig_uncorr = float(np.percentile(vals, 5)) > 0
        else:
            sig_bonf  = float(np.percentile(vals, 100 * (1 - alpha_bonf))) < 0
            sig_uncorr = float(np.percentile(vals, 95)) < 0

        # A box of the bootstrap distribution, not a bar at its median with a
        # whisker: the journal does not accept a single summary value drawn
        # with an error bar. The box IS the 16th-84th percentile interval the
        # whisker carried, and the line across it the same median, so nothing
        # reported changes; the whiskers add the 2.5th and 97.5th percentiles
        # the bar hid.
        bootstrap_box(ax, x_pos, vals, CLASS_COLORS.get(pc, "#666"), width=0.8)

        w_lo, w_hi = np.percentile(vals, plot_style.BOX_WHISKER_PCT)
        y_mark = (w_hi + 0.03) if median > 0 else (w_lo - 0.03)
        if sig_bonf:
            ax.text(x_pos, y_mark, "*", ha="center",
                    va="bottom" if median > 0 else "top",
                    fontsize=7, fontweight="bold", color="black")
        elif sig_uncorr:
            ax.text(x_pos, y_mark, "•", ha="center",
                    va="bottom" if median > 0 else "top",
                    fontsize=5, fontweight="bold", color="black")

        n = sum(class_counts[pc])
        x_labels.append(f"{CLASS_X_LABELS.get(pc, pc)}\n(n={n:,})")
        x_ticks.append(x_pos)
        x_pos += 1

    # One heading for the figure, over the top panel only. Both panels show
    # the same variant set; what separates them is the component, and that is
    # already on each y axis.
    if is_top:
        mid = (len(plotted) - 1) / 2
        ax.text(mid, 1.02, "ClinVar Pathogenic (GO class of interactor)",
                ha="center", va="bottom", fontsize=6, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white",
                          alpha=0.9, edgecolor=GREY, linewidth=0.4),
                transform=ax.get_xaxis_transform())

    ax.axhline(0, color="black", linewidth=0.5, linestyle="--", alpha=0.8,
               zorder=1)
    ax.set_ylabel(f"{comp_name} enrichment", fontsize=7)
    ax.set_xticks(x_ticks)

    if is_top:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", which="both", bottom=False, top=False)
        ax.set_yticks([-0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0])
        ax.spines["bottom"].set_visible(False)
    else:
        ax.set_xticklabels(x_labels, rotation=45, ha="right", va="top",
                           rotation_mode="anchor", fontsize=5)
        ax.set_yticks([-1.0, -0.75, -0.5, -0.25, 0, 0.25, 0.5, 0.75, 1.0])
        ax.spines["top"].set_visible(False)

    # [-1, 1.05] is not an arbitrary pad: E = (f_obs - f_gnomAD) /
    # (f_obs + f_gnomAD) is bounded on [-1, 1], so this is the whole range the
    # statistic can take. Both panels share it, which is what lets them be
    # read against each other. The metabolic-enzyme box reaching -1 is real --
    # that group has 1 edgetic variant in 104, so a good share of bootstrap
    # draws resample zero and land on the floor -- not a clipped box.
    ax.set_ylim(-1, 1.05)
    ax.set_xlim(-0.8, len(plotted) - 0.2)
    ax.tick_params(axis="y", labelsize=6)
    # Background gridlines are on the journal's list of things to avoid.
    ax.grid(False)

    # The panel letters are placed by the caller, in figure coordinates:
    # the two panels differ in height, so one axes-relative offset cannot
    # clear both y-axis labels.


def main(argv=None) -> None:
    global _OUT
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", default=None,
                    help=f"figure and table output (default: {_OUT})")
    args = ap.parse_args(argv)
    if args.outdir:
        _OUT = Path(args.outdir)
    _OUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(RANDOM_SEED)

    print("Loading annotations...", flush=True)
    protein_class = load_annotations()

    print("Loading ClinVar pathogenic subset...", flush=True)
    with open(PATHOGENIC_PKL, "rb") as f:
        raw_subset = pickle.load(f)
    subset_by_vt: dict[tuple[str, str], set[str]] = defaultdict(set)
    for u, v, p in raw_subset:
        subset_by_vt[(u, v)].add(p)

    print("Loading ClinVar predictions...", flush=True)
    clinvar = load_predictions(CLINVAR_TSV, "clinvar")

    print("Loading gnomAD predictions...", flush=True)
    gnomad = load_predictions(GNOMAD_TSV, "gnomad")

    # gnomAD baseline — ALL variants
    print("Computing gnomAD baseline...", flush=True)
    gnomad_ecs, _ = edgotypes_and_uniprots(gnomad, subset_by_vt=None)
    gnomad_counts  = [sum(1 for e in gnomad_ecs if e == ec) for ec in EDGOTYPE_CLASSES]
    gnomad_boot    = multinomial_boot(gnomad_counts, N_BOOTSTRAP)
    print(f"  gnomAD n={len(gnomad_ecs):,}  {dict(zip(EDGOTYPE_CLASSES, gnomad_counts))}", flush=True)

    # ClinVar pathogenic — split by protein class
    print("Computing ClinVar pathogenic edgotypes...", flush=True)
    path_ecs, path_unis = edgotypes_and_uniprots(clinvar, subset_by_vt)
    print(f"  n={len(path_ecs):,}", flush=True)

    class_ecs: dict[str, list[str]] = defaultdict(list)
    for ec, uid in zip(path_ecs, path_unis):
        class_ecs[protein_class.get(uid, "other")].append(ec)

    # Bootstrap enrichment per class
    enrichment_boot: dict[str, np.ndarray] = {}
    class_counts: dict[str, list[int]] = {}

    for pc in PROTEIN_CLASSES:
        ecs = class_ecs.get(pc, [])
        if len(ecs) < MIN_VARIANTS:
            print(f"  [SKIP] {pc}: n={len(ecs)}", flush=True)
            continue
        counts = [sum(1 for e in ecs if e == ec) for ec in EDGOTYPE_CLASSES]
        class_counts[pc] = counts
        obs_boot = multinomial_boot(counts, N_BOOTSTRAP)
        enrichment_boot[pc] = np.array([
            calc_enrichment(obs_boot[i], gnomad_boot[i])
            for i in range(N_BOOTSTRAP)
        ])
        print(f"  {pc}: n={len(ecs):,}  {dict(zip(EDGOTYPE_CLASSES, counts))}", flush=True)

    plotted   = [pc for pc in PROTEIN_CLASSES if pc in enrichment_boot]
    n_bonf    = len(plotted) * 2   # 2 components tested per class
    # The full 183 mm column -- the size it prints at. It was 11.2 in wide
    # (285 mm) and shrunk by the typesetter, which took its labels below the
    # 5 pt floor.
    # Seven groups is a single-column figure. The journal's two widths are
    # 89 and 183 mm; at the group spacing the other enrichment figures use,
    # seven groups come to well under half the double column, so this takes
    # the single one rather than a width of its own invention.
    scaled_w  = plot_style.WIDTH_1COL

    component_names   = ["Quasi-null", "Edgetic"]
    component_indices = [1, 2]   # into EDGOTYPE_CLASSES

    # Two equal panels on one shared scale, as before: they are meant to be
    # compared, and matching them is worth the empty space that a bounded
    # statistic with most groups near zero inevitably leaves. Only the canvas
    # shrank -- 183 x 124 mm was more page than seven groups need.
    # Height from fit_stacked_panels below -- this is the first-draw guess.
    fig, axes = plt.subplots(
        2, 1, figsize=(scaled_w, 3.45),
        gridspec_kw={"hspace": 0, "height_ratios": [1, 1]},
    )
    for plot_idx, (ci, comp_name) in enumerate(zip(component_indices, component_names)):
        draw_enrichment_panel(
            axes[plot_idx], enrichment_boot, class_counts, plotted,
            ci, comp_name, plot_idx, n_bonf, is_top=(plot_idx == 0),
        )

    plt.tight_layout()
    plt.subplots_adjust(hspace=0)
    plot_style.fit_stacked_panels(fig, list(axes))
    plot_style.panel_divider(fig, axes[0], axes[1])

    # Lowercase, 8 pt bold, no parentheses -- the journal's panel-label spec.
    fig.canvas.draw()
    letter_x = min(a.get_position().x0 for a in axes) - 0.105
    # Panel b abuts panel a, so its letter hangs inside its own box; panel a
    # has clear air above it and keeps the letter there, clear of its y axis.
    for letter, ax in zip("ab", axes):
        fig.text(letter_x, ax.get_position().y1, letter,
                 fontsize=plot_style.PANEL_LABEL_SIZE, fontweight="bold",
                 va="top" if letter == "b" else "bottom", ha="left")
    out = _OUT / "pathogenic_by_class.png"
    # Vector PDF is the figure of record; the PNG beside it keeps the
    # figures/ symlinks and the reproduce-all notebook working.
    saved = plot_style.save(fig, out, bbox_inches=None)
    plt.close()
    print(f"\nSaved → {saved}")

    # TSV
    rows = []
    for pc in plotted:
        n = sum(class_counts[pc])
        for ec_idx, ec in enumerate(EDGOTYPE_CLASSES):
            e = enrichment_boot[pc][:, ec_idx]
            rows.append({"protein_class": pc, "edgotype": ec, "n": n,
                         "median": float(np.median(e)),
                         "p16": float(np.percentile(e, 16)),
                         "p84": float(np.percentile(e, 84))})
    pd.DataFrame(rows).to_csv(_OUT / "pathogenic_by_class.tsv", sep="\t", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
