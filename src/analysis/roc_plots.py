# %% [markdown]
# # ROC Plots with GCV Iterations

# %% Imports
import matplotlib.pyplot as plt
from analysis import plot_style
from analysis.plot_style import (
    GREY, METHOD_COLORS, SAVE_DPI, WIDTH_2COL, bootstrap_box, panel_label)
from sklearn.metrics import roc_curve, auc
import pickle
import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
import glob
import os

import pandas as pd

# --- repo-relative path resolution (see src/paths.py) ---
from utils.legacy_guard import DATASET_SUFFIX
from analysis.method_names import (  # noqa: E402
    _SHORT_DATASET_NAMES, METHOD_DISPLAY_NAMES, extract_method_and_dataset,
    with_baseline_variants)
from utils.legacy_guard import LegacyInputError, reject_legacy_dataset_name  # noqa: E402
from paths import ANNOTATIONS_DIR, GCV_RESULTS_DIR, cv_reference_dir  # noqa: E402
from ids import is_uniprot_accession  # noqa: E402  (single definition, see src/ids.py)
from analysis.gcv_curves import N_SEM_DIVISOR  # noqa: E402  (single definition)
from utils.gcv_common import (  # noqa: E402
    DATASET_CONFIGS, StaleCacheError, load_data, load_positional_cache,
    load_skempi_train_uniprots, skempi_test_class)
from utils.identifiers import bare_accession, pair_id, split_legacy_pair  # noqa: E402


plot_style.apply()   # shared rcParams + Agg backend

WORKING_DIR = str(GCV_RESULTS_DIR)
# Canonical CV artifacts, in-repo (datasets/cv_reference/).  These were
# hardcoded to an external cv_splits/ whose seed-1 pair_test_classes is the
# corrupt file of defect 2 -- so the iptm stratification silently missed that
# fix while every GNN method received it.
CV_REF = str(cv_reference_dir())

# `StaleCacheError` moved to `utils.gcv_common` (2026-09-10): it is the one
# definition every GCV-pkl / positional-cache consumer imports, not something
# specific to ROC plotting. Re-exported here (the `import` above binds the
# name in this module's namespace) so `from roc_plots import StaleCacheError`
# in biclass_sf_gcv.py / interface_analysis.py / plddt_stratification.py keeps
# working without those files needing to change on the same day.
# %% Helper functions
#
# NOTHING IS LOADED AT IMPORT TIME.
# Until 2026-09-10 this module opened `all_to_uniprot.pkl` and
# `confidence_scores.pkl`, np.load-ed a third file, and ran the ipTM key
# normalisation below -- all at module scope. That made `import roc_plots` fail
# outright on any machine missing those three files, which is every fresh clone,
# and it made the module unimportable from a test. The data is now loaded on
# first use and cached; `precompute_gcv_inputs()` was moved out of import time
# earlier for exactly this reason, and this is the other half of that change.
from collections import defaultdict

_ALL_TO_UNIPROT = None
_IPTM_SCORES = None


def _all_to_uniprot():
    """Gene-symbol/RefSeq -> UniProt map, loaded once on first use."""
    global _ALL_TO_UNIPROT
    if _ALL_TO_UNIPROT is None:
        with open(ANNOTATIONS_DIR / 'all_to_uniprot.pkl', 'rb') as f:
            _ALL_TO_UNIPROT = pickle.load(f)
    return _ALL_TO_UNIPROT


def _legacy_iptm_key(wt_id):
    """Normalise one `confidence_scores.pkl` key to a `(p1, p2)` UniProt pair.

    This is the only place `split_legacy_pair` is warranted: the AF3 confidence
    pickle predates the `__` convention and its keys really are ambiguous
    composites. Everything downstream joins on explicit columns.
    """
    p1, p2 = split_legacy_pair(wt_id)
    if not p1.lower().startswith('np_'):
        p1 = p1.replace('_', '-')
    p1 = p1.upper()
    p2 = p2.replace('_', '-').upper()
    a2u = _all_to_uniprot()
    if not is_uniprot_accession(p1) and p1 in a2u:
        p1 = a2u[p1]
    if not is_uniprot_accession(p2) and p2 in a2u:
        p2 = a2u[p2]
    return p1, p2


def _iptm_scores():
    """`{pair_id: {iptm, ptm}}`, built once on first use.

    Registers each pair under its own accessions and, where either side is an
    isoform, under the parent as well: the AF3 run was keyed by whatever
    accession the structure was built from, which is not always the accession
    the canonical row carries.
    """
    global _IPTM_SCORES
    if _IPTM_SCORES is not None:
        return _IPTM_SCORES

    with open(ANNOTATIONS_DIR / 'confidence_scores.pkl', 'rb') as f:
        raw = pickle.load(f)
    a2u = _all_to_uniprot()

    scores = defaultdict(dict)
    for key in raw:
        p1, p2 = _legacy_iptm_key(key)
        if (not is_uniprot_accession(p1) and not is_uniprot_accession(p2)
                and not (p1 in a2u and p2 in a2u)):
            print(f"[iptm] unresolved pair: {p1} {p2}")
        for k1 in {p1, bare_accession(p1)}:
            for k2 in {p2, bare_accession(p2)}:
                entry = scores[pair_id(k1, k2)]
                entry.setdefault('iptm', raw[key]['iptm'])
                entry.setdefault('ptm', raw[key]['ptm'])
        exact = scores[pair_id(p1, p2)]
        exact['iptm'] = raw[key]['iptm']
        exact['ptm'] = raw[key]['ptm']
    _IPTM_SCORES = scores
    return _IPTM_SCORES


def _lookup_iptm(interactor, partner):
    """(iptm, ptm) for a pair, or (nan, nan). Keys are CONSTRUCTED, never split."""
    for a, b in ((interactor, partner), (partner, interactor),
                 (bare_accession(interactor), bare_accession(partner)),
                 (bare_accession(partner), bare_accession(interactor))):
        hit = _iptm_scores().get(pair_id(a, b))
        if hit:
            return hit['iptm'], hit['ptm']
    return float('nan'), float('nan')


# `_saambe_test_class` lived here and was a line-for-line duplicate of
# `utils.gcv_common.skempi_test_class`, down to the `{2: 1, 1: 2, 0: 3}` map --
# with its own second copy of the 258-accession cache. Removed 2026-09-10;
# `restratify_skempi_methods.py` already imported the shared one, so the repo had
# one caller doing it right and one doing it wrong.


def _load_canonical_rows(canonical, prefix):
    """Canonical rows for one dataset, verified against the exported CV ordering.

    `load_data` returns the table `export_cv_reference.py` itself consumed, so
    its positional order IS `row_index`. The check against `{prefix}rows.csv.gz`
    makes that an assertion rather than an assumption -- if the table is
    re-derived without re-exporting, the splits and the rows part company and
    every downstream index is off.
    """
    df = load_data(DATASET_CONFIGS[canonical]).reset_index()
    rows_path = f'{CV_REF}/{prefix}rows.csv.gz'
    if os.path.exists(rows_path):
        ref = pd.read_csv(rows_path).sort_values('row_index').reset_index(drop=True)
        cols = ['row_index', 'interactor', 'partner', 'mutation']
        if not df[cols].reset_index(drop=True).equals(ref[cols]):
            raise ValueError(
                f'{canonical}: the canonical table and {os.path.basename(rows_path)} '
                f'disagree ({len(df)} vs {len(ref)} rows). Re-run '
                f'src/analysis/export_cv_reference.py --dataset {canonical}.')
    return df


# Short display key -> (canonical dataset, rows/fold_splits prefix, class-array
# prefix), for the three datasets the comparison figures cover.
#
# This was referenced in four places but defined in none -- `precompute_gcv_inputs()`
# died on a NameError before it could write `{dataset}_SAAMBE-3D_test_classes.npy`,
# and `load_baseline_predictions()` then skipped every SKEMPI-trained method for
# want of that file. MutPred2 survived only because it needs no class array.
#
# The two prefixes differ because the class arrays are still named after the
# SWING/combined run that first produced them; `export_cv_reference.NAMING` is the
# source of truth and this must agree with it.
CANONICAL_DATASETS = {
    "sahni":                      (f"sahni_only{DATASET_SUFFIX}",
                                   "sahni_only_train_", "sahni_only_"),
    "sahni_fragoza":              (f"sahni_fragoza{DATASET_SUFFIX}",
                                   "sahni_fragoza_train_", "swing_train_"),
    "sahni_fragoza_varchamp_all": (f"sahni_fragoza_varchamp_all{DATASET_SUFFIX}",
                                   "sahni_fragoza_varchamp_all_train_",
                                   "combined_sahni_fragoza_varchamp_all_"),
}


def precompute_gcv_inputs():
    """Rebuild the positional per-dataset arrays and the ipTM GCV split pickles.

    This ran at import time until 2026-09-09, which meant that merely importing
    `compute_roc_with_variance` or `plot_roc_with_confidence` re-derived every
    dataset and rewrote `*_SAAMBE-3D_test_classes.npy` and
    `iptm_*_gcv_splits.pkl` as a side effect -- and, once the stale-cache guards
    landed, made the module unimportable whenever any cache was stale.

    `export_reconstruction_tables.py` duplicated two helpers rather than import
    this module for exactly that reason. The body is unchanged and `main()`
    calls it first, so the artifacts and the numbers are identical; only the
    moment it runs has moved.
    """
    global dataset_labels, dataset_complexes, dataset_iptms, dataset_ptms
    global dataset_saambe_test_classes

    dataset_labels = {}
    dataset_complexes = {}
    dataset_iptms = {}
    dataset_ptms = {}
    dataset_saambe_test_classes = {}

    for dataset, (canonical, prefix, ptc_prefix) in CANONICAL_DATASETS.items():
        # A dataset whose row table is absent is skipped, not fatal. The two
        # VarChAMP-derived tables are not redistributable, so a reader working
        # from the Zenodo deposit has three of the five -- and without this,
        # one missing table took down Fig 3, S2 and S4, none of which use it.
        try:
            rows = _load_canonical_rows(canonical, prefix)
        except FileNotFoundError:
            print(f"[skip] {dataset}: no row table for {canonical}; its panels "
                  f"will be absent from figures that use it")
            continue
        interactors = rows['interactor'].tolist()
        partners = rows['partner'].tolist()

        dataset_labels[dataset] = rows['perturbed'].to_numpy()
        # The on-disk `complex_ids` field keeps the legacy `|` join for historical
        # compatibility. Its former readers are gone: `iptm_analysis.py` is archived
        # (2026-09-10, unreferenced by any manuscript figure) and `biclass_sf_gcv.py`
        # now derives its own per-fold row identity from the canonical tables
        # directly rather than reading this pickle. It is CONSTRUCTED from two
        # columns and never split back apart.
        dataset_complexes[dataset] = np.array(
            [f'{a}|{b}' for a, b in zip(interactors, partners)], dtype=object)

        iptms, ptms = zip(*(_lookup_iptm(a, b)
                            for a, b in zip(interactors, partners)))
        dataset_iptms[dataset] = np.array(iptms, dtype=float)
        dataset_ptms[dataset] = np.array(ptms, dtype=float)
        _skempi = load_skempi_train_uniprots()
        dataset_saambe_test_classes[dataset] = np.array(
            [skempi_test_class(a, b, _skempi)
             for a, b in zip(interactors, partners)])

        n_iptm = int(np.sum(~np.isnan(dataset_iptms[dataset])))
        print(f'{dataset} ({canonical}): {len(rows)} rows, {n_iptm} with an AF3 '
              f'confidence score')
        for class_ in (1, 2, 3):
            print('\t', int(np.sum(dataset_saambe_test_classes[dataset] == class_)))
        # Under the FULL, suffixed dataset name -- `load_baseline_predictions`
        # refuses anything without DATASET_SUFFIX, so a class array left over
        # from a superseded mapping generation cannot be read back.
        np.save(f'{WORKING_DIR}/{canonical}_SAAMBE-3D_test_classes.npy',
                dataset_saambe_test_classes[dataset])

    # %% Build GCV split pkl files
    # Seed whose fold ordering the cached comparison-method arrays were written in.
    # They are stored concatenated in fold order, so un-permuting them back to row
    # order needs the split they came from.
    BASE_SEED = 1

    for dataset, (canonical, prefix, ptc_prefix) in CANONICAL_DATASETS.items():
        if dataset not in dataset_labels:
            continue          # skipped above: no row table for this dataset
        n_rows = len(dataset_labels[dataset])

        _base_splits_path = f'{CV_REF}/{prefix}fold_splits_{BASE_SEED}.pkl'
        if not os.path.exists(_base_splits_path):
            print(f'Warning: {_base_splits_path} not found — skipping iptm/saambe '
                  f'processing for {dataset}')
            continue

        with open(_base_splits_path, 'rb') as f:
            base_fold_splits = pickle.load(f)

        def _load_cached(name, n_expected=n_rows, dataset=dataset):
            """A positional comparison-method array, or a 0.5 filler if absent.

            Delegates to the one shared positional-cache check
            (`utils.gcv_common.load_positional_cache`); the wrapper only adds
            this call site's specific regeneration hint to the error.
            """
            path = f'{WORKING_DIR}/{dataset}_{name}.npy'
            try:
                return load_positional_cache(path, n_expected, default_fill=0.5)
            except StaleCacheError as exc:
                raise StaleCacheError(
                    f'{dataset}: {exc} The MutPred2 / SAAMBE-3D / MutPPI caches '
                    f'under {WORKING_DIR} must be recomputed on the canonical rows '
                    f'(datasets/cv_reference/{prefix}rows.csv.gz) before the '
                    f'comparison figure can be rebuilt.') from exc

        mutpred2_preds_1 = _load_cached('mutpred2_standalone_preds')
        saambe_preds_1 = _load_cached('SAAMBE-3D_preds')

        iptms_1     = dataset_iptms[dataset]
        ptms_1      = dataset_ptms[dataset]
        complexes_1 = dataset_complexes[dataset]

        mutpred2_labels_1 = dataset_labels[dataset]

        print(dataset, len(mutpred2_labels_1))

        mutpred2_base_preds  = np.empty(len(mutpred2_preds_1))
        mutpred2_base_labels = np.empty(len(mutpred2_preds_1))
        saambe_base_preds    = np.empty(len(mutpred2_preds_1))
        base_iptms           = np.empty(len(iptms_1))
        base_ptms            = np.empty(len(ptms_1))
        base_complexes       = np.empty(len(complexes_1), dtype=object)

        curr_idx = 0
        for fold, train_idx, test_idx in base_fold_splits:
            for idx in test_idx:
                mutpred2_base_preds[idx]  = mutpred2_preds_1[curr_idx]
                mutpred2_base_labels[idx] = mutpred2_labels_1[curr_idx]
                saambe_base_preds[idx]    = saambe_preds_1[curr_idx]
                base_iptms[idx]           = iptms_1[curr_idx]
                base_ptms[idx]            = ptms_1[curr_idx]
                base_complexes[idx]       = complexes_1[curr_idx]
                curr_idx += 1

        mutpred2_detailed_results = {'iterations': {}}
        saambe_detailed_results   = {'iterations': {}}
        iptm_detailed_results     = {'iterations': {}}

        for gcv_iter in range(30):
            with open(f'{CV_REF}/{prefix}fold_splits_{gcv_iter}.pkl', 'rb') as f:
                fold_splits = pickle.load(f)

            # These splits index the CANONICAL row ordering; the comparison-method
            # arrays above were cached against whatever ordering existed when they
            # were computed. If the dataset has been re-derived since, `base[test_idx]`
            # reads off the end -- say which caches are stale rather than surfacing a
            # bare IndexError.
            n_split_rows = max((int(x) for _f, _tr, te in fold_splits for x in te),
                               default=-1) + 1
            if n_split_rows != len(mutpred2_base_preds):
                raise StaleCacheError(
                    f"{dataset}: {prefix}fold_splits_{gcv_iter}.pkl indexes "
                    f"{n_split_rows} rows but the cached comparison-method "
                    f"predictions cover {len(mutpred2_base_preds)}. The CV reference "
                    f"has been regenerated on the canonical tables, so the MutPred2 "
                    f"/ SAAMBE-3D / iptm caches must be recomputed against the same "
                    f"row set before this figure can be rebuilt.")

            split_pair_test_classes = np.load(
                f'{CV_REF}/'
                f'{ptc_prefix}pair_test_classes_{gcv_iter}.npy'
            )
            fold_n_test = []

            mutpred2_split_preds  = []
            mutpred2_split_labels = []
            saambe_split_preds    = []
            split_iptms           = []
            split_ptms            = []
            split_complexes       = []

            for fold, train_idx, test_idx in fold_splits:
                fold_n_test.append(len(test_idx))
                mutpred2_split_preds.extend(mutpred2_base_preds[test_idx])
                mutpred2_split_labels.extend(mutpred2_base_labels[test_idx])
                saambe_split_preds.extend(saambe_base_preds[test_idx])
                split_iptms.extend(base_iptms[test_idx])
                split_ptms.extend(base_ptms[test_idx])
                split_complexes.extend(base_complexes[test_idx])

            mutpred2_split_preds  = np.array(mutpred2_split_preds)
            mutpred2_split_labels = np.array(mutpred2_split_labels)
            saambe_split_preds    = np.array(saambe_split_preds)
            split_iptms           = np.array(split_iptms)
            split_ptms            = np.array(split_ptms)
            split_complexes       = np.array(split_complexes, dtype=object)

            # Round-trip check: re-permuting BASE_SEED's split must reproduce the
            # arrays it was un-permuted from. If it does not, the cache and the
            # split are not the same run.
            if gcv_iter == BASE_SEED:
                if not (np.array_equal(mutpred2_split_preds,  mutpred2_preds_1) and
                        np.array_equal(mutpred2_split_labels, mutpred2_labels_1) and
                        np.array_equal(saambe_split_preds,    saambe_preds_1)):
                    raise StaleCacheError(
                        f'{dataset}: the cached comparison-method arrays do not '
                        f'round-trip through {prefix}fold_splits_{BASE_SEED}.pkl, '
                        f'so they were written against a different fold ordering. '
                        f'Recompute them under {WORKING_DIR}.')

            mutpred2_iteration_results = {'folds': {}}
            saambe_iteration_results   = {'folds': {}}
            iptm_iteration_results     = {'folds': {}}

            curr_idx = 0

            for fold, n_test in enumerate(fold_n_test):
                mutpred2_preds_fold  = mutpred2_split_preds[curr_idx:curr_idx + n_test]
                mutpred2_labels_fold = mutpred2_split_labels[curr_idx:curr_idx + n_test]
                saambe_preds_fold    = saambe_split_preds[curr_idx:curr_idx + n_test]
                fold_iptms           = split_iptms[curr_idx:curr_idx + n_test]
                fold_ptms            = split_ptms[curr_idx:curr_idx + n_test]
                fold_complexes       = split_complexes[curr_idx:curr_idx + n_test]
                pair_test            = split_pair_test_classes[curr_idx:curr_idx + n_test]

                mutpred2_fold_results = {
                    f'class_{c}': {'preds': [], 'labels': [], 'auc': None}
                    for c in [1, 2, 3]
                }
                saambe_fold_results = {
                    f'class_{c}': {'preds': [], 'labels': [], 'auc': None}
                    for c in [1, 2, 3]
                }
                iptm_fold_results = {
                    f'class_{c}': {'complex_ids': [], 'iptms': [], 'ptms': []}
                    for c in [1, 2, 3]
                }

                for pair_test_class in (1, 2, 3):
                    valid_mask = (pair_test == pair_test_class) & (mutpred2_preds_fold != -1)
                    ck = f'class_{pair_test_class}'

                    mutpred2_class_preds = mutpred2_preds_fold[valid_mask]
                    saambe_class_preds   = saambe_preds_fold[valid_mask]
                    class_iptms          = fold_iptms[valid_mask]
                    class_ptms           = fold_ptms[valid_mask]
                    class_complexes      = fold_complexes[valid_mask]
                    class_labels         = mutpred2_labels_fold[valid_mask]

                    mutpred2_fold_results[ck]['preds']   = mutpred2_class_preds.copy()
                    mutpred2_fold_results[ck]['labels']  = class_labels.copy()
                    saambe_fold_results[ck]['preds']     = saambe_class_preds.copy()
                    saambe_fold_results[ck]['labels']    = class_labels.copy()
                    iptm_fold_results[ck]['complex_ids'] = class_complexes.tolist()
                    iptm_fold_results[ck]['iptms']       = class_iptms.copy()
                    iptm_fold_results[ck]['ptms']        = class_ptms.copy()

                    n_pos = np.sum(class_labels == 1)
                    n_neg = np.sum(class_labels == 0)

                    if n_pos > 0 and n_neg > 0:
                        mutpred2_fold_results[ck]['auc'] = roc_auc_score(class_labels, mutpred2_class_preds)
                        saambe_fold_results[ck]['auc']   = roc_auc_score(class_labels, saambe_class_preds)
                    else:
                        mutpred2_fold_results[ck]['auc'] = np.nan
                        saambe_fold_results[ck]['auc']   = np.nan

                iptm_iteration_results['folds'][fold] = iptm_fold_results
                curr_idx += n_test

            iptm_detailed_results['iterations'][gcv_iter] = iptm_iteration_results

        with open(f'{WORKING_DIR}/iptm_{dataset}_gcv_splits.pkl', 'wb') as f:
            pickle.dump(iptm_detailed_results, f)



# %% [markdown]
# ### Main Analysis

# %% Configuration
SAVE_PLOTS = True
SAVE_DIR = "roc_plots_with_variance"

FOR_SLIDES = False
# Article scale. These figures used to be drawn 18 inches wide and then shrunk
# to the 183 mm column, a 2.5x reduction that took the 9 pt legend down to
# 3.6 pt on the page -- which is what the editor flagged. They are now drawn at
# the size they print at, so these are the sizes a reader sees: the journal
# floor is 5 pt and its ceiling 7 pt, with 8 pt bold allowed for panel letters.
TITLE_FONTSIZE  = 20 if FOR_SLIDES else 7
FONTSIZE_LEGEND = 11 if FOR_SLIDES else 5.5
FONTSIZE_AXIS   = 16 if FOR_SLIDES else 7

# Three panels across the full 183 mm column, with room below each for up to
# 12 legend rows at 5.5 pt (row 41 moved the legends out of the plots). Still
# well inside the 170 mm page maximum.
FIGSIZE_3PANEL = (WIDTH_2COL, WIDTH_2COL / 3.0 * 0.92 + 1.45)

#: ROC and PR panels are drawn square -- both axes are rates on [0, 1], so a
#: wider-than-tall box tilts the chance diagonal off 45 degrees and stretches
#: the curves horizontally. The axes carry set_aspect('equal'), which pins the
#: shape; this height is chosen so the square box fills the width rather than
#: leaving gaps between the panels.
FIGSIZE_3PANEL_SQUARE = (WIDTH_2COL, WIDTH_2COL / 3.0 * 0.92 + 1.45 + 0.60)

# ── Toggle these to switch modes ─────────────────────────────────────────────
ABLATION = False   # True = ablation plots, False = method comparison plots
PRC      = False   # False → ROC curves / AUC,  True → PR curves / AP
BOXPLOT  = False   # False → mean curve + CI,   True → box plots of AUC/AP
# ─────────────────────────────────────────────────────────────────────────────

# Ablation variant display names and colors
# Ablation: megascale_all (new best) vs other megascale variants + Full (old baseline)
# Keys carry DATASET_SUFFIX because that is what the result FILENAMES carry
# (`MutPredPPI_sahni_fragoza_mapped090826_<arm>_detailed_results.pkl`). They used
# to omit it, so every arm was skipped as "not in ABLATION_DISPLAY_NAMES" and the
# ablation figure came out empty -- silently, because a skip is a print.
_ABL = f"MutPredPPI_sahni_fragoza{DATASET_SUFFIX}"
ABLATION_DISPLAY_NAMES = {
    f'{_ABL}_megascale_all':        'MutPred-PPI',
    # The three freeze arms are complements of each other: fix the mutation
    # representation, fix the structural half, or fix both and train only the
    # head. 'Freeze Both' was called 'Head Only', which described what stayed
    # trainable rather than what was held fixed, so it did not read as the third
    # member of the set.
    f'{_ABL}_freeze_mut_processor': 'Freeze Mut Processor',
    f'{_ABL}_freeze_gat':           'Freeze GAT',
    f'{_ABL}_megascale_head':       'Freeze Both',
    f'{_ABL}_megascale_all_no-gat': 'No GAT',
    f'{_ABL}_megascale_all_no-mut': 'No Mutation Processor',
    f'{_ABL}_megascale_all_wt-emb': 'WT Embedding',
    f'{_ABL}_scratch':              'No Pretrain',
    f'{_ABL}_prior_best':           'Prior Best',
    f'{_ABL}_pretrain_zero_shot':   'Stability Pretrain (zero-shot)',
}
# 'Prior Best' is the prior published model, run as a fine-tuning arm: its own
# checkpoint and mutation-diff scaler, with the mutation representation frozen.
#
# It is EXCLUDED by default. Its artifacts live in
# `archive/ablation_artifacts/prior_best/` and in `weights/v1_0/`, neither of
# which ships in a clone, so including it by default would leave every external
# reproducer with a figure they cannot regenerate. It is also not an ablation of
# the current architecture but a different published model, which makes it a
# different kind of comparison from the rest of the bars.
#
# Set `roc_plots.INCLUDE_PRIOR_BEST = True`, or pass `--include-prior-best` to
# `run_roc_ablation.py`, to draw it.
PRIOR_BEST_DISPLAY_NAME = 'Prior Best'
INCLUDE_PRIOR_BEST = False

# Accessible palette (analysis.plot_style.PALETTE and its checked extensions).
# The previous map was matplotlib's tab10, which put 'No GAT' in red beside
# 'WT Embedding' in green -- the red/green pair the journal asks authors to
# avoid.
ABLATION_COLORS = {
    'MutPred-PPI':              '#d7191c',  # red — the published model, same as every other figure
    'Freeze Mut Processor':     '#0059a0',
    'Freeze GAT':               '#3d9ad1',
    'Freeze Both':              '#785ef0',
    'No GAT':                   '#d55e00',
    'No Mutation Processor':    '#c77f00',
    'WT Embedding':             '#009e73',
    'No Pretrain':              '#949494',
    'Prior Best':               '#525252',
    'Stability Pretrain (zero-shot)': '#882255',
}

# Method name mapping (comparison mode) — only methods listed here are plotted

# The per-method colours now live in analysis.plot_style.METHOD_COLORS, which
# the blind-test figure reads too, so the two figures can no longer drift
# apart. The old map here was tab10-derived: MutPred-PPI blue, SWING (Test
# Pretrain) red and MutPred2 green put a red and a green curve in the same
# panel, which the journal asks authors to avoid.
colors = dict(METHOD_COLORS)

# Keyed on the SHORT dataset names (method_names._SHORT_DATASET_NAMES values).
dataset_to_display_name = {
    'sahni':                      'Mendelian',
    'sahni_fragoza':              'Mendelian and Population',
    'sahni_fragoza_varchamp_all': 'Mendelian, Population, and Benchmark',
}

# %% Analysis functions
def load_detailed_results(filepath):
    with open(filepath, 'rb') as f:
        return pickle.load(f)


def extract_ablation_method_and_dataset(filename):
    """Method key and SHORT dataset name from an ablation results filename.

    Unlike `method_names.extract_method_and_dataset`, the method key here is the
    raw basename: ablation variants are keyed by their own filenames in
    `ABLATION_DISPLAY_NAMES`, not mapped onto canonical method names. Dataset
    resolution and the legacy check are shared, though.

    `dataset='legacy'` means the filename carries a retired dataset token or
    lacks the `_mapped090826` suffix a fresh GCV run always writes. Ablation
    mode must apply the same guard as comparison mode, or a pre-090826 file
    gets plotted alongside fresh results under a plausible-looking label --
    the failure `utils.legacy_guard` exists to prevent.
    """
    basename = os.path.basename(filename).replace('_detailed_results.pkl', '')

    try:
        reject_legacy_dataset_name(basename)
    except LegacyInputError:
        return basename, 'legacy'

    full_name = next((f for f in _SHORT_DATASET_NAMES if f in basename), None)
    if full_name is None:
        return basename, 'legacy'
    return basename, _SHORT_DATASET_NAMES[full_name]


from sklearn.metrics import precision_recall_curve, average_precision_score


# Arms that never saw a training fold, so C1/C2/C3 -- which is defined by
# training-set membership -- carries no meaning for them. They are scored on the
# POOLED test set and drawn identically in all three panels, the same treatment
# MutPred2 gets in the blind-test figure.
STRATIFICATION_INDEPENDENT_ABLATIONS = {"Stability Pretrain (zero-shot)"}


def compute_roc_with_variance(detailed_results, prc=False, pooled=False):
    """Per-class ROC/PR aggregates, or one pooled curve repeated across classes.

    `pooled=True` concatenates the three classes within each fold before scoring,
    giving a genuine pooled AUC rather than an average of per-class AUCs, and
    writes that single value into all three class keys.
    """
    key1, key2 = ('recalls', 'precisions') if prc else ('fprs', 'tprs')
    results = {
        f'class_{c}': {key1: [], key2: [], 'aucs': [], 'ns': []}
        for c in [1, 2, 3]
    }

    for iteration_key in detailed_results['iterations']:
        iteration_data = detailed_results['iterations'][iteration_key]
        class_ns = [0, 0, 0]

        for fold_key in iteration_data['folds']:
            fold_data = iteration_data['folds'][fold_key]

            if pooled:
                groups = [(f'class_{c}',
                           np.concatenate([np.array(fold_data[f'class_{k}']['preds'])
                                           for k in (1, 2, 3)]),
                           np.concatenate([np.array(fold_data[f'class_{k}']['labels'])
                                           for k in (1, 2, 3)]))
                          for c in (1, 2, 3)]
            else:
                groups = [(f'class_{c}',
                           np.array(fold_data[f'class_{c}']['preds']),
                           np.array(fold_data[f'class_{c}']['labels']))
                          for c in (1, 2, 3)]

            for class_key, preds, labels in groups:
                class_num = int(class_key[-1])

                if len(preds) > 0 and len(np.unique(labels)) > 1:
                    if prc:
                        precision, recall, _ = precision_recall_curve(labels, preds)
                        score = average_precision_score(labels, preds)
                        results[class_key][key1].append(recall)
                        results[class_key][key2].append(precision)
                    else:
                        fpr, tpr, _ = roc_curve(labels, preds)
                        score = auc(fpr, tpr)
                        results[class_key][key1].append(fpr)
                        results[class_key][key2].append(tpr)

                    results[class_key]['aucs'].append(score)
                    class_ns[class_num - 1] += len(preds)

        for class_num in [1, 2, 3]:
            results[f'class_{class_num}']['ns'].append(class_ns[class_num - 1])

    return results


# short display key -> full config name. Every value must carry DATASET_SUFFIX;
# the assertion is the point, so that regenerating the mapping (and changing the
# constant) turns stale names into a hard failure rather than a silent fallback.
_FULL_DATASET_NAMES = {v: k for k, v in _SHORT_DATASET_NAMES.items()}
assert all(v.endswith(DATASET_SUFFIX) for v in _FULL_DATASET_NAMES.values()), (
    f"_SHORT_DATASET_NAMES has entries not carrying {DATASET_SUFFIX!r}: "
    f"{[v for v in _FULL_DATASET_NAMES.values() if not v.endswith(DATASET_SUFFIX)]}")


def _baseline_array(dataset, suffix):
    """Path to a baseline array, under the CURRENT mapping's name only.

    `dataset` here is the SHORT display key (`sahni_fragoza`); the fixed
    predictors write under the full config name
    (`sahni_fragoza_mapped090826_SAAMBE-3D_preds.npy`), so the short key is
    translated. Only the suffixed name is ever tried: accepting the bare form too
    would happily load an array left over from a previous mapping generation.

    (`import_mutpred2_gcv_scores.py` writes the SHORT key, which is why MutPred2
    was the one baseline that used to load while SAAMBE-3D / MutPPI / MutPPI+
    silently vanished from the GCV figures. It is normalised on read below.)
    """
    stem = _FULL_DATASET_NAMES.get(dataset, dataset)
    if not stem.endswith(DATASET_SUFFIX):
        raise ValueError(
            f"refusing to load a baseline array for {dataset!r}: resolved stem "
            f"{stem!r} does not carry {DATASET_SUFFIX!r}, so it cannot be from "
            f"the current mapping generation.")
    return os.path.join(WORKING_DIR, f'{stem}{suffix}')


def load_baseline_predictions(dataset, prc=False):
    """Load fixed (non-CV) predictor arrays and build per-class ROC inputs."""
    baseline_results = {}
    key1, key2 = ('recalls', 'precisions') if prc else ('fprs', 'tprs')
    auc_lbl = 'AP' if prc else 'AUC'

    labels_file       = _baseline_array(dataset, '_mutpred2_standalone_labels.npy')
    test_classes_file = _baseline_array(dataset, '_SAAMBE-3D_test_classes.npy')

    skempi_methods = ['SAAMBE-3D', 'MutPPI', 'MutPPIPlus']  # DDMutPPI excluded entirely: 87% job-timeout rate on its public API
    for method in skempi_methods:
        preds_file  = _baseline_array(dataset, f'_{method}_preds.npy')
        # SAAMBE-3D also ships a binary classification head, and its native
        # operating point used to be drawn as a star on the ROC. Removed: it
        # invited reading a threshold artefact as a performance claim, and only
        # one method had one, so the panels were not comparable.
        # `*_binary_labels.npy` is still written by saambe3d_cv.py; nothing reads it.
        if not (os.path.exists(preds_file) and os.path.exists(labels_file)
                and os.path.exists(test_classes_file)):
            continue
        try:
            preds        = np.load(preds_file)
            labels       = np.load(labels_file)
            test_classes = np.load(test_classes_file)

            method_key = f'{method.replace("-", "_").lower()}_{dataset}'
            baseline_results[method_key] = {}

            for tc in (1, 2, 3):
                mask     = test_classes == tc
                preds_c  = preds[mask]
                labels_c = labels[mask]
                valid    = ~np.isnan(preds_c)
                preds_c  = preds_c[valid]
                labels_c = labels_c[valid]

                if len(preds_c) == 0 or len(np.unique(labels_c)) < 2:
                    baseline_results[method_key][f'class_{tc}'] = {
                        key1: [], key2: [], 'aucs': [], 'ns': [0]
                    }
                    continue

                if prc:
                    precision, recall, _ = precision_recall_curve(labels_c, preds_c)
                    score = average_precision_score(labels_c, preds_c)
                    v1, v2 = recall, precision
                else:
                    fpr, tpr, _ = roc_curve(labels_c, preds_c)
                    score = auc(fpr, tpr)
                    v1, v2 = fpr, tpr

                entry = {key1: [v1], key2: [v2], 'aucs': [score], 'ns': [len(preds_c)]}

                baseline_results[method_key][f'class_{tc}'] = entry
                print(f"  Loaded {method} class {tc}: {auc_lbl}={score:.4f}", flush=True)

        except Exception as e:
            print(f"  Could not load {method} for {dataset}: {e}")

    for method in ['mutpred2_standalone']:
        preds_file = _baseline_array(dataset, f'_{method}_preds.npy')
        if not (os.path.exists(preds_file) and os.path.exists(labels_file)):
            continue
        try:
            preds  = np.load(preds_file)
            labels = np.load(labels_file)
            valid  = ~np.isnan(preds) & (labels >= 0)
            preds  = preds[valid]; labels = labels[valid]

            if prc:
                precision, recall, _ = precision_recall_curve(labels, preds)
                score = average_precision_score(labels, preds)
                v1, v2 = recall, precision
            else:
                fpr, tpr, _ = roc_curve(labels, preds)
                score = auc(fpr, tpr)
                v1, v2 = fpr, tpr

            print(f"  Loaded {method} for {dataset}: {auc_lbl}={score:.4f}")
            method_key = f'{method.replace("-", "_").lower()}_{dataset}'
            baseline_results[method_key] = {
                f'class_{c}': {key1: [v1], key2: [v2], 'aucs': [score], 'ns': [len(preds)]}
                for c in [1, 2, 3]
            }
        except Exception as e:
            print(f"  Could not load {method} for {dataset}: {e}")

    return baseline_results


# %% Plotting functions
# Source Data export. Off unless a caller sets SOURCE_DATA_DIR; when set, each
# ROC/ablation figure also writes the numbers it plots, so the journal's Source
# Data files are the drawn arrays themselves rather than a reimplementation.
# Nothing here touches a plotted value.
SOURCE_DATA_DIR = None


def _write_source_data(save_path, suffix, rows):
    """Write one Source Data table beside the figure, in SOURCE_DATA_DIR."""
    if not (SOURCE_DATA_DIR and rows and save_path):
        return
    import csv
    os.makedirs(SOURCE_DATA_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(save_path))[0]
    out = os.path.join(SOURCE_DATA_DIR, f'{stem} - {suffix}.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"Source Data: {out} ({len(rows)} rows)")


def plot_roc_with_confidence(results_dict, dataset_name, save_path=None, prc=False,
                              ablation=False, name_map=None):
    """Plot mean ROC or PR curves with 95% CI shading.

    `name_map` overrides the method -> display-name lookup. A caller that
    extends the map for fixed-predictor baselines (`with_baseline_variants`)
    must pass it here. Without it those series fall back to their raw key, so
    the legend reads `saambe_3d_sahni_fragoza` instead of `SAAMBE-3D` -- and
    the colour lookup is keyed on the DISPLAY name, so they all render grey.
    """
    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE_3PANEL_SQUARE)

    key1, key2 = ('recalls', 'precisions') if prc else ('fprs', 'tprs')
    auc_label  = 'AP' if prc else 'AUC'
    xlabel     = 'Recall' if prc else 'False Positive Rate'
    ylabel     = 'Precision' if prc else 'True Positive Rate'
    legend_loc = 'upper right' if prc else 'lower right'

    if name_map is None:
        name_map = ABLATION_DISPLAY_NAMES if ablation else METHOD_DISPLAY_NAMES
    color_map = ABLATION_COLORS        if ablation else colors

    _sd_curves, _sd_summary = [], []
    for class_idx, class_num in enumerate([1, 2, 3]):
        ax = axes[class_idx]
        class_key = f'class_{class_num}'
        legend_items = []

        for method_name, results in results_dict.items():
            if class_key not in results or len(results[class_key]['aucs']) == 0:
                continue

            class_results = results[class_key]
            display_name  = name_map.get(method_name, method_name)
            color         = color_map.get(display_name, '#808080')

            _FIXED_PRED_KEYS = ('mutpred2', 'saambe', 'mutppi')
            is_baseline = (not ablation) and any(
                k in method_name.lower() for k in _FIXED_PRED_KEYS
            )

            mean_x = np.linspace(0, 1, 100)
            ys = []

            for x, y in zip(class_results[key1], class_results[key2]):
                if prc:
                    x, y = x[::-1], y[::-1]
                interp_y = np.interp(mean_x, x, y)
                if not prc:
                    interp_y[0] = 0.0
                ys.append(interp_y)

            ys       = np.array(ys)
            n_curves = 10

            mean_y = np.mean(ys, axis=0)
            if not prc:
                mean_y[-1] = 1.0

            std_y   = np.std(ys, axis=0, ddof=1)
            sem_y   = std_y / np.sqrt(n_curves)
            y_lower = np.clip(mean_y - sem_y, 0, 1)
            y_upper = np.clip(mean_y + sem_y, 0, 1)

            aucs     = np.array(class_results['aucs'])
            mean_auc = np.mean(aucs)
            std_auc  = np.std(aucs, ddof=1)

            if SOURCE_DATA_DIR and not prc:
                _name = display_name.replace('GATMutPPI', 'MutPred-PPI')
                _ns = class_results.get('ns', [])
                _sd_summary.append({
                    'method': _name, 'test_class': class_num,
                    'n': int(np.mean(_ns)) if len(_ns) else '',
                    'mean_AUC': float(mean_auc),
                    'sd_AUC_across_replicates': float(std_auc),
                    'n_replicates': int(len(aucs))})
                for _x, _y, _e in zip(mean_x, mean_y, sem_y):
                    _sd_curves.append({
                        'method': _name, 'test_class': class_num,
                        'false_positive_rate': float(_x),
                        'mean_true_positive_rate': float(_y),
                        'sem_true_positive_rate': float(_e)})

            # The two SWING variants share one colour, so the pretrained one
            # is dash-dotted; every other multi-curve method stays solid.
            pretrain = 'test pretrain' in display_name.lower()
            if is_baseline:
                n_samples = class_results['ns'][0]
                linestyle = ':' if 'mutpred2' in method_name.lower() else '--'
                lw        = 1.1 if 'mutpred2' in method_name.lower() else 0.9
                ax.plot(mean_x, mean_y, color=color, lw=lw, alpha=0.9, linestyle=linestyle)
                legend_items.append(
                    (mean_auc, display_name.replace('GATMutPPI', 'MutPred-PPI'),
                     color, None, n_samples, True)
                )
            else:
                ax.plot(mean_x, mean_y, color=color, lw=1.0, alpha=0.95,
                        linestyle='-.' if pretrain else '-')
                ax.fill_between(mean_x, y_lower, y_upper, color=color,
                                alpha=0.18, linewidth=0)
                legend_items.append(
                    (mean_auc, display_name.replace('GATMutPPI', 'MutPred-PPI'),
                     color, std_auc, n_curves, False)
                )

        if not prc:
            ax.plot([0, 1], [0, 1], color=GREY, linestyle='--', lw=0.6,
                    alpha=0.9, zorder=0)

        legend_items.sort(reverse=True, key=lambda x: x[0])

        handles, labels = [], []
        for item in legend_items:
            mean_auc, name, color, std_auc, n, is_bl = item
            if is_bl:
                handles.append(plt.Line2D(
                    [0], [0], color=color,
                    lw=1.1 if 'mutpred2' in name.lower() else 0.9,
                    linestyle=':' if 'mutpred2' in name.lower() else '--'
                ))
                labels.append(f'{name} ({auc_label}={mean_auc:.3f}, n={n})')
            else:
                handles.append(plt.Line2D(
                    [0], [0], color=color, lw=1.0,
                    linestyle='-.' if 'test pretrain' in name.lower() else '-'))
                labels.append(f'{name} ({auc_label}={mean_auc:.3f}±{std_auc:.3f})')

        _FP = ('mutpred2', 'saambe', 'mutppi')
        for method_name, results in results_dict.items():
            if ablation or not any(k in method_name.lower() for k in _FP):
                n_preds = np.array(results[class_key]['ns'])
                mean_n  = np.mean(n_preds)
                std_n   = np.std(n_preds)
                break

        class_num_to_word = ['One', 'Two', 'Three']
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.02])
        # Both axes are rates on [0, 1]: a square box keeps the chance
        # diagonal at 45 degrees and stops the curves being stretched
        # horizontally by whatever height the legend block leaves over.
        ax.set_aspect('equal', adjustable='box')
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel(xlabel, fontsize=FONTSIZE_AXIS)
        ax.set_ylabel(ylabel if class_idx == 0 else '', fontsize=FONTSIZE_AXIS)
        # Editorial row: figure files must not carry panel titles. The test
        # class and sample size are stated in the legend instead.
        # Background gridlines are on the journal's list of things to avoid.
        ax.grid(False)
        panel_label(ax, 'abc'[class_idx])
        # Editorial row 41: "placing the legends of these panels outside the
        # plots, for example above or below them". Raising the type to 5.5 pt
        # without moving the legend put a 12-entry block on top of the curves,
        # which is worse than the problem it fixed. Each legend now sits below
        # its OWN panel, so it still carries that panel's AUC ranking -- a
        # single legend under the whole figure could not.
        leg = ax.legend(handles, labels, loc='upper center',
                        bbox_to_anchor=(0.5, -0.18),
                        fontsize=FONTSIZE_LEGEND, frameon=False,
                        handlelength=1.6, handletextpad=0.4,
                        labelspacing=0.22, borderaxespad=0.0)

    plt.tight_layout(pad=0.4, w_pad=0.8)
    if save_path:
        # Vector PDF is the figure of record; a PNG is written beside it so
        # figures/ symlinks and the reproduce-all notebook keep working.
        out = plot_style.save(fig, save_path)
        print(f"Saved: {out}")
        _write_source_data(save_path, 'ROC curves', _sd_curves)
        _write_source_data(save_path, 'AUC summary', _sd_summary)
    plt.show()
    return fig


def plot_auc_boxplots(results_dict, dataset_name, save_path=None, prc=False,
                      ablation=False):
    """Box plots of per-fold AUC (or AP) distributions, one panel per class."""
    auc_label = 'AP' if prc else 'AUC'
    name_map  = ABLATION_DISPLAY_NAMES if ablation else METHOD_DISPLAY_NAMES
    color_map = ABLATION_COLORS        if ablation else colors

    class_num_to_word = ['One', 'Two', 'Three']

    fig, axes = plt.subplots(1, 3, figsize=FIGSIZE_3PANEL)

    for class_idx, class_num in enumerate([1, 2, 3]):
        ax = axes[class_idx]
        class_key = f'class_{class_num}'

        entries = []
        for method_name, results in results_dict.items():
            if class_key not in results or len(results[class_key]['aucs']) == 0:
                continue

            aucs = np.array(results[class_key]['aucs'])
            if len(aucs) == 0:
                continue

            display_name = name_map.get(method_name, method_name)
            color        = color_map.get(display_name, '#808080')

            _FIXED_PRED_KEYS = ('mutpred2', 'saambe', 'mutppi')
            is_baseline = (not ablation) and any(
                k in method_name.lower() for k in _FIXED_PRED_KEYS
            )

            if is_baseline:
                n_samples = results[class_key]['ns'][0] if results[class_key]['ns'] else 0

            entries.append((np.mean(aucs), display_name, aucs, color, is_baseline))

        entries.sort(reverse=True, key=lambda e: e[0])

        positions   = list(range(len(entries)))
        tick_labels = []

        for pos, (mean_auc, name, aucs, color, is_baseline) in enumerate(entries):
            label_name = name.replace('GATMutPPI', 'MutPred-PPI')

            if is_baseline or len(aucs) == 1:
                ax.hlines(
                    y=pos, xmin=mean_auc - 0.01, xmax=mean_auc + 0.01,
                    colors=color, linewidths=3, linestyles='--', alpha=0.85,
                    zorder=3,
                )
                ax.plot(mean_auc, pos, marker='D', color=color,
                        markersize=7, zorder=4, alpha=0.9)
                tick_labels.append(f'{label_name}\n({auc_label}={mean_auc:.3f})')
            else:
                bp = ax.boxplot(
                    aucs,
                    positions=[pos],
                    vert=False,
                    widths=0.55,
                    patch_artist=True,
                    manage_ticks=False,
                    showfliers=True,
                    flierprops=dict(marker='o', markersize=4,
                                   markerfacecolor=color, markeredgewidth=0.5,
                                   alpha=0.6),
                    medianprops=dict(color='white', linewidth=2),
                    whiskerprops=dict(color=color, linewidth=1.2, alpha=0.8),
                    capprops=dict(color=color, linewidth=1.5),
                    boxprops=dict(linewidth=0),
                )
                for patch in bp['boxes']:
                    patch.set_facecolor(color)
                    patch.set_alpha(0.75)

                std_auc = np.std(aucs, ddof=1) if len(aucs) > 1 else 0.0
                tick_labels.append(
                    f'{label_name}\n({auc_label}={mean_auc:.3f}±{std_auc:.3f})'
                )

        ax.set_yticks(positions)
        ax.set_yticklabels(tick_labels, fontsize=FONTSIZE_LEGEND)
        ax.set_xlim([0, 1.05])
        ax.set_xlabel(auc_label, fontsize=FONTSIZE_AXIS)
        if class_idx == 0:
            ax.set_ylabel('Method', fontsize=FONTSIZE_AXIS)

        _FP = ('mutpred2', 'saambe', 'mutppi')
        for method_name, results in results_dict.items():
            if class_key in results and len(results[class_key]['ns']) > 0:
                if ablation or not any(k in method_name.lower() for k in _FP):
                    n_arr  = np.array(results[class_key]['ns'])
                    mean_n = np.mean(n_arr)
                    std_n  = np.std(n_arr)
                    break
        else:
            mean_n = std_n = 0

        # Editorial row: figure files must not carry panel titles. The test
        # class and sample size are stated in the legend instead.
        ax.grid(False)
        ax.axvline(x=0.5, color='k', linestyle='--', lw=1.2, alpha=0.4)

    plt.suptitle(
        f'{"AP" if prc else "AUC"} distribution — {dataset_to_display_name.get(dataset_name, dataset_name)}',
        fontsize=TITLE_FONTSIZE + 1,
        y=1.01,
    )
    plt.tight_layout()

    if save_path:
        out = plot_style.save(fig, save_path)
        print(f"Saved: {out}")
    plt.show()
    return fig


def plot_ablation_bars(results_dict, dataset_name, save_path=None, prc=False):
    """Vertical bar chart of mean AUC ± SEM for ablation variants.

    Models on x-axis ordered by C3 performance (MutPred-PPI always first).
    Same model ordering across all three class panels (C1, C2, C3).
    SEM = std / sqrt(10), matching the hardcoded denominator in compute_roc_with_variance.
    """
    auc_label = 'AUC'

    # Determine ordering: MutPred-PPI first, then rest sorted by C3 AUC descending
    def _mean_c3(method_name):
        r = results_dict.get(method_name, {}).get('class_3', {})
        aucs = r.get('aucs', [])
        return np.mean(aucs) if aucs else -1.0

    all_methods = list(results_dict.keys())
    main_method = next(
        (m for m in all_methods if ABLATION_DISPLAY_NAMES.get(m) == 'MutPred-PPI'), None
    )
    others = sorted(
        [m for m in all_methods if m != main_method],
        key=_mean_c3, reverse=True
    )
    ordered_methods = ([main_method] if main_method else []) + others
    ordered_display = [ABLATION_DISPLAY_NAMES.get(m, m) for m in ordered_methods]
    ordered_colors  = [ABLATION_COLORS.get(dn, '#808080') for dn in ordered_display]

    _sd_box, _sd_points = [], []
    x_pos = np.arange(len(ordered_methods))
    # Taller than FIGSIZE_3PANEL: the arm names run to 30 characters and are
    # set at 45 degrees, so they need roughly as much height as the axes do.
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_2COL, WIDTH_2COL / 3.0 * 1.55))

    class_word = {1: 'One', 2: 'Two', 3: 'Three'}

    for class_idx, class_num in enumerate([1, 2, 3]):
        ax = axes[class_idx]
        class_key = f'class_{class_num}'

        for xi, (method_name, display_name, color) in enumerate(
            zip(ordered_methods, ordered_display, ordered_colors)
        ):
            r = results_dict.get(method_name, {}).get(class_key, {})
            aucs = r.get('aucs', [])
            if not aucs:
                continue
            aucs = np.array(aucs)
            mean_auc = float(np.mean(aucs))
            sem_auc  = float(np.std(aucs, ddof=1) / np.sqrt(N_SEM_DIVISOR))
            is_main  = (display_name == 'MutPred-PPI')
            # A box over the per-iteration AUCs, not a bar at their mean with a
            # standard-error whisker: the journal does not accept the latter,
            # which must either show the individual observations or become a
            # box or dot plot. Same box grammar as the enrichment panels --
            # 16th-84th percentile box, median line, 2.5th/97.5th whiskers --
            # so one sentence in the Methods covers every box in the paper.
            #
            # The printed value stays the MEAN, which is the number the
            # submitted figure reported; the line across the box is the median.
            # They are close but not identical, and the caption says which is
            # which rather than restating a published value as something else.
            bootstrap_box(ax, xi, aucs, color, width=0.6,
                          alpha=1.0 if is_main else 0.9)
            whisker_hi = float(np.percentile(aucs, plot_style.BOX_WHISKER_PCT[1]))
            if SOURCE_DATA_DIR:
                _ns = r.get('ns', [])
                _p16, _p84 = (float(v) for v in np.percentile(aucs, [16, 84]))
                _lo, _hi = (float(v) for v in
                            np.percentile(aucs, plot_style.BOX_WHISKER_PCT))
                _sd_box.append({
                    'arm': display_name, 'test_class': class_num,
                    'n': int(np.mean(_ns)) if len(_ns) else '',
                    'mean_AUC_printed': mean_auc,
                    'median_AUC': float(np.median(aucs)),
                    'pct16': _p16, 'pct84': _p84,
                    'pct2.5': _lo, 'pct97.5': _hi,
                    'n_replicates': int(len(aucs))})
                for _i, _a in enumerate(aucs):
                    _sd_points.append({'arm': display_name,
                                       'test_class': class_num,
                                       'replicate': _i + 1,
                                       'AUC': float(_a)})
            # Rotated: nine arms across a 61 mm panel leave about 6 mm per
            # arm, which a horizontal '0.848' overruns into its neighbour.
            ax.text(xi, max(whisker_hi, mean_auc + sem_auc) + 0.006,
                    f'{mean_auc:.3f}',
                    ha='center', va='bottom', fontsize=5, rotation=90,
                    fontweight='bold' if is_main else 'normal', color='black')

        # Sample size from MutPred-PPI (most complete)
        ref_ns = (results_dict.get(main_method or ordered_methods[0], {})
                  .get(class_key, {}).get('ns', []))
        n_label = f'n={int(np.mean(ref_ns))}' if ref_ns else ''
        # Editorial row: figure files must not carry panel titles. The test
        # class and sample size are stated in the legend instead.
        ax.set_xticks(x_pos)
        ax.set_xticklabels(ordered_display, rotation=45, ha='right',
                           fontsize=FONTSIZE_LEGEND)
        ax.set_ylim([0.5, 1.05])  # headroom for the rotated value labels
        ax.set_ylabel(auc_label if class_idx == 0 else '', fontsize=FONTSIZE_AXIS)
        ax.axhline(y=0.5, color=GREY, linestyle='--', lw=0.6, alpha=0.9,
                   zorder=0)
        ax.grid(False)
        panel_label(ax, 'abc'[class_idx])
        ax.set_xlim(-0.6, len(ordered_methods) - 0.4)

    plt.tight_layout(pad=0.4, w_pad=0.8)

    if save_path:
        # Always save with 'ablation_bar' prefix regardless of BOXPLOT flag
        bar_path = save_path.replace('ablation_boxplot_', 'ablation_bar_')
        out = plot_style.save(fig, bar_path)
        print(f"Saved: {out}")
        _write_source_data(bar_path, 'AUC box statistics', _sd_box)
        _write_source_data(bar_path, 'AUC per replicate', _sd_points)
    plt.show()
    return fig


def _dispatch_plot(results_dict, dataset_name, save_path, prc, ablation):
    if ablation and BOXPLOT:
        plot_ablation_bars(results_dict, dataset_name, save_path, prc=prc)
    elif BOXPLOT:
        plot_auc_boxplots(results_dict, dataset_name, save_path, prc=prc, ablation=ablation)
    else:
        plot_roc_with_confidence(results_dict, dataset_name, save_path, prc=prc, ablation=ablation)


# %% Main entry points
def main():
    # Was module-level; see precompute_gcv_inputs.__doc__. main_comparison()
    # reads the arrays and split pickles it writes, so it must run first.
    precompute_gcv_inputs()
    if ABLATION:
        return main_ablation()
    else:
        return main_comparison()


def main_comparison():
    """Compare methods across datasets.

    Only files whose extracted method key is in METHOD_DISPLAY_NAMES are
    included — ablation variants and unrecognized files are silently skipped.
    """
    detailed_files = glob.glob(os.path.join(WORKING_DIR, "*_detailed_results.pkl"))
    detailed_files = [f for f in detailed_files
                      if 'mutpred2' not in f.lower() and 'saambe' not in f.lower()]

    print(f"Found {len(detailed_files)} detailed results files")

    datasets_results = {}

    for filepath in detailed_files:
        print(f"\nProcessing: {os.path.basename(filepath)}")
        method, dataset = extract_method_and_dataset(filepath)

        if dataset == 'legacy':
            print(f"  SKIPPING (stale/legacy dataset, not *_mapped090826): {os.path.basename(filepath)}")
            continue
        if method is None or method not in METHOD_DISPLAY_NAMES:
            print(f"  Skipping: not a recognized comparison method (method={method!r})")
            continue

        try:
            detailed_results = load_detailed_results(filepath)
            roc_results = compute_roc_with_variance(detailed_results, prc=PRC)

            if dataset not in datasets_results:
                datasets_results[dataset] = {}
            datasets_results[dataset][method] = roc_results

            for class_num in [1, 2, 3]:
                class_key = f'class_{class_num}'
                n_curves = len(roc_results[class_key]['aucs'])
                if n_curves > 0:
                    mean_auc = np.mean(roc_results[class_key]['aucs'])
                    std_auc  = np.std(roc_results[class_key]['aucs'])
                    print(f"  Class {class_num}: AUC={mean_auc:.4f}±{std_auc:.4f} (n={n_curves})")

        except Exception as e:
            print(f"  Error processing {filepath}: {e}")

    for dataset in datasets_results.keys():
        print(f"\nLoading baseline predictors for {dataset}")
        baseline_results = load_baseline_predictions(dataset, prc=PRC)
        datasets_results[dataset].update(baseline_results)

    # The only three GCV datasets any figure in this file reads (Fig 3, S1, S7);
    # CANONICAL_DATASETS above is the source of truth this must stay a subset of.
    _ds = list(CANONICAL_DATASETS)  # short display keys: sahni, sahni_fragoza, sahni_fragoza_varchamp_all
    # An extended copy, not an in-place update: METHOD_DISPLAY_NAMES is shared
    # with export_reconstruction_tables.py and must not gain baseline keys there.
    globals()['METHOD_DISPLAY_NAMES'] = with_baseline_variants(_ds)

    if SAVE_PLOTS:
        os.makedirs(os.path.join(WORKING_DIR, SAVE_DIR), exist_ok=True)

    for dataset, methods_results in datasets_results.items():
        print(f"\n{'='*60}")
        print(f"Creating plot for dataset: {dataset}")
        print(f"Methods: {list(methods_results.keys())}")

        if SAVE_PLOTS:
            suffix = 'boxplot' if BOXPLOT else 'roc'
            save_path = os.path.join(WORKING_DIR, SAVE_DIR,
                                     f"{suffix}_{dataset}_with_variance.png")
        else:
            save_path = None

        _dispatch_plot(methods_results, dataset, save_path, prc=PRC, ablation=False)

    return datasets_results


def main_ablation():
    """Compare MutPredPPI ablation variants.

    Only files whose extracted method key is in ABLATION_DISPLAY_NAMES are
    included — comparison methods and unregistered variants are skipped.
    """
    ablation_files = glob.glob(os.path.join(WORKING_DIR, "MutPredPPI_*_detailed_results.pkl"))

    print(f"Found {len(ablation_files)} ablation results files")

    datasets_results = {}

    for filepath in ablation_files:
        print(f"\nProcessing: {os.path.basename(filepath)}")
        method, dataset = extract_ablation_method_and_dataset(filepath)

        if dataset == 'legacy':
            print(f"  SKIPPING (legacy): {os.path.basename(filepath)} carries a "
                  f"retired dataset name or lacks the _mapped090826 suffix")
            continue

        if method not in ABLATION_DISPLAY_NAMES:
            print(f"  Skipping: not in ABLATION_DISPLAY_NAMES (method={method!r})")
            continue

        if (ABLATION_DISPLAY_NAMES[method] == PRIOR_BEST_DISPLAY_NAME
                and not INCLUDE_PRIOR_BEST):
            print(f"  Skipping {PRIOR_BEST_DISPLAY_NAME}: its artifacts are not "
                  f"distributed (pass --include-prior-best to draw it)")
            continue

        try:
            detailed_results = load_detailed_results(filepath)
            roc_results = compute_roc_with_variance(
                detailed_results, prc=PRC,
                pooled=ABLATION_DISPLAY_NAMES.get(method)
                       in STRATIFICATION_INDEPENDENT_ABLATIONS)

            if dataset not in datasets_results:
                datasets_results[dataset] = {}
            datasets_results[dataset][method] = roc_results

            for class_num in [1, 2, 3]:
                class_key = f'class_{class_num}'
                n_curves = len(roc_results[class_key]['aucs'])
                if n_curves > 0:
                    mean_auc = np.mean(roc_results[class_key]['aucs'])
                    std_auc  = np.std(roc_results[class_key]['aucs'])
                    print(f"  Class {class_num}: AUC={mean_auc:.4f}±{std_auc:.4f} (n={n_curves})")

        except Exception as e:
            print(f"  Error processing {filepath}: {e}")

    if SAVE_PLOTS:
        os.makedirs(os.path.join(WORKING_DIR, SAVE_DIR), exist_ok=True)

    for dataset, methods_results in datasets_results.items():
        print(f"\n{'='*60}")
        print(f"Creating ablation plot for dataset: {dataset}")
        print(f"Variants: {list(methods_results.keys())}")

        if SAVE_PLOTS:
            suffix = 'ablation_boxplot' if BOXPLOT else 'ablation'
            save_path = os.path.join(WORKING_DIR, SAVE_DIR,
                                     f"{suffix}_{dataset}_with_variance.png")
        else:
            save_path = None

        _dispatch_plot(methods_results, dataset, save_path, prc=PRC, ablation=True)

    return datasets_results


# %% Run
if __name__ == '__main__':
    results = main()
