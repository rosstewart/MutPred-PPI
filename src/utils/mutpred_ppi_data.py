#!/usr/bin/env python
"""Graph + embedding tensors for MutPred-PPI, built from the canonical tables.

MutPred-PPI is the one method whose inputs a rows table cannot supply directly:
it needs an AF3 contact graph and ProtT5 embeddings per row. This module builds
those from the canonical representation, replacing the previous loader entirely.

What it replaces, and why:

    _load_graphs()        enumerated .mat files and parsed accessions out of
                          FILENAMES, with a per-dataset `id_parts_fn`
    _build_emb_dict()     keyed embeddings by those parsed names
    _find_pair_graph()    tried four directory/orientation combinations
    _remap_vt_ids()       reconciled gene-symbol and UniProt namespaces

All of that existed because identity lived in filenames. Here a pair is
identified by its two sequences (see `contact_graphs.ContactGraphStore`), so
there is nothing to parse and nothing to remap.

The graph arrives as an `edge_index` rather than a dense matrix: that is what
the GAT consumes, and the previous route to it (densify the 0.5%-dense stored
graph, then call `dense_to_sparse` to undo that) cost 157 GB of float64 for
graphs that are 0.23 GB as edge lists.

Node indices stay 0-based -- `mutation_idx` addresses a row of the graph, not a
residue in a mutation string. Cache keys and mutation strings are 1-based.
"""
from __future__ import annotations

import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from contact_graphs import (ContactGraphStore, check_embedding_lengths,
                            two_hop_subgraph)  # noqa: E402
from utils.structures import open_store  # noqa: E402
from paths import DATASETS_DIR, TRAINING_EVAL_DIR  # noqa: E402

TABLES = TRAINING_EVAL_DIR


def prott5_path(dataset: str) -> Path:
    return TABLES / f"{dataset}_prott5.pkl"


def load_prott5(dataset: str) -> dict:
    p = prott5_path(dataset)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found -- run src/data_processing/precompute_prott5_datasets.py "
            f"--dataset {dataset}")
    with open(p, "rb") as f:
        return pickle.load(f)


class MissingInputs(RuntimeError):
    """Raised when a row has no structure or no embedding.

    Comparability is the reason this is fatal: every method is scored on the
    same rows, so a row MutPred-PPI cannot build must be fixed upstream (fold the
    structure, extend the cache) rather than quietly dropped from its denominator
    alone.
    """


def build_tensors(rows, dataset: str, *, store: ContactGraphStore | None = None,
                  t5: dict | None = None, verbose: bool = True,
                  use_wt_emb: bool = False, require_complete: bool = True,
                  two_hop: bool = True,
                  node_chain_flag: bool = False, node_plddt: bool = False,
                  node_pca: int | None = None,
                  residue_cache_path: str | None = None,
                  want_wt_nodes: bool = False):
    """Per-row graph and embedding tensors, aligned to `rows` by position.

    Returns a dict of lists plus `usable`, a boolean mask, and `reasons`, a
    Counter naming why each unusable row was excluded. A row is usable only if
    its pair is in the graph store AND all three embeddings are present.
    `edge_index` is a (2, E) int64 array, both directions plus self-loops,
    oriented so the interactor occupies nodes [0, len(interactor_sequence)).
    With the default `require_complete`, any unusable row raises `MissingInputs`
    listing the counted reasons, so a coverage gap surfaces immediately instead
    of shrinking this method's denominator relative to the others.

    `use_wt_emb` is the `wt-emb` ablation: the interactor's node features become
    its wild-type embedding instead of the mutant one. `mut_diff` is deliberately
    unaffected -- it stays mutant minus wild type, as in the original loader.

    `two_hop` restricts each sample to the two-hop neighbourhood of its mutation
    site. The model reads one node after two GAT layers and pools nothing, so
    this is exact rather than an approximation -- see
    `contact_graphs.two_hop_subgraph`. It is on by default because the full
    complex is ~30x larger than the part that can influence the output, and that
    factor shows up directly in GPU memory and step time. Pass `two_hop=False`
    to reproduce the whole-complex behaviour.

    INTERNAL EXPERIMENTAL OPTIONS (all default-off; with every one at its default
    this function is byte-identical to the published behaviour). None of these
    are used by the publication pipeline.

    `node_chain_flag` appends a 0/1 column marking chain A vs chain B. The graph
    carries no chain identity today -- it is purely positional -- so a head that
    needs to tell the two chains apart cannot.

    `node_plddt` appends the per-residue AF3 pLDDT, scaled to [0,1]. Read from
    the per-residue cache built by `analysis/build_residue_cache.py`; pass
    `residue_cache_path` to point at one built for THIS dataset. The published
    cache at `datasets/annotations/residue_cache.pkl` covers sahni_fragoza only
    (2,867 of 4,436 pairs on sahni_fragoza_varchamp_all -- 35.8% of rows), so
    using it on the larger dataset would silently shrink the denominator. A
    missing or mis-lengthed entry therefore RAISES rather than skipping.

    `node_pca` reduces the ProtT5 block to this many dimensions. The scalar
    columns above are appended AFTER the reduction, never compressed into it.
    NOTE: `build_tensors` runs once for the whole table, before fold splitting,
    so this PCA is fitted transductively. It is unsupervised, and mirrors the
    prefit MegaScale mutation-diff scaler that is already applied identically
    every fold -- acceptable for screening, but refit per-fold before believing
    any result that depends on it.

    `want_wt_nodes` additionally returns `node_emb_wt`, the same graph built
    with wild-type interactor rows, for heads that contrast WT against mutant.

    `seq_lengths` continues to describe the ORIGINAL sequences under `two_hop`:
    it reaches the model only as `num_mut_res`, which the forward ignores
    whenever a mutation-site difference is supplied, and train_fold always
    supplies one.
    """
    own_store = store is None
    store = store or open_store()
    t5 = t5 if t5 is not None else load_prott5(dataset)

    # ── experimental node-feature setup (no-ops unless explicitly enabled) ────
    _res_cache = None
    if node_plddt:
        import pickle as _pickle
        _path = residue_cache_path
        if _path is None:
            from paths import ANNOTATIONS_DIR
            _path = str(ANNOTATIONS_DIR / "residue_cache.pkl")
        with open(_path, "rb") as _fh:
            _res_cache = _pickle.load(_fh)
    _plddt_cache: dict[tuple[str, str], np.ndarray] = {}

    def _plddt_for(ia: str, pa: str, n_nodes: int) -> np.ndarray:
        """Per-residue pLDDT/100 in graph-node order (interactor rows, then partner).

        Raises on a miss or a length disagreement. Silently dropping such rows
        would shrink this method's denominator relative to every other method,
        which is exactly what `require_complete` exists to prevent.
        """
        key = (ia, pa)
        if key not in _plddt_cache:
            from analysis.build_residue_cache import lookup as _residue_lookup
            rec = _residue_lookup(_res_cache, ia, pa)
            if rec is None or rec.get(ia) is None or rec.get(pa) is None:
                raise MissingInputs(
                    f"{ia}/{pa}: no per-residue pLDDT. The published cache covers "
                    f"sahni_fragoza only -- pass residue_cache_path for a cache "
                    f"built from this dataset's rows table.")
            _plddt_cache[key] = np.concatenate(
                [rec[ia]["plddt"], rec[pa]["plddt"]]).astype(np.float32) / 100.0
        arr = _plddt_cache[key]
        if len(arr) != n_nodes:
            raise MissingInputs(
                f"{ia}/{pa}: pLDDT length {len(arr)} != {n_nodes} graph nodes; "
                f"the cache and the sequences disagree.")
        return arr

    n = len(rows)
    _keys = ["edge_index", "node_emb", "mut_diff", "mutation_idx",
             "pos_labels", "neg_labels", "seq_lengths", "clusters"]
    if want_wt_nodes:
        _keys.append("node_emb_wt")
    out = {k: [None] * n for k in _keys}
    usable = np.zeros(n, dtype=bool)
    # A named reason per excluded row, never a bare `continue`: ~1,300 rows once
    # vanished from this path untraced because the skips were silent.
    reasons: Counter = Counter()
    examples: list[str] = []   # a few concrete stale-data cases, for the message

    graph_cache: dict[tuple[str, str], np.ndarray] = {}

    for i, r in enumerate(rows.itertuples(index=False)):
        a_seq, b_seq = r.interactor_sequence, r.partner_sequence
        key = (a_seq, b_seq)
        if key not in graph_cache:
            # Oriented to this interactor by the store, with self-loops already
            # added: rows [0, len(a_seq)) are the mutated protein, always.
            graph_cache[key] = store.load_edge_index(interactor=a_seq,
                                                     partner=b_seq)
        edge_index = graph_cache[key]
        if edge_index is None:
            reasons["no_graph"] += 1
            continue

        wt = t5.get(r.interactor)
        mt = t5.get(f"{r.interactor}_{r.mutation}")
        pb = t5.get(r.partner)
        if wt is None:
            reasons["no_wt_emb"] += 1; continue
        if mt is None:
            reasons["no_mut_emb"] += 1; continue
        if pb is None:
            reasons["no_partner_emb"] += 1; continue

        # Graph/sequence agreement is guaranteed by the store itself; what still
        # has to be checked here is that the EMBEDDINGS describe these sequences
        # and are not stale. Both wild-type and mutant embed the interactor, so
        # both are checked against it.
        bad = (check_embedding_lengths(interactor_seq=a_seq, partner_seq=b_seq,
                                       interactor_emb=wt, partner_emb=pb,
                                       label="WT ")
               or check_embedding_lengths(interactor_seq=a_seq, partner_seq=b_seq,
                                          interactor_emb=mt, label="MUT "))
        if bad:
            reasons["stale_embedding_length"] += 1
            if len(examples) < 5:
                examples.append(f"{r.interactor}/{r.partner}: {bad}")
            continue

        mut_idx = int(r.position) - 1          # 0-based NODE index into the graph

        # The mutation must land on the interactor's own residue. This is the
        # check that makes reading the partner as the interactor impossible: a
        # swapped pair indexes into the wrong chain and almost never finds the
        # expected wild-type residue there. It is a raise, not a skip -- a
        # position that disagrees with its sequence is corrupt input, and the
        # graph node index is derived from it.
        if mut_idx < 0 or mut_idx >= len(a_seq):
            raise MissingInputs(
                f"{r.interactor}/{r.partner} {r.mutation}: position "
                f"{r.position} is outside the interactor ({len(a_seq)} aa)")
        if a_seq[mut_idx] != r.wt_aa:
            raise MissingInputs(
                f"{r.interactor}/{r.partner} {r.mutation}: interactor has "
                f"{a_seq[mut_idx]!r} at position {r.position}, the table says "
                f"{r.wt_aa!r} -- the sequence and the mutation disagree, or the "
                f"chains are swapped")

        node_emb = np.concatenate([wt if use_wt_emb else mt, pb])
        node_emb_wt = np.concatenate([wt, pb]) if want_wt_nodes else None

        # Experimental scalar node features. Appended BEFORE the two-hop slice so
        # the slice applies to the augmented array, and kept out of any PCA below
        # (see `_pca_block`) so they are not compressed into principal components.
        extra_cols = []
        if node_chain_flag:
            extra_cols.append(np.concatenate(
                [np.zeros(len(a_seq), dtype=np.float32),
                 np.ones(len(b_seq), dtype=np.float32)])[:, None])
        if node_plddt:
            extra_cols.append(
                _plddt_for(str(r.interactor), str(r.partner),
                           len(a_seq) + len(b_seq))[:, None])

        local_mut_idx = mut_idx
        if two_hop:
            keep, edge_index, local_mut_idx = two_hop_subgraph(edge_index, mut_idx)
            node_emb = node_emb[keep]
            if node_emb_wt is not None:
                node_emb_wt = node_emb_wt[keep]
            extra_cols = [c[keep] for c in extra_cols]

        out["edge_index"][i] = edge_index
        out["node_emb"][i] = node_emb
        if extra_cols:
            out.setdefault("_extra_cols", [None] * n)[i] = np.hstack(extra_cols)
        if node_emb_wt is not None:
            out["node_emb_wt"][i] = node_emb_wt
        out["mut_diff"][i] = mt[mut_idx] - wt[mut_idx]
        out["mutation_idx"][i] = local_mut_idx
        out["seq_lengths"][i] = [len(a_seq), len(b_seq)]
        out["clusters"][i] = str(r.cluster)
        # Label encoding train_fold expects: a non-empty pos_labels marks a
        # disrupted interaction. Both hold NODE indices, which are 0-based.
        if bool(r.perturbed):
            out["pos_labels"][i], out["neg_labels"][i] = [local_mut_idx], []
        else:
            out["pos_labels"][i], out["neg_labels"][i] = [], [local_mut_idx]
        usable[i] = True
        reasons["ok"] += 1

    if own_store:
        store.close()

    if verbose:
        print(f"  MutPred-PPI tensors: {reasons['ok']}/{n} usable", flush=True)
        for k, v in sorted(reasons.items()):
            if k != "ok" and v:
                print(f"    excluded, {k}: {v}", flush=True)
        for e in examples:
            print(f"      e.g. {e}", flush=True)

    if require_complete and not usable.all():
        missing = "; ".join(f"{k}: {v}" for k, v in sorted(reasons.items())
                            if k != "ok" and v)
        detail = ("\n  e.g. " + "; ".join(examples)) if examples else ""
        raise MissingInputs(
            f"{dataset}: {int((~usable).sum())} of {n} rows lack inputs "
            f"({missing}). Every method must be scored on the same rows, so this "
            f"is an error rather than a NaN. Fold the missing structures and "
            f"extend the ProtT5 cache, or pass require_complete=False to score "
            f"the covered subset.{detail}"
        )

    # ── experimental: PCA the ProtT5 block, then append the scalar columns ───
    # Order matters. The scalars (chain flag, pLDDT) are appended AFTER the
    # reduction; folding them into the PCA input would mix them into principal
    # components and destroy them as interpretable features.
    _extra = out.pop("_extra_cols", None)
    if node_pca is not None or _extra is not None:
        idx_ok = np.flatnonzero(usable)

        def _pca_block(key: str):
            if node_pca is None:
                return None
            rng = np.random.RandomState(0)
            stacked = np.vstack([out[key][i] for i in idx_ok])
            sub = stacked if len(stacked) <= 200_000 else stacked[
                rng.choice(len(stacked), 200_000, replace=False)]
            from sklearn.decomposition import PCA
            p = PCA(n_components=min(node_pca, sub.shape[0], sub.shape[1]),
                    random_state=0).fit(sub)
            if verbose:
                print(f"  node PCA ({key}): {stacked.shape[1]} -> "
                      f"{p.n_components_} dims, "
                      f"{p.explained_variance_ratio_.sum():.3f} variance retained",
                      flush=True)
            return p

        for key in ("node_emb", "node_emb_wt"):
            if key not in out:
                continue
            p = _pca_block(key)
            for i in idx_ok:
                block = out[key][i]
                if p is not None:
                    block = p.transform(block).astype(np.float32)
                if _extra is not None and _extra[i] is not None:
                    block = np.hstack([block, _extra[i]]).astype(np.float32)
                out[key][i] = block

    out["usable"] = usable
    out["reasons"] = reasons
    return out
