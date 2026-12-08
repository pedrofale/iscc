"""Branched vs linear evolution of the copy-number tree benchmark's tumours (R15, R16).

    ISCC_PAPER_TIER=full python validation/paper/tools/evo_mode.py R15,R16 [--jobs 8] [--out evo_mode.csv]

Three readings of each tumour's mode of evolution, all built on the Lemant et al. (2022) tree balance
index J1 (0: a caterpillar, each clone growing out of the last, i.e. linear; 1: every split even,
i.e. branched):

1. Noble et al. (2022), as the paper's Figure 2E reads it: drivers per cell n, clonal diversity D
   and J1 over the driver-mutation clones (``iscc.inference.mode_indices``), at the full census and
   at the 5% detection limit (J1 is always on the full clone tree). Undefined without drivers, so the
   neutral tumours carry n = 0, D = 1 and no J1.
2. The same on the copy-number clones of the whole tumour: the genotype genealogy contracted to its
   copy-number states (``fig4_trees.contract_states``), node sizes the extant cells of each state,
   and J1 and D over that tree. Defined for the neutral tumours too.
3. J1 of the trees of Figure 4E: the true copy-number tree of the 300 sampled cells and MEDICC2's
   tree of the same clones (read from the scoring run's saved output, not rerun), leaves weighted by
   their sampled cells, MEDICC2's zero-length branches contracted, the normal removed, and in both
   trees every single-child node suppressed, so J1 reads the branching alone and not the trunk (a chain
   of states in the truth, one branch in MEDICC2), which Figure 4E measures on its own.

Item 3 redraws the scoring run's sample (``fig4_trees.sample_cells``, seed 0) and checks that it
holds the same clones with the same cell counts as the saved ``rows.json``.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE))))     # validation/, for its helpers
import fig4_trees as F4  # noqa: E402
import registry as REG  # noqa: E402

from iscc.inference import inverse_simpson, mode_indices, tree_balance_j1  # noqa: E402


def _drop_structural_root(parents, sizes, root):
    """Remove a zero-size root with a single child (the diploid normal above the founder clone)."""
    kids = [c for c, p in parents.items() if p == root]
    if sizes.get(root, 0) == 0 and len(kids) == 1:
        parents = {c: p for c, p in parents.items() if p != root}
        sizes = {n: s for n, s in sizes.items() if n != root}
    return parents, sizes


def cn_population_tree(t):
    """``(parents, sizes)`` of the whole tumour's copy-number clone tree, sizes in extant cancer cells."""
    from iscc.data.human import HumanGenomeLayer
    from iscc.integrations.multiregion import clone_lineage_tree
    layer = HumanGenomeLayer(t, allow_linear=t.genome_params.get("arms") is None)
    alive = {str(g): int(n) for g, n in t.genotypes_counts.items() if n > 0 and t._is_cancer(g)}
    gchildren, groot, _ = clone_lineage_tree(t, present_clones=sorted(alive))
    nodes = (set(gchildren) | {k for ks in gchildren.values() for k in ks}) - {groot}
    geno = sorted(n for n in nodes if not str(n).endswith("#s"))
    cn_p, cn_m = layer.homolog_cn(geno, t)
    key = {g: (tuple(int(x) for x in a), tuple(int(x) for x in b)) for g, a, b in zip(geno, cn_p, cn_m)}
    cells = [g for g, n in alive.items() for _ in range(n)]
    children, root, leaf_of, _, n_of, _ = F4.contract_states(gchildren, groot, key, cells)
    parents, sizes = {}, {}
    for p, ks in children.items():
        for k in ks:
            if k in leaf_of and k.endswith("#s"):
                continue                                  # a clone's own cells are its size, not a leaf
            parents[k] = p
    for c, n in n_of.items():
        sizes[c] = n
    return _drop_structural_root(parents, sizes, root)


def suppress_unary(children, root):
    """``parents`` of the tree with every single-child internal node spliced out."""
    parents = {}

    def down(n, above):
        ks = children.get(n, [])
        if len(ks) == 1:
            down(ks[0], above)                            # splice n out
            return
        if above is not None:
            parents[n] = above
        for k in ks:
            down(k, n)

    down(root, None)
    return parents


def leaf_j1(children, root, leaf_size):
    """J1 of a leaf-labelled tree with leaf weights ``leaf_size`` and unary nodes suppressed."""
    parents = suppress_unary(children, root)
    return tree_balance_j1(parents, {leaf: float(leaf_size[leaf]) for leaf in leaf_size})


def _profile_counts(profiles, counts):
    """Sorted ``(profile, cells)`` pairs: the sample's clones, independent of their labels."""
    return sorted((tuple(map(tuple, profiles[c])), int(counts[c])) for c in counts)


def sampled_j1(run, task, out_dir):
    """J1 of the true and of MEDICC2's tree of the scoring run's sampled clones.

    The clone labels ``cn<k>`` are not stable between processes (``contract_states`` numbers clones in
    the order it walks a set of genotype ids), so the redrawn sample is matched to the saved one by its
    clones' profiles and cell counts, and MEDICC2's leaves are weighted by the saved counts under the
    saved labels, which are the ones MEDICC2 was given."""
    t, layer, cells = F4.sample_cells(run, task)
    children, root, leaf_of, profiles, n_of, _ = F4.cn_clone_tree(t, layer, cells)
    work = os.path.join(out_dir, run, task)
    saved = json.load(open(os.path.join(work, "rows.json")))["n_cells_per_clone"]
    inp = pd.read_csv(os.path.join(work, "medicc2_true", "clones.tsv"), sep="\t")
    inp = inp[inp.sample_id != F4.NORMAL]
    import fig4_chain as FC
    layout = F4._arm_layout(FC.segment_names(layer))
    pos = {(str(c), int(s)): i for i, (c, s, _) in enumerate(layout)}
    saved_prof = {}
    for sid, d in inp.groupby("sample_id"):
        a, b = [0] * len(layout), [0] * len(layout)
        for r in d.itertuples():
            i = pos[(str(r.chrom), int(r.start))]
            a[i], b[i] = int(r.cn_a), int(r.cn_b)
        saved_prof[sid] = (tuple(a), tuple(b))
    same = _profile_counts(profiles, n_of) == _profile_counts(saved_prof, saved)
    true_j1 = leaf_j1(children, root, {leaf: n_of[c] for leaf, c in leaf_of.items()})
    with open(os.path.join(work, "medicc2_true", "medicc2", "clones_final_tree.new")) as f:
        mch, mroot, mlen = F4.parse_newick(f.read())
    for p in list(mch):                                   # drop the normal leaf
        mch[p] = [k for k in mch[p] if k != F4.NORMAL]
    mch = F4.contract_zero(mch, mroot, mlen)
    mleaves = {n for ks in mch.values() for n in ks if n not in mch}
    med_j1 = leaf_j1(mch, mroot, {leaf: saved[leaf] for leaf in mleaves})
    return dict(sample_matches_scoring=same, sampled_clones=len(n_of), j1_true_sampled=true_j1,
                j1_medicc2_sampled=med_j1)


def one(args):
    run, task, out_dir = args
    t = REG.load(run, task)
    row = dict(run=run, tumour=task, **F4.design(task))
    for det, tag in ((0.0, "full"), (0.05, "det5")):
        m = mode_indices(t, detection=det)
        row.update({f"noble_n_{tag}": m["n"], f"noble_D_{tag}": m["D"], f"noble_clones_{tag}": m["n_clones"]})
        if det == 0.0:
            row["noble_J1"] = m["J1"]
    parents, sizes = cn_population_tree(t)
    row.update(cn_clones=len(set(parents) | set(parents.values()) | set(sizes)),
               cn_clones_with_cells=sum(1 for s in sizes.values() if s > 0),
               cn_D=inverse_simpson(sizes.values()), cn_J1=tree_balance_j1(parents, sizes))
    del t
    row.update(sampled_j1(run, task, out_dir))
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", help="comma-separated registry runs, e.g. R15,R16")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(F4.OUT, "evo_mode.csv"))
    a = ap.parse_args()
    todo = [(run, task, F4.OUT) for run in a.runs.split(",") for task in REG.tasks(run) if REG.grown(run, task)]
    print(f"{len(todo)} tumours", flush=True)
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            rows = list(ex.map(one, todo))
    else:
        rows = [one(x) for x in todo]
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("->", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
