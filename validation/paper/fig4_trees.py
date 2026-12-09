"""Figure 4E: copy-number trees against the true genealogy (vault: exp-paper1-cn-trees-architecture).

For each tumour of registry run R15 (tissue architecture x selection on the chromosome-arm genome) this
samples cancer cells from the same dissociated half that Fig 4's scDNA and scRNA read, builds the true
tree of their copy-number clones, runs copy-number tree methods on the clones' profiles and scores each
reconstruction against the truth. ``collect`` writes ``trees.csv``, the file ``fig4_benchmark.py`` draws
panel (e) from (one row per tumour, method and input, with ``nrf``).

The leaves are copy-number clones, not genotypes. A genotype differs from its parent by one mutating
division, which often changes no copy number (an SNV), so many sampled genotypes are copy-number
identical to their parent and no copy-number method could place them. The true tree is therefore the
genotype genealogy with every edge that carries no copy-number change contracted: each leaf is a
distinct allele-specific copy-number state carried by at least one sampled cell, and a perfect method
scores 0. Distinct lineages that reach the same state (homoplasy) stay distinct leaves and are counted
in ``n_dup_profiles``.

Scores (vault: decision-rf-normalisation-and-floor):
  ``nrf``        Robinson-Foulds over the shared leaves, normalised by |splits(A)| + |splits(B)|, in [0, 1];
  ``recall``     share of the truth's splits that the method recovers;
  ``nrf_floor``  what neighbour joining scores given the TRUE tree distances, the reference the method
                 is read against (a reference, not a bound);
  ``trunk_recall`` / ``trunk_precision`` (MEDICC2 only) the allele-segment changes of the true most
                 recent common ancestor of the sampled clones that MEDICC2's inferred ancestor carries.

Methods: ``MEDICC2`` (allele-specific, the ``medicc2`` conda env, ``$ISCC_MEDICC2``) and ``NJ``,
neighbour joining on the L1 distance between allele-specific profiles, a method-free baseline, and
``DICE-star`` / ``DICE-bar`` (Weiner and Bansal 2025: root and breakpoint-root distances, balanced minimum
evolution in fastme; ``$ISCC_DICE`` names DICE's ``core/dice.py``, ``$ISCC_FASTME`` the fastme binary), given
the same profiles and diploid normal as MEDICC2. A run with some of the methods keeps the saved rows of the
others when the sample is the same, so a method can be added without rerunning the rest.
Inputs: ``true`` (the clones' true profiles). The called input (scDNA, HMMcopy) is not wired yet.

    python validation/paper/fig4_trees.py run R15 confined_selected_seed1 [--n-cells 300] [--methods MEDICC2,NJ]
    python validation/paper/fig4_trees.py run R15 all [--jobs 3]
    python validation/paper/fig4_trees.py collect          # -> <out>/trees.csv

``$FIG4_TREES`` names trees.csv as fig4_benchmark.py reads it; its directory is the output directory.
Without it, output goes to ``analysis_data/cn-trees`` in the repository (git-ignored).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = os.path.dirname(os.path.dirname(HERE))
TREES = os.environ.get("FIG4_TREES") or os.path.join(REPO, "analysis_data", "cn-trees", "trees.csv")
OUT = os.path.dirname(TREES)
MEDICC2 = os.environ.get("ISCC_MEDICC2") or shutil.which("medicc2") or "/opt/anaconda3/envs/medicc2/bin/medicc2"
DICE = os.environ.get("ISCC_DICE")                       # path to DICE's core/dice.py (github.com/samsonweiner/DICE)
DICE_PY = os.environ.get("ISCC_DICE_PY") or sys.executable
FASTME = os.environ.get("ISCC_FASTME") or shutil.which("fastme") or "fastme"
N_CELLS = 300
METHODS = ("MEDICC2", "NJ")
MIN_SPLITS = 5                      # below this many true splits a tree distance says little; flagged in collect
ROOT = "__root__"
NORMAL = "diploid"


# ---------------------------------------------------------------------------------------------------
# the sample and the true copy-number clone tree
# ---------------------------------------------------------------------------------------------------
def sample_cells(run, task, n_cells=N_CELLS, seed=0):
    """The tumour, its human-gene layer and the genotype of ``n_cells`` cancer cells drawn without
    replacement from the dissociated half, cut as Fig 4 cuts it (``fig4_chain.sample`` without the
    section, which the trees do not read)."""
    import fig4_chain as FC
    import realistic_regime as RR
    import regime as RG
    import registry as REG
    from iscc.data.human import HumanGenomeLayer
    t = REG.load(run, task)
    layer = HumanGenomeLayer(t, allow_linear=t.genome_params.get("arms") is None)
    dis = RR.resect(t).dissociate(max_cells=RG.T["max_cells"])
    gids = FC._gids(dis)
    tum = np.flatnonzero(layer.is_tumour(gids, t))
    rng = np.random.default_rng(seed)
    pick = rng.choice(tum, size=min(n_cells, tum.size), replace=False)
    return t, layer, [str(g) for g in gids[pick]]


def cn_clone_tree(t, layer, cell_gids):
    """The true tree of the sampled cells' copy-number clones.

    Returns ``(children, root, leaf_of, profiles, n_cells, states)``: ``children`` maps a node to its
    children, ``leaf_of`` maps each leaf node to its clone label, ``profiles`` maps a sampled clone label
    to its ``(cn_p, cn_m)`` tuples over the segments, ``n_cells`` the sampled cells it holds, and
    ``states`` the same tuples for every clone on the tree, ancestors included. A clone that is
    also an ancestor of another sampled clone gets a pseudo-leaf ``"<clone>#s"``."""
    from iscc.integrations.multiregion import clone_lineage_tree
    present = sorted(set(cell_gids))
    gchildren, groot, _ = clone_lineage_tree(t, present_clones=present)
    nodes = (set(gchildren) | {k for ks in gchildren.values() for k in ks}) - {groot}
    geno = sorted(n for n in nodes if not str(n).endswith("#s"))
    cn_p, cn_m = layer.homolog_cn(geno, t)
    key = {g: (tuple(int(x) for x in a), tuple(int(x) for x in b)) for g, a, b in zip(geno, cn_p, cn_m)}
    return contract_states(gchildren, groot, key, cell_gids)


def contract_states(gchildren, groot, key, cell_nodes, skip=lambda n: str(n).endswith("#s")):
    """Contract a node genealogy to its copy-number clones (shared by iscc and SISTEM).

    ``gchildren``/``groot`` are the genealogy, ``key`` maps every node below the root to its
    allele-specific state ``(cn_a, cn_b)``, and ``cell_nodes`` lists the node of each sampled cell (a cell
    per entry, so a node may repeat). Edges whose two ends share a state are contracted; returns what
    :func:`cn_clone_tree` returns."""
    clone_of, clone_key, clone_parent = {}, {}, {}
    stack = [(g, None) for g in gchildren.get(groot, [])]
    while stack:                                          # parents are labelled before their children
        g, pc = stack.pop()
        if skip(g):
            continue
        if pc is not None and clone_key[pc] == key[g]:
            c = pc                                        # no copy-number change on this edge: contract it
        else:
            c = f"cn{len(clone_key)}"
            clone_key[c], clone_parent[c] = key[g], pc
        clone_of[g] = c
        stack.extend((k, c) for k in gchildren.get(g, []))

    counts = pd.Series([clone_of[g] for g in cell_nodes]).value_counts()
    sampled = sorted(counts.index, key=lambda c: int(c[2:]))
    keep = set()
    for c in sampled:
        while c is not None and c not in keep:
            keep.add(c)
            c = clone_parent[c]
    children = {ROOT: []}
    for c in sorted(keep, key=lambda c: int(c[2:])):
        pc = clone_parent[c]
        children.setdefault(ROOT if pc is None else pc, []).append(c)
    leaf_of = {}
    for c in sampled:
        if children.get(c):
            children[c] = children[c] + [c + "#s"]
            leaf_of[c + "#s"] = c
        else:
            leaf_of[c] = c
    profiles = {c: clone_key[c] for c in sampled}
    states = {c: clone_key[c] for c in keep}             # every clone on the tree, sampled or ancestral
    return children, ROOT, leaf_of, profiles, {c: int(counts[c]) for c in sampled}, states


def true_mrca(children, root, leaf_of):
    """The deepest node above every sampled clone: descend from the root while one child holds them all."""
    n = root
    while True:
        kids = children.get(n, [])
        if len(kids) != 1 or kids[0] in leaf_of:
            return n
        n = kids[0]


# ---------------------------------------------------------------------------------------------------
# scoring (vault: decision-rf-normalisation-and-floor)
# ---------------------------------------------------------------------------------------------------
def normalized_rf(ca, ra, la, cb, rb, lb):
    """Robinson-Foulds of A against the truth B on their shared leaves, normalised by
    |splits(A)| + |splits(B)| so it lies in [0, 1] under polytomies (the textbook 2(n-3) does not);
    ``None`` below four shared leaves, where it is undefined."""
    from iscc.integrations.multiregion import robinson_foulds
    r = robinson_foulds(ca, ra, la, cb, rb, lb)
    if r["n_shared"] < 4:
        return None
    den = r["n_a"] + r["n_b"]
    return dict(nrf=float(r["rf"] / den) if den else 0.0, recall=float(r["recall"]),
                n_splits_method=int(r["n_a"]), n_splits_true=int(r["n_b"]), n_shared=int(r["n_shared"]))


def nj_tree(D, labels):
    """Neighbour joining on ``D``, as ``(children, root, leaf_of, length)``; splits are unrooted, so the
    root is any internal node. ``length`` maps a node to the length of the branch above it."""
    from iscc.integrations.multiregion import neighbor_joining, root_children
    n = len(labels)
    adj = neighbor_joining(np.asarray(D, float))
    children = root_children(adj, n)
    length = {k: float(adj[p][k]) for p, ks in children.items() for k in ks}
    return children, n, {i: labels[i] for i in range(n)}, length


def contract_zero(children, root, length, tol=1e-9):
    """The tree with every internal branch of length <= ``tol`` contracted into its parent.

    A fully resolved method tree invents a split wherever the truth has a polytomy; where the method
    itself puts no change on the branch (MEDICC2: no event; NJ: zero length) that split is arbitrary, and
    contracting it stops the score from charging the method for resolution it never claimed. Leaves are
    kept whatever their branch length."""
    out = {}

    def kids_of(n):
        ks = []
        for k in children.get(n, []):
            if k in children and (length.get(k) is not None and length[k] <= tol):
                ks.extend(kids_of(k))                     # splice the zero-length child's children in
            else:
                ks.append(k)
        return ks

    todo = [root]
    while todo:
        n = todo.pop()
        ks = kids_of(n)
        if ks:
            out[n] = ks
            todo.extend(k for k in ks if k in children)
    return out


def tree_distances(children, root, leaves):
    """Edge-count distance between the given leaves of a rooted tree."""
    adj = {}
    for p, ks in children.items():
        for k in ks:
            adj.setdefault(p, []).append(k)
            adj.setdefault(k, []).append(p)
    D = np.zeros((len(leaves), len(leaves)))
    for i, a in enumerate(leaves):
        dist, todo = {a: 0}, [a]
        while todo:
            u = todo.pop()
            for v in adj.get(u, []):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    todo.append(v)
        D[i] = [dist[b] for b in leaves]
    return D


def l1_matrix(profiles, labels):
    X = np.array([np.concatenate([profiles[c][0], profiles[c][1]]) for c in labels], float)
    return np.abs(X[:, None, :] - X[None, :, :]).sum(-1)


# ---------------------------------------------------------------------------------------------------
# MEDICC2
# ---------------------------------------------------------------------------------------------------
def _arm_layout(segs):
    """Chromosome and coordinates of each growth segment for MEDICC2, which never lets an event cross a
    chromosome: an arm ``"1p"`` is on ``chr1``, p before q; a plain segment is its own chromosome."""
    rows = []
    for s in segs:
        if s[:-1].isdigit() and s[-1] in "pq":
            rows.append((f"chr{s[:-1]}", 0 if s[-1] == "p" else 1))
        else:
            rows.append((f"chr_{s}", 0))
    return [(c, k * 1_000_000 + 1, (k + 1) * 1_000_000) for c, k in rows]


def write_medicc2_input(profiles, layout, path):
    """MEDICC2's TSV: one row per clone and position, ``layout`` giving ``(chrom, start, end)`` of each."""
    lay, n = layout, len(layout)
    recs = []
    for c, (p, m) in list(profiles.items()) + [(NORMAL, ((1,) * n, (1,) * n))]:
        for (chrom, start, end), a, b in zip(lay, p, m):
            recs.append((c, chrom, start, end, int(a), int(b)))
    df = pd.DataFrame(recs, columns=["sample_id", "chrom", "start", "end", "cn_a", "cn_b"])
    df.sort_values(["sample_id", "chrom", "start"]).to_csv(path, sep="\t", index=False)


def parse_newick(text):
    """``(children, root, length)`` of a Newick string: ``length`` maps a node to the length of the branch
    above it (``None`` where the string gives none); unnamed internal nodes get ``"_n<k>"``."""
    s = text.strip().rstrip(";")
    children, length, pos, k = {}, {}, 0, [0]

    def name_at(i):
        j = i
        while j < len(s) and s[j] not in ",();":          # read through ":<length>", split it off below
            j += 1
        nm, _, ln = s[i:j].partition(":")
        return nm.strip(), (float(ln) if ln.strip() else None), j

    def node(i):
        kids = []
        if s[i] == "(":
            i += 1
            while True:
                kid, i = node(i)
                kids.append(kid)
                if s[i] == ",":
                    i += 1
                    continue
                i += 1                                    # ")"
                break
        nm, ln, i = name_at(i)
        if not nm:
            nm = f"_n{k[0]}"
            k[0] += 1
        if kids:
            children[nm] = kids
        length[nm] = ln
        return nm, i

    root, _ = node(pos)
    return children, root, length


def run_medicc2(profiles, layout, work, cores=1):
    """MEDICC2 on the clones' allele-specific profiles with a diploid normal. Returns the tree as
    ``(children, root, leaf_of, length)``, its branch lengths in events, and MEDICC2's inferred profiles of
    every node (leaves and ancestors)."""
    os.makedirs(work, exist_ok=True)
    inp = os.path.join(work, "clones.tsv")
    write_medicc2_input(profiles, layout, inp)
    out = os.path.join(work, "medicc2")
    log = open(os.path.join(work, "medicc2.log"), "w")
    rc = subprocess.run([MEDICC2, inp, out, "--normal-name", NORMAL, "--plot", "none", "--no-plot-tree",
                         "-j", str(cores)], stdout=log, stderr=subprocess.STDOUT).returncode
    log.close()
    if rc != 0:
        raise RuntimeError(f"MEDICC2 failed (exit {rc}); see {log.name}")
    with open(os.path.join(out, "clones_final_tree.new")) as f:
        children, root, length = parse_newick(f.read())
    leaves = {n for ks in children.values() for n in ks if n not in children}
    prof = pd.read_csv(os.path.join(out, "clones_final_cn_profiles.tsv"), sep="\t")
    return (children, root, {n: n for n in leaves}, length), prof


def run_dice(profiles, layout, work, breakpoint=False, seed=0):
    """DICE (Weiner and Bansal 2025) on the clones' allele-specific profiles and a diploid normal, the
    same input MEDICC2 gets: DICE-star (root distance) or, with ``breakpoint``, DICE-bar (breakpoint root
    distance), each with balanced minimum evolution in fastme. Returns the tree as
    ``(children, root, leaf_of, length)``."""
    if not DICE:
        raise RuntimeError("set $ISCC_DICE to DICE's core/dice.py")
    os.makedirs(work, exist_ok=True)
    n = len(layout)
    inp = os.path.join(work, "profiles.tsv")
    recs = [(c, chrom, start, end, f"{int(a)},{int(b)}")
            for c, (p, m) in list(profiles.items()) + [(NORMAL, ((1,) * n, (1,) * n))]
            for (chrom, start, end), a, b in zip(layout, p, m)]
    pd.DataFrame(recs, columns=["CELL", "chrom", "start", "end", "CN states"]).to_csv(inp, sep="\t", index=False)
    prefix = "bar" if breakpoint else "star"
    cmd = [DICE_PY, DICE, "-i", inp, "-o", work, "-p", prefix, "-m", "balME", "-f", FASTME, "-z", str(seed)]
    with open(os.path.join(work, "dice.log"), "w") as log:
        rc = subprocess.run(cmd + (["-b"] if breakpoint else []), stdout=log, stderr=subprocess.STDOUT).returncode
    tree = os.path.join(work, f"{prefix}_tree.nwk")
    if rc != 0 or not os.path.exists(tree):
        raise RuntimeError(f"DICE failed (exit {rc}); see {os.path.join(work, 'dice.log')}")
    with open(tree) as f:
        children, root, length = parse_newick(f.read())
    leaves = {n for ks in children.values() for n in ks if n not in children}
    return children, root, {x: x for x in leaves}, length


def medicc2_trunk(children, root, prof, layout):
    """MEDICC2's inferred profile of the most recent common ancestor of the tumour clones (the node
    joined to the diploid normal), as ``(cn_p, cn_m)`` over the positions of ``layout``."""
    parent = {k: p for p, ks in children.items() for k in ks}
    node = parent[NORMAL]
    if node == root:                                       # the normal hangs off the root: take its sibling
        sib = [k for k in children[root] if k != NORMAL]
        node = sib[0] if len(sib) == 1 else root
    rows = prof[prof["sample_id"] == node]
    idx = {(r.chrom, int(r.start)): (int(r.cn_a), int(r.cn_b)) for r in rows.itertuples()}
    ab = [idx.get((c, s), (1, 1)) for c, s, _ in layout]
    return tuple(a for a, _ in ab), tuple(b for _, b in ab)


def trunk_scores(true_trunk, inferred):
    """Recall and precision of the allele-segment changes from diploid carried by the true trunk."""
    def changes(pm):
        return {(h, s, v) for h, prof in enumerate(pm) for s, v in enumerate(prof) if v != 1}
    t, i = changes(true_trunk), changes(inferred)
    return dict(trunk_n=len(t), trunk_recall=(len(t & i) / len(t)) if t else None,
                trunk_precision=(len(t & i) / len(i)) if i else None)


def _score(tree, children, root, leaf_of):
    """``nrf`` and ``recall`` of a method tree with its zero-length branches contracted, and
    ``nrf_binary`` / ``recall_binary`` of the tree as the method returned it."""
    mc, mr, ml, mlen = tree
    raw = normalized_rf(mc, mr, ml, children, root, leaf_of)
    sc = normalized_rf(contract_zero(mc, mr, mlen), mr, ml, children, root, leaf_of)
    if sc is None:
        return None
    return dict(sc, nrf_binary=raw["nrf"], recall_binary=raw["recall"],
                n_splits_binary=raw["n_splits_method"])


# ---------------------------------------------------------------------------------------------------
# one tumour
# ---------------------------------------------------------------------------------------------------
def design(task):
    arch, selection, seed = task.split("_")
    return dict(arch=arch, selection=selection, seed=int(seed.replace("seed", "")))


def run_task(run, task, n_cells=N_CELLS, methods=METHODS, seed=0, cores=1):
    """One iscc tumour of ``run``: sample, build the true copy-number clone tree, score the methods."""
    import fig4_chain as FC
    t, layer, cells = sample_cells(run, task, n_cells, seed)
    layout = _arm_layout(FC.segment_names(layer))
    tree = cn_clone_tree(t, layer, cells)
    meta = dict(simulator="iscc", run=run, tumour=task, **design(task), input="true", n_cells=len(cells))
    return score_tree(tree, layout, meta, os.path.join(OUT, run, task), methods, cores)


def score_tree(tree, layout, meta, out, methods=METHODS, cores=1):
    """Score each method on one true copy-number clone tree; writes ``<out>/rows.json``.

    ``tree`` is what :func:`contract_states` returns, ``layout`` the ``(chrom, start, end)`` of each
    profile position, ``meta`` the columns every row carries."""
    wall = time.time()
    os.makedirs(out, exist_ok=True)
    children, root, leaf_of, profiles, n_of, states = tree
    n = len(layout)
    labels = sorted(profiles, key=lambda c: int(c[2:]))
    trunk_node = true_mrca(children, root, leaf_of)
    true_trunk = states.get(trunk_node, ((1,) * n, (1,) * n))
    leaves = list(leaf_of)
    floor = _score(nj_tree(tree_distances(children, root, leaves), [leaf_of[x] for x in leaves]),
                   children, root, leaf_of)
    base = dict(meta, n_leaves=len(labels), n_positions=n,
                n_dup_profiles=len(labels) - len(set(profiles.values())),
                n_splits_true=None if floor is None else floor["n_splits_true"],
                nrf_floor=None if floor is None else floor["nrf"],
                recall_floor=None if floor is None else floor["recall"])
    rows = []
    for m in methods:
        t0 = time.time()
        row = dict(base, method=m)
        try:
            if m == "NJ":
                mtree = nj_tree(l1_matrix(profiles, labels), labels)
            elif m == "MEDICC2":
                mtree, prof = run_medicc2(profiles, layout, os.path.join(out, "medicc2_true"), cores=cores)
                row.update(trunk_scores(true_trunk, medicc2_trunk(mtree[0], mtree[1], prof, layout)))
            elif m in ("DICE-star", "DICE-bar"):
                mtree = run_dice(profiles, layout, os.path.join(out, m.lower() + "_true"),
                                 breakpoint=m == "DICE-bar")
            else:
                raise ValueError(f"unknown method {m}")
            row.update(_score(mtree, children, root, leaf_of) or {})
        except Exception as e:                            # a failed method is a row with its error, not a crash
            row["error"] = f"{type(e).__name__}: {e}"
        row["wall_s"] = round(time.time() - t0, 1)
        rows.append(row)
        print(f"{meta.get('simulator')}/{meta.get('tumour')} {m}: " + json.dumps(
            {k: row.get(k) for k in ("nrf", "recall", "nrf_floor", "trunk_recall", "n_leaves", "wall_s", "error")}),
            flush=True)
    path = os.path.join(out, "rows.json")
    kept = []
    if os.path.exists(path):                              # keep the rows of methods not rerun here, when
        old = json.load(open(path))                       # they were scored on the same sample
        same = sorted(old.get("n_cells_per_clone", {}).values()) == sorted(n_of.values())
        kept = [r for r in old["rows"] if r.get("method") not in methods] if same else []
    with open(path, "w") as f:
        json.dump(dict(rows=kept + rows, n_cells_per_clone=n_of, wall_s=round(time.time() - wall, 1)), f, indent=1)
    return rows


# ---------------------------------------------------------------------------------------------------
# SISTEM, the well-mixed reference (Weiner et al. 2025), through the same contraction and scoring
# ---------------------------------------------------------------------------------------------------
def _chrom_key(c):
    c = str(c).replace("chr", "")
    return (0, int(c)) if c.isdigit() else (1, c)


def sistem_profiles(sim_dir):
    """Allele-specific copy number of every node of a SISTEM sample (cells from ``observed_CNPs.tsv``,
    ancestors from ``ancestral_CNPs.tsv``) as two ``nodes x bins`` frames, and the bins' layout."""
    prof = pd.concat([pd.read_csv(os.path.join(sim_dir, f), sep="\t")
                      for f in ("observed_CNPs.tsv", "ancestral_CNPs.tsv")], ignore_index=True)
    prof.columns = ["node", "chrom", "start", "end", "hap", "total"]
    prof = prof.drop_duplicates(["node", "chrom", "start"])
    hap = prof["hap"].astype(str).str.split(",", expand=True).astype(int)
    prof["a"], prof["b"] = hap[0], hap[1]
    bins = prof[["chrom", "start", "end"]].drop_duplicates()
    bins = bins.iloc[sorted(range(len(bins)), key=lambda i: (_chrom_key(bins.chrom.iat[i]), bins.start.iat[i]))]
    cols = pd.MultiIndex.from_frame(bins[["chrom", "start"]])
    A = prof.pivot(index="node", columns=["chrom", "start"], values="a").reindex(columns=cols)
    B = prof.pivot(index="node", columns=["chrom", "start"], values="b").reindex(columns=cols)
    return A, B, [(c, int(st), int(e)) for c, st, e in bins.itertuples(index=False)]


def to_arms(A, B, layout):
    """Bins to iscc's 39 autosomal arms (GRCh38 boundaries, ``reference/grch38_arms.tsv``): each bin goes
    to the arm holding its midpoint, and an arm's copy number per allele is the median over its bins.
    SISTEM's bins are on hg19; at 5 Mb the centromere shift between builds moves at most about one bin
    per chromosome. Bins on no modelled arm (acrocentric short arms, centromeres) are dropped."""
    from iscc.data.human import load_reference
    arms = load_reference().arms
    cols, lay = [], []
    for r in arms.itertuples(index=False):
        idx = [i for i, (c, st, e) in enumerate(layout)
               if str(c).replace("chr", "") == str(r.chrom).replace("chr", "") and r.start <= (st + e) / 2 < r.end]
        if idx:
            cols.append(idx)
            lay.append(r.arm)
    med = lambda X: pd.DataFrame({k: np.rint(np.median(X.iloc[:, ix].to_numpy(), axis=1)).astype(int)
                                  for k, ix in zip(lay, cols)}, index=X.index)
    return med(A), med(B), _arm_layout(lay)


def sistem_tree(sim_dir, resolution="native"):
    """SISTEM's true per-cell tree (``cell_tree.nwk``, rooted on the diploid normal) contracted to its
    copy-number clones, at SISTEM's own bins (``native``) or on iscc's 39 arms (``arm``)."""
    with open(os.path.join(sim_dir, "cell_tree.nwk")) as f:
        children, root, _ = parse_newick(f.read())
    A, B, layout = sistem_profiles(sim_dir)
    if resolution == "arm":
        A, B, layout = to_arms(A, B, layout)
    key = {n: (tuple(int(x) for x in A.loc[n]), tuple(int(x) for x in B.loc[n])) for n in A.index}
    cells = [n for ks in children.values() for n in ks if n not in children and n != NORMAL]
    tree = contract_states(children, root, key, cells, skip=lambda n: n == NORMAL)
    return tree, layout, len(cells)


def run_sistem(sim_dir, label, resolution="native", methods=METHODS, cores=1):
    """One SISTEM sample: ``label`` is ``<selection>_seed<k>`` (selected or neutral)."""
    selection, seed = label.rsplit("_seed", 1)
    tree, layout, n = sistem_tree(sim_dir, resolution)
    meta = dict(simulator="SISTEM", run=f"SISTEM_{resolution}", tumour=label, arch="well-mixed",
                selection=selection, seed=int(seed), input="true", n_cells=n, resolution=resolution)
    return score_tree(tree, layout, meta, os.path.join(OUT, f"SISTEM_{resolution}", label), methods, cores)


# ---------------------------------------------------------------------------------------------------
def collect():
    rows = []
    for run in sorted(os.listdir(OUT)) if os.path.isdir(OUT) else []:
        d = os.path.join(OUT, run)
        if not os.path.isdir(d):
            continue
        for task in sorted(os.listdir(d)):
            p = os.path.join(d, task, "rows.json")
            if os.path.exists(p):
                rows += json.load(open(p))["rows"]
    df = pd.DataFrame(rows)
    df.to_csv(TREES, index=False)
    print(f"{len(df)} rows from {df.tumour.nunique() if len(df) else 0} tumours -> {TREES}")
    if len(df) and "nrf" in df:
        if "resolution" in df:
            df["resolution"] = df["resolution"].fillna("arm")      # iscc's R15 genome is the 39 arms
        keys = [k for k in ("simulator", "resolution", "arch", "selection", "method", "input") if k in df]
        cols = [c for c in ("nrf", "recall", "nrf_binary", "trunk_recall", "n_leaves", "n_splits_true") if c in df]
        print(df.groupby(keys)[cols].agg(["mean", "std"]).round(3).to_string())
        thin = df[df["n_splits_true"].fillna(0) < MIN_SPLITS][["simulator", "tumour", "method", "n_splits_true"]]
        if len(thin):
            print(f"\n{len(thin)} rows on a true tree with fewer than {MIN_SPLITS} splits (nrf is not informative):")
            print(thin.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("run")
    r.add_argument("task", help="a task of the run, or 'all'")
    r.add_argument("--n-cells", type=int, default=N_CELLS)
    r.add_argument("--methods", default=",".join(METHODS))
    r.add_argument("--seed", type=int, default=0, help="the seed of the cell draw")
    r.add_argument("--cores", type=int, default=1)
    r.add_argument("--jobs", type=int, default=1)
    r2 = sub.add_parser("sistem", help="score one SISTEM sample directory (simulate_sistem_arm.py --stage sample)")
    r2.add_argument("sim_dir")
    r2.add_argument("label", help="<selected|neutral>_seed<k>")
    r2.add_argument("--resolution", choices=("native", "arm"), default="native")
    r2.add_argument("--methods", default=",".join(METHODS))
    r2.add_argument("--cores", type=int, default=1)
    sub.add_parser("collect")
    a = ap.parse_args()
    if a.cmd == "collect":
        return collect()
    if a.cmd == "sistem":
        run_sistem(a.sim_dir, a.label, a.resolution, [m for m in a.methods.split(",") if m], a.cores)
        return
    methods = [m for m in a.methods.split(",") if m]
    if a.task != "all":
        run_task(a.run, a.task, a.n_cells, methods, a.seed, a.cores)
        return
    import registry as REG
    tasks = [t for t, _ in REG.RUNS[a.run] if os.path.exists(REG.task_path(a.run, t))]
    if a.jobs <= 1:
        for task in tasks:
            run_task(a.run, task, a.n_cells, methods, a.seed, a.cores)
        return
    procs, todo = [], list(tasks)
    while todo or procs:
        while todo and len(procs) < a.jobs:
            task = todo.pop(0)
            procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "run", a.run, task,
                                           "--n-cells", str(a.n_cells), "--methods", a.methods,
                                           "--seed", str(a.seed), "--cores", str(a.cores)]))
        procs = [p for p in procs if p.poll() is None]
        time.sleep(2)


if __name__ == "__main__":
    main()
