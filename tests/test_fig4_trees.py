"""The copy-number tree scoring of Fig 4E (``validation/paper/fig4_trees.py``) on small hand-built trees.

These pin the two choices that decide what the figure measures (vault:
decision-cn-tree-leaves-and-contraction): the true tree's leaves are copy-number clones, and a method is not
charged for the splits it puts on zero-length branches. None needs a tumour, MEDICC2 or SISTEM.
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "validation", "paper"))
import fig4_trees as F  # noqa: E402

MEDICC2_TOY = "(((c3:2,(c1:0,c2:1)internal2:0)internal3:2,c4:1)internal1:0,diploid:0):0;"


def _leaves(children):
    return {n for ks in children.values() for n in ks if n not in children}


def test_newick_names_structure_and_lengths():
    ch, root, ln = F.parse_newick(MEDICC2_TOY)
    assert _leaves(ch) == {"c1", "c2", "c3", "c4", "diploid"}
    assert ch["internal2"] == ["c1", "c2"]
    assert ch[root] == ["internal1", "diploid"]
    assert ln["internal3"] == 2.0 and ln["internal2"] == 0.0 and ln["c2"] == 1.0


def test_zero_length_internal_branches_are_contracted_and_leaves_kept():
    ch, root, ln = F.parse_newick(MEDICC2_TOY)
    cc = F.contract_zero(ch, root, ln)
    assert _leaves(cc) == _leaves(ch)
    assert sorted(cc["internal3"]) == ["c1", "c2", "c3"]       # internal2 (length 0) folded in
    assert "internal1" not in cc                                # so was internal1


def test_normalized_rf_is_zero_on_itself_and_bounded_on_a_wrong_tree():
    ch, root, _ = F.parse_newick(MEDICC2_TOY)
    lm = {n: n for n in _leaves(ch)}
    same = F.normalized_rf(ch, root, lm, ch, root, lm)
    assert same["nrf"] == 0.0 and same["recall"] == 1.0
    bad, rb, _ = F.parse_newick("(((c3,c4)a,(c1,c2)b)c,diploid);")
    wrong = F.normalized_rf(bad, rb, {n: n for n in _leaves(bad)}, ch, root, lm)
    assert 0.0 < wrong["nrf"] <= 1.0 and wrong["recall"] < 1.0


def _toy_genealogy():
    """root -> g0 (diploid) -> g1 (gain A0); g1 -> g2 (SNV only), g3 (loss B1); g2 -> g4 (gain A1)."""
    children = {"R": ["g0"], "g0": ["g1"], "g1": ["g2", "g3"], "g2": ["g4"]}
    d = ((1, 1), (1, 1))
    key = {"g0": d, "g1": ((2, 1), (1, 1)), "g2": ((2, 1), (1, 1)), "g3": ((2, 1), (1, 0)),
           "g4": ((2, 2), (1, 1))}
    return children, key


def test_edges_without_a_copy_number_change_are_contracted():
    children, key = _toy_genealogy()
    cells = ["g2", "g2", "g3", "g4", "g1"]                      # g1 and g2 share a state: one clone
    ch, root, leaf_of, profiles, n_of, states = F.contract_states(children, "R", key, cells)
    assert len(profiles) == 3                                    # {g1,g2}, g3, g4
    assert sorted(n_of.values()) == [1, 1, 3]
    assert len(set(profiles.values())) == 3
    trunk = [c for c, s in profiles.items() if s == key["g1"]][0]
    assert trunk + "#s" in leaf_of                               # sampled and ancestral: a pseudo-leaf
    assert states[F.true_mrca(ch, root, leaf_of)] == key["g1"]


def test_neighbour_joining_on_true_distances_scores_zero_after_contraction():
    # a polytomy of four clones under one ancestor, plus an outgroup clade: NJ resolves the polytomy with
    # zero-length branches, which contraction removes, so the floor is 0
    ch = {"R": ["a", "x"], "a": ["l1", "l2", "l3", "l4"], "x": ["l5", "l6"]}
    lm = {n: n for n in ("l1", "l2", "l3", "l4", "l5", "l6")}
    leaves = list(lm)
    sc = F._score(F.nj_tree(F.tree_distances(ch, "R", leaves), leaves), ch, "R", lm)
    assert sc["nrf"] == pytest.approx(0.0) and sc["recall"] == 1.0
    assert sc["nrf_binary"] > 0.0                                # the binary tree is charged


def test_trunk_scores_count_allele_segment_changes():
    true = ((2, 1, 1), (1, 1, 0))                                # two changes from diploid
    assert F.trunk_scores(true, true) == dict(trunk_n=2, trunk_recall=1.0, trunk_precision=1.0)
    half = F.trunk_scores(true, ((2, 1, 1), (1, 3, 1)))
    assert half["trunk_recall"] == 0.5 and half["trunk_precision"] == 0.5


def test_arm_layout_puts_p_before_q_on_one_chromosome():
    lay = F._arm_layout(["1p", "1q", "13q", "seg0"])
    assert lay[0][0] == lay[1][0] == "chr1" and lay[0][1] < lay[1][1]
    assert lay[2][0] == "chr13" and lay[3][0] == "chr_seg0"
