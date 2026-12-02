"""When the final SISTEM population of the copy-number tree benchmark was swept (Fig 4E's SISTEM reference).

    <SISTEM env python> validation/paper/tools/sistem_sweeps.py [pop_root] [--out sweeps.csv]

Reads each grown population (``<pop_root>/<selected|neutral>/seed<k>/gs.pkl``, written by sistem_trees.sh)
and reports, for f in 0.5, 0.9 and 1.0, the birth generation of the most recently born clone whose
descendants make up at least a fraction f of the final population. A clone born late in the run that
holds most of the final cells is a late clonal sweep; with f = 1 it is the most recent common ancestor of
the survivors. Also reports the generation by which the population's mean fitness (sim.log) made half and
90% of its total rise. Runs in the SISTEM environment, which can unpickle the population.
"""
import argparse
import csv
import glob
import os
import pickle
import re

FRACTIONS = (0.5, 0.9, 1.0)


def fitness_curve(log):
    """(generation, mean fitness) pairs from SISTEM's growth log."""
    out, gen = [], None
    with open(log) as fh:
        for line in fh:
            m = re.match(r"Gen(\d+)", line)
            if m:
                gen = int(m.group(1))
            elif line.startswith("P\t") and gen is not None:
                out.append((gen, float(line.split("\t")[3])))
    return out


def sweeps(gs):
    """Birth generation of the latest-born clone holding at least each fraction of the final cells."""
    alive = [c for cs in gs.clones.values() for c in cs if c.popsize > 0]
    total = sum(c.popsize for c in alive)
    below = {}                                       # clone id -> cells descending from it
    born = {}
    for c in alive:
        n = c
        while n is not None:
            below[id(n)] = below.get(id(n), 0) + c.popsize
            born[id(n)] = n.birth_gen
            n = n.parent
    out = {}
    for f in FRACTIONS:
        gens = [born[k] for k, v in below.items() if v >= f * total - 1e-9]
        out[f] = max(gens)
    top = max(alive, key=lambda c: c.popsize)
    return out, total, len(alive), top.popsize / total, top.birth_gen


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("pop_root", nargs="?",
                    default=os.path.join(here, "..", "..", "..", "analysis_data", "cn-trees", "sistem", "_pop"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for pk in sorted(glob.glob(os.path.join(a.pop_root, "*", "seed*", "gs.pkl"))):
        d = os.path.dirname(pk)
        sel, seed = os.path.basename(os.path.dirname(d)), os.path.basename(d)
        with open(pk, "rb") as fh:
            gs = pickle.load(fh)
        sw, total, n_clones, top_frac, top_born = sweeps(gs)
        curve = fitness_curve(os.path.join(d, "sim.log"))
        curve = [(g, f) for g, f in curve if g >= 1]     # generation 0 is logged with fitness 0
        f0, f1 = curve[0][1], curve[-1][1]
        rise = [next((g for g, f in curve if f - f0 >= q * (f1 - f0)), None) if f1 > f0 else None
                for q in (0.5, 0.9)]
        rows.append(dict(selection=sel, seed=seed, t_max=gs.gen, cells=total, clones=n_clones,
                         born_50pct=sw[0.5], born_90pct=sw[0.9], mrca_born=sw[1.0],
                         largest_clone_frac=round(top_frac, 3), largest_clone_born=top_born,
                         mean_fitness_start=round(f0, 3), mean_fitness_end=round(f1, 3),
                         fitness_half_rise_gen=rise[0], fitness_90pct_rise_gen=rise[1]))
    out = a.out or os.path.join(a.pop_root, "..", "sweeps.csv")
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print("->", os.path.abspath(out))


if __name__ == "__main__":
    main()
