"""When the final cancer population of an iscc tumour was swept: the counterpart of sistem_sweeps.py.

    python validation/paper/tools/iscc_sweeps.py R15,R16 [--out sweeps.csv]

For each grown tumour of the runs, and for f in 0.5, 0.9 and 1.0, the birth time of the most recently born
cancer genotype whose descendants make up at least a fraction f of the final cancer cells, in generations
and as a fraction of the run's length (with f = 1 it is the most recent common ancestor of the survivors).
The same measures as sistem_sweeps.py, on the whole population rather than the sampled cells, so the two
simulators can be put side by side. Needs tau-leaping tumours, the only engine that records birth times.
"""
import argparse
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import registry as REG  # noqa: E402

FRACTIONS = (0.5, 0.9, 1.0)


def sweeps(t):
    births = t.genotype_births()
    parent, born = births["parent"].to_dict(), births["birth_time"].to_dict()
    alive = {g: n for g, n in t.genotypes_counts.items() if g in born and n > 0}
    total = sum(alive.values())
    below = {}
    for g, n in alive.items():
        while g is not None and not pd.isna(g):
            below[g] = below.get(g, 0) + n
            g = parent.get(g)
    out = {f: max(born[g] for g, v in below.items() if v >= f * total - 1e-9) for f in FRACTIONS}
    top = max(alive, key=alive.get)
    return out, total, len(alive), alive[top] / total, born[top]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", help="comma-separated registry runs, e.g. R15,R16")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "..", "analysis_data", "cn-trees",
                                                  "iscc_sweeps.csv"))
    a = ap.parse_args()
    rows = []
    for run in a.runs.split(","):
        for task in REG.tasks(run):
            if not REG.grown(run, task):
                continue
            t = REG.load(run, task)
            sw, total, n, top_frac, top_born = sweeps(t)
            arch, sel, seed = task.split("_")
            T = float(t.time)
            rows.append(dict(run=run, arch=arch, selection=sel, seed=seed, t_end=round(T, 1), cells=total,
                             genotypes=n, mrca_born=round(sw[1.0], 1), born_90pct=round(sw[0.9], 1),
                             born_50pct=round(sw[0.5], 1), mrca_frac=round(sw[1.0] / T, 3),
                             born_90pct_frac=round(sw[0.9] / T, 3), born_50pct_frac=round(sw[0.5] / T, 3),
                             largest_frac=round(top_frac, 3), largest_born_frac=round(top_born / T, 3)))
            print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("->", os.path.abspath(a.out))


if __name__ == "__main__":
    main()
