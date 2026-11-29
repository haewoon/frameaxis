"""How stable are the top-two intensity microframes of each cell? (#39)

The README figure shows, for each aspect × sentiment cell, the two axes with the largest `diff_a_b`
among those with q <= 0.05. The significance test does not order axes, so this script resamples the
sentences of each cell with replacement (B = 1,000, seed 2021), recomputes the cell mean minus the
null mean on the significant axes, and records how often each axis lands in the top two, together
with a 95% percentile interval for its `diff_a_b`. The null mean is held at its reference value.

Reads the per-sentence intensity table from notebook 1 and the reference tables, and writes
reference/semeval14/second_moment/top_two_stability.tsv. The table must reproduce the reference
`cell_means.tsv`; otherwise the script stops.

Usage (from the repository root, with the `examples` extra installed):

    python scripts/top_two_stability.py
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = os.path.join(ROOT, "examples", "big_table_by_second_moment_with_corpus_mean.tsv")
OUT = os.path.join(ROOT, "reference", "semeval14", "second_moment")
B = 1000
SEED = 2021
ALPHA = 0.05


def top_two_shares(rows, null_mean, n_boot=B, seed=SEED):
    """Bootstrap the top two axes of mean(rows) - null_mean.

    rows: sentences x axes; null_mean: one value per axis. Returns the share of resamples in which
    each axis is among the top two, the share in which the top-two set equals the observed one, and
    the 2.5th and 97.5th percentiles of each axis's difference.
    """
    rows = np.asarray(rows, dtype=float)
    null_mean = np.asarray(null_mean, dtype=float)
    observed_top = set(np.argsort(-(rows.mean(axis=0) - null_mean))[:2])
    rng = np.random.default_rng(seed)
    hits = np.zeros(rows.shape[1])
    same = 0
    diffs = np.empty((n_boot, rows.shape[1]))
    for b in range(n_boot):
        diffs[b] = rows[rng.integers(0, len(rows), len(rows))].mean(axis=0) - null_mean
        top = np.argsort(-diffs[b])[:2]
        hits[top] += 1
        same += set(top) == observed_top
    low, high = np.percentile(diffs, [2.5, 97.5], axis=0)
    return hits / n_boot, same / n_boot, low, high


def main():
    import pandas as pd

    if not os.path.exists(TABLE):
        sys.exit("Missing {}; run notebook 1 first.".format(TABLE))
    df = pd.read_csv(TABLE, sep="\t").dropna()
    cell_means = pd.read_csv(os.path.join(OUT, "cell_means.tsv"), sep="\t", index_col=["aspect", "sentiment"])
    out = []
    for (aspect, sentiment), cell in df.groupby(["aspect", "sentiment"]):
        path = os.path.join(OUT, "significant_axes_{}_{}.tsv".format(aspect.replace("/", "-"), sentiment))
        if not os.path.exists(path):  # notebook 2 tests only positive and negative cells
            continue
        tests = pd.read_csv(path, sep="\t")
        tests = tests.query("q <= @ALPHA").sort_values("diff_a_b", ascending=False).reset_index(drop=True)
        axes = list(tests["axis"])
        rows = cell[axes].to_numpy(float)
        reference = cell_means.loc[(aspect, sentiment), axes].to_numpy(float)
        if not np.allclose(rows.mean(axis=0), reference, rtol=1e-5, atol=1e-7):
            sys.exit("{} does not reproduce cell_means.tsv for {} {}".format(TABLE, aspect, sentiment))
        null_mean = reference - tests["diff_a_b"].to_numpy(float)
        shares, same, low, high = top_two_shares(rows, null_mean)
        for i, axis in enumerate(axes):
            # Every axis that the figure shows or that ever enters the top two.
            if i < 2 or shares[i] > 0:
                out.append({"aspect": aspect, "sentiment": sentiment, "sentences": len(rows), "rank": i + 1,
                            "axis": axis, "diff_a_b": tests["diff_a_b"][i], "ci_low": low[i], "ci_high": high[i],
                            "top_two_share": shares[i], "same_top_two_share": same})
    pd.DataFrame(out).to_csv(os.path.join(OUT, "top_two_stability.tsv"), sep="\t", index=False,
                             float_format="%.6g")
    print("wrote", os.path.join(OUT, "top_two_stability.tsv"))


if __name__ == "__main__":
    main()
