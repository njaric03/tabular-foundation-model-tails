# -*- coding: utf-8 -*-
"""Verdicts of rules Z1 to Z4 of 25.12.2026: the cost of a tail shape not followed.

Z1 and Z2 are computed here from the law of each design, with no model. Z3 and Z4 read
the outputs of `run/cost_of_shape.sh`; a file that is not there yet is skipped.

    python -m analysis.cost_of_shape
"""
import numpy as np
import pandas as pd

from analysis.confirm_ensemble_log import verdict
from common import designs, paths, tables

SHARES = [0.19, 0.44, 0.75]
POWER = ["gpd", "burr", "studentt"]
FILES = ["cost_of_shape_TabICLv2_nest1.csv", "cost_of_shape_GBM.csv",
         "cost_of_shape_TabPFN-V3_nest8.csv", "cost_of_shape_TabPFN-v3.5_nest8.csv"]


def none_and_shares(family, a, n=4000):
    """Excess at phi = 0 and at SHARES for a forecast with the true Q(0.9)."""
    c = designs.fixed(family, n, np.random.default_rng(0))
    loss, anchor, true = designs.ExpectedPinball(c), designs.quantile(c, 0.9), designs.quantile(c, a)
    gap, best = np.log(true / anchor), None
    best = loss(true, a).mean()
    return [float(loss(anchor * np.exp(gap.mean() + p * (gap - gap.mean())), a).mean() / best - 1)
            for p in [0.0] + SHARES]


def law():
    rows = {(f, a): none_and_shares(f, a) for f in designs.FAMILIES for a in (0.99, 0.999)}
    worst = max(abs(v[i + 1] / v[0] / (1 - p) ** 2 - 1)
                for v in rows.values() for i, p in enumerate(SHARES))
    verdict("Z1", worst <= 0.35, f"largest relative distance from (1 - phi)^2: {worst:.2f}")
    decade = {f: rows[(f, 0.999)][0] / rows[(f, 0.99)][0] for f in designs.FAMILIES}
    verdict("Z2", all(3 <= decade[f] <= 5 for f in POWER),
            "0.999 over 0.99 at phi = 0: " + ", ".join(f"{f} {r:.2f}" for f, r in decade.items()))
    print("excess in % at phi = 0, then the ratio to it at phi = 0.19, 0.44, 0.75 "
          "(the law: 0.656, 0.314, 0.062)")
    for (f, a), v in rows.items():
        print(f"  {f:10s} {a}: {100 * v[0]:6.2f}   " + "  ".join(f"{x / v[0]:.3f}" for x in v[1:]))


def models():
    for name in FILES:
        path = paths.result(f"h1_shape_vs_scale/{name}")
        if not path.exists():
            print(f"{name}: not there yet")
            continue
        print(f"\n{name}")
        d = tables.ok_rows(pd.read_csv(path))
        d = d.assign(r99=d.shape_q99 / d.law_q99, r999=d.shape_q999 / d.law_q999)
        g = d.groupby(["n_train", "family"])
        m = g[["r99", "r999"]].median()
        verdict("Z3", bool(m.r99.between(0.5, 2).all()),
                f"{int(m.r99.between(0.5, 2).sum())} of {len(m)} cells with the median ratio in [0.5, 2]")
        verdict("Z4", bool(m.r999.between(1 / 3, 3).all()),
                f"{int(m.r999.between(1 / 3, 3).sum())} of {len(m)} cells with the median ratio in [1/3, 3]")
        cols = ["shape_share", "none_q99", "law_q99", "exact_q99", "shape_q99", "actual_q99",
                "none_q999", "law_q999", "shape_q999", "actual_q999"]
        print(pd.concat([g[cols].median().mul(100).round(1), m.round(2)], axis=1).to_string())


if __name__ == "__main__":
    law()
    models()
